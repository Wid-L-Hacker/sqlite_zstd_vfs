#!/usr/bin/env python3
"""SQLite database file page walker + record parser + structure-aware
page transform for the OpenZL spike.

Implements just enough of the SQLite file format (sqlite.org/fileformat2)
to:
- walk every b-tree from sqlite_master and attribute each page to a
  table/index, classifying it as table-leaf, table-interior, index-leaf,
  index-interior, overflow, freelist, or page1/other;
- parse the records in a table leaf page (following overflow chains to
  reassemble spilled payloads);
- split a table leaf page into a "skeleton" (the page image with only the
  record value bytes zeroed; all structure intact) plus one value stream
  per column, and reassemble the page byte-exactly from those parts.

The transform is the spike's structure-aware encoding: the skeleton keeps
every structural byte (page header, cell pointers, cell framing varints,
record headers with their serial types, freeblocks, gaps), so the
reassembler re-derives every value's offset and length from the skeleton
itself and splices the column streams back in.
"""
import struct

import numpy as np


def parse_varint(buf, off):
    """SQLite varint: big-endian, 7 bits/byte, 9th byte contributes 8."""
    result = 0
    for i in range(9):
        b = buf[off + i]
        if i == 8:
            result = (result << 8) | b
            return result, off + 9
        result = (result << 7) | (b & 0x7F)
        if not (b & 0x80):
            return result, off + i + 1
    raise AssertionError("unreachable")


def serial_len(t):
    if t < 5:
        return (0, 1, 2, 3, 4)[t]
    if t == 5:
        return 6
    if t in (6, 7):
        return 8
    if t in (8, 9, 10, 11):
        return 0
    return (t - 12) // 2


def serial_class(t):
    if t == 0:
        return "null"
    if t in (1, 2, 3, 4, 5, 6, 8, 9):
        return "int"
    if t == 7:
        return "float"
    if t >= 13 and t % 2 == 1:
        return "text"
    if t >= 12 and t % 2 == 0:
        return "blob"
    return "reserved"


def int_value(raw, t):
    if t == 0:
        return 0  # NULL; placeholder, disambiguated by the serial type
    if t == 8:
        return 0
    if t == 9:
        return 1
    return int.from_bytes(raw, "big", signed=True)


class Cell:
    __slots__ = ("offset", "payload_len", "rowid", "local_len", "overflow_pgno",
                 "serial_types", "values", "value_spans")

    def __init__(self):
        self.values = []        # full value bytes per column (overflow reassembled)
        self.value_spans = []   # (offset_in_page, length) of each value's local part


class Database:
    def __init__(self, data):
        self.data = data
        assert data[:16] == b"SQLite format 3\x00"
        self.page_size = struct.unpack(">H", data[16:18])[0]
        if self.page_size == 1:
            self.page_size = 65536
        self.reserved = data[20]
        self.usable = self.page_size - self.reserved
        self.n_pages = len(data) // self.page_size
        # page attribution: pageno -> (owner, kind)
        self.page_kind = {}
        self.schemas = {}  # rootpage -> (type, name, sql)
        self._classify()

    def page(self, pageno):
        off = (pageno - 1) * self.page_size
        return self.data[off:off + self.page_size]

    # -- b-tree walking -------------------------------------------------
    def _btree_pages(self, rootpage):
        """Yield (pageno, pagetype) for a table or index b-tree."""
        stack = [rootpage]
        while stack:
            pg = stack.pop()
            page = self.page(pg)
            hdr = 100 if pg == 1 else 0
            ptype = page[hdr]
            yield pg, ptype
            if ptype in (0x02, 0x05):  # interior
                ncell = struct.unpack(">H", page[hdr + 3:hdr + 5])[0]
                cellptr = hdr + 12
                for i in range(ncell):
                    coff = struct.unpack(">H", page[cellptr + 2 * i:cellptr + 2 * i + 2])[0]
                    child = struct.unpack(">I", page[coff:coff + 4])[0]
                    stack.append(child)
                rightmost = struct.unpack(">I", page[hdr + 8:hdr + 12])[0]
                stack.append(rightmost)

    def _classify(self):
        # sqlite_master is the table b-tree rooted at page 1
        master = {}
        for pg, ptype in self._btree_pages(1):
            self.page_kind[pg] = ("sqlite_master", "table-leaf" if ptype == 0x0D else "table-interior")
            if ptype == 0x0D:
                for cell in self.parse_table_leaf(pg):
                    vals = cell.values
                    typ = vals[0].decode("utf-8", "replace")
                    name = vals[1].decode("utf-8", "replace")
                    rootpage = int_value(vals[3], cell.serial_types[3])
                    sql = vals[4].decode("utf-8", "replace") if vals[4] else ""
                    master[rootpage] = (typ, name, sql)
        self.schemas = master
        for rootpage, (typ, name, _sql) in master.items():
            if rootpage == 0:
                continue
            for pg, ptype in self._btree_pages(rootpage):
                kind = {0x0D: "table-leaf", 0x05: "table-interior",
                        0x0A: "index-leaf", 0x02: "index-interior"}[ptype]
                self.page_kind[pg] = (name, kind)
        # overflow pages: discovered while parsing leaf pages
        for pg in list(self.page_kind):
            owner, kind = self.page_kind[pg]
            if kind == "table-leaf":
                self.parse_table_leaf(pg)  # marks overflow pages in page_kind
        # freelist
        trunk = struct.unpack(">I", self.data[32:36])[0]
        while trunk:
            page = self.page(trunk)
            self.page_kind.setdefault(trunk, ("freelist", "freelist"))
            nleaf = struct.unpack(">I", page[0:4])[0]
            for i in range(nleaf):
                leaf = struct.unpack(">I", page[8 + 4 * i:12 + 4 * i])[0]
                self.page_kind.setdefault(leaf, ("freelist", "freelist"))
            trunk = struct.unpack(">I", page[4:8])[0]
        for pg in range(1, self.n_pages + 1):
            self.page_kind.setdefault(pg, ("?", "other"))

    # -- record parsing ---------------------------------------------------
    def _local_payload_len(self, payload_len):
        """Bytes of payload stored on the leaf page itself (table b-tree)."""
        u = self.usable
        max_local = u - 35
        if payload_len <= max_local:
            return payload_len
        min_local = ((u - 12) * 32 // 255) - 23
        local = min_local + (payload_len - min_local) % (u - 4)
        return local if local <= max_local else min_local

    def parse_table_leaf(self, pageno, page_override=None):
        """Parse all cells of a table leaf page; returns list[Cell].

        page_override substitutes the leaf page's own bytes (used by the
        reassembler, which parses the skeleton image); overflow pages, if
        any, are still read from the database."""
        page = page_override if page_override is not None else self.page(pageno)
        hdr = 100 if pageno == 1 else 0
        assert page[hdr] == 0x0D, f"page {pageno} is not a table leaf"
        ncell = struct.unpack(">H", page[hdr + 3:hdr + 5])[0]
        cellptr = hdr + 8
        cells = []
        for i in range(ncell):
            coff = struct.unpack(">H", page[cellptr + 2 * i:cellptr + 2 * i + 2])[0]
            cell = Cell()
            cell.offset = coff
            cell.payload_len, p = parse_varint(page, coff)
            cell.rowid, p = parse_varint(page, p)
            cell.local_len = self._local_payload_len(cell.payload_len)
            local = page[p:p + cell.local_len]
            payload = local
            if cell.payload_len > cell.local_len:
                cell.overflow_pgno = struct.unpack(
                    ">I", page[p + cell.local_len:p + cell.local_len + 4])[0]
                rest = cell.payload_len - cell.local_len
                chunks = []
                pg = cell.overflow_pgno
                while rest > 0:
                    self.page_kind.setdefault(pg, (f"overflow-of-{pageno}", "overflow"))
                    opage = self.page(pg)
                    take = min(rest, self.usable - 4)
                    chunks.append(opage[4:4 + take])
                    rest -= take
                    if rest > 0:
                        pg = struct.unpack(">I", opage[0:4])[0]
                payload = local + b"".join(chunks)
            else:
                cell.overflow_pgno = 0
            # record header
            hlen, hp = parse_varint(payload, 0)
            types = []
            q = hp
            while q < hlen:
                t, q = parse_varint(payload, q)
                types.append(t)
            cell.serial_types = types
            voff = hlen
            for t in types:
                ln = serial_len(t)
                cell.values.append(payload[voff:voff + ln])
                # span of this value within the leaf page (may be truncated
                # at the local payload boundary; the tail lives in overflow)
                local_avail = cell.local_len - voff
                if local_avail > 0:
                    cell.value_spans.append((p + voff, min(ln, local_avail)))
                else:
                    cell.value_spans.append((p + voff, 0))
                voff += ln
            cells.append(cell)
        return cells


# -- structure-aware transform -------------------------------------------

def column_streams(cells):
    """Build one typed value stream per column from a list of parsed
    cells (all from tables with the same column count). Typing is by
    observed storage class across the given cells: uniformly integer
    becomes an int64 Numeric stream, uniformly float a float64 stream,
    uniformly text a String stream (bytes + lengths); anything else is
    the raw value bytes concatenated. NULLs contribute a zero-length /
    zero placeholder; the record headers (kept in the skeleton) state
    each value's true type and length, so reconstruction is exact."""
    ncols = max((len(c.serial_types) for c in cells), default=0)
    streams = []
    for j in range(ncols):
        classes = {serial_class(c.serial_types[j]) for c in cells if j < len(c.serial_types)}
        classes.discard("null")
        vals = [(c.serial_types[j], c.values[j]) for c in cells if j < len(c.serial_types)]
        if classes <= {"int"}:
            arr = np.array([int_value(raw, t) for t, raw in vals], dtype="<i8")
            streams.append(("int", arr))
        elif classes == {"float"}:
            arr = np.array(
                [struct.unpack(">d", raw)[0] if t == 7 else 0.0 for t, raw in vals],
                dtype="<f8")
            streams.append(("float", arr))
        elif classes == {"text"}:
            lens = np.array([len(raw) if t != 0 else 0 for t, raw in vals], dtype="<u4")
            streams.append(("text", (b"".join(raw for t, raw in vals if t != 0), lens)))
        else:
            streams.append(("raw", b"".join(raw for _t, raw in vals)))
    return streams


def split_page(db, pageno):
    """Split a table leaf page into (skeleton, streams): the page image
    with only the record value bytes zeroed, plus one typed stream per
    column (see column_streams)."""
    page = db.page(pageno)
    cells = db.parse_table_leaf(pageno)
    skeleton = bytearray(page)
    for cell in cells:
        for (off, ln) in cell.value_spans:
            skeleton[off:off + ln] = b"\x00" * ln
    return bytes(skeleton), column_streams(cells)


def _splice(cells, streams, cursors, out):
    """Splice column-stream values into the page image `out` at the
    spans given by cells, advancing the per-stream cursors. Value
    lengths and types come from each record's serial types."""
    for cell in cells:
        for j, t in enumerate(cell.serial_types):
            kind, payload = streams[j]
            ln = serial_len(t)
            if kind == "int":
                v = int(payload[cursors[j]])
                cursors[j] += 1
                raw = b"" if t == 0 or t in (8, 9) else v.to_bytes(ln, "big", signed=True)
            elif kind == "float":
                v = payload[cursors[j]]
                cursors[j] += 1
                raw = b"" if t == 0 else struct.pack(">d", float(v))
            elif kind == "text":
                data = payload[0] if isinstance(payload, tuple) else payload
                raw = data[cursors[j]:cursors[j] + ln]
                cursors[j] += ln
            else:  # raw
                raw = payload[cursors[j]:cursors[j] + ln]
                cursors[j] += ln
            off, local_ln = cell.value_spans[j]
            if local_ln:
                out[off:off + local_ln] = raw[:local_ln]


def _probe(db):
    probe = Database.__new__(Database)
    probe.data = db.data
    probe.page_size = db.page_size
    probe.reserved = db.reserved
    probe.usable = db.usable
    probe.n_pages = db.n_pages
    probe.page_kind = {}
    return probe


def join_page(db, pageno, skeleton, streams):
    """Inverse of split_page: splice the column streams back into the
    skeleton. The skeleton's intact record headers state each value's
    serial type and length, so no side information is needed."""
    out = bytearray(skeleton)
    cells = _probe(db).parse_table_leaf(pageno, page_override=bytes(out))
    _splice(cells, streams, [0] * len(streams), out)
    return bytes(out)


def join_pages(db, pagenos, skeletons, streams):
    """Inverse of a batched split: skeletons are the per-page skeleton
    images in pagenos order; the column streams are shared across the
    whole batch, so cursors carry over from page to page."""
    cursors = [0] * len(streams)
    probe = _probe(db)
    pages = []
    for pageno, skeleton in zip(pagenos, skeletons):
        out = bytearray(skeleton)
        cells = probe.parse_table_leaf(pageno, page_override=bytes(out))
        _splice(cells, streams, cursors, out)
        pages.append(bytes(out))
    return pages
