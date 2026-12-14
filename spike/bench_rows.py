#!/usr/bin/env python3
"""Round-2 OpenZL spike: compression at the logical-row level.

Round 1 compressed database pages; this round works one level up, on
chunks of logical rows (the unit a columnar virtual-table design would
store as one blob). Each chunk is serialized in a bespoke layout, and
the layouts are lossless at the logical level: every value round-trips
with its exact storage class (integer 1 and real 1.0 stay distinct,
floats are bit-exact, NULL / text / blob are preserved).

Layouts:
  duck     Duck-typed: per column, the streams its observed storage
           classes need (a tag stream only when a column mixes classes,
           int64 / float64 slot arrays with placeholders, text+blob as
           lengths + concatenated bytes). A per-column class mask in the
           chunk header states which streams are present.
  schema   Schema-conforming: values are required to conform to the
           declared schema (checked, never coerced). Per column a single
           typed array matching the declared type, plus a null bitmap
           for nullable columns only. No per-value tags anywhere.
Both layouts are described in SDDL (the v1 language, compiled in-process
by the OpenZL Python bindings) and compressed through the SDDL graph;
the same bytes also go through OpenZL's generic graph.

Arms per corpus and chunk size:
  zstd3-nodict / zstd3-dict / zstd9-dict
      zstd over the chunk's raw concatenated SQLite records (the
      keep-the-serialization baseline; the dictionary is trained on
      sampled record blocks as production trains on sampled pages).
  ozl-generic-duck / ozl-sddl-duck
      OpenZL generic / SDDL graph over the duck-typed layout bytes.
  ozl-generic-coltear / ozl-sddl-coltear
      Same over a hand-torn schema-conforming column-array layout
      (reference arm; only when the corpus actually conforms, checked
      value by value at load).
  ozl-sddl1-schemarec / ozl-sddl2-schemarec
      The schema-description arm: rows serialized row-wise as records
      conforming to the declared schema, the layout described by an
      SDDL record definition generated from the schema, compressed by
      the SDDL-compiled compressor (v1 in-process; v2 via the tree's
      compiler/assembler and a small C driver, because the Python
      bindings cannot carry v2 bytecode).
  ozl-handrolled
      Round 1's hand-rolled parser transform at chunk granularity:
      skeleton = rowid varints + record headers in row order, plus one
      typed stream per column (pageparse.column_streams), compressed
      with the generic graph.

Every arm is verified on every chunk: codec round-trip must be exact,
and the decoded rows must equal the source rows value by value,
storage class included. Any mismatch raises.

Usage: bench_rows.py {sam|range} [CHUNK_SIZES] [MAX_ROWS]
  CHUNK_SIZES comma-separated, default 256,1024,4096.
"""
import os
import random
import sqlite3
import struct
import sys
import time

import numpy as np
import zstandard
import openzl.ext as zl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pageparse import Cell, column_streams, int_value, parse_varint, serial_len  # noqa: E402
from bench import make_openzl, outputs_to_streams  # noqa: E402

WS = os.path.join(HERE, "..", "..")  # openzl-spike workspace dir

# Declared schemas: (column, kind, nullable); kind in int/real/text/blob.
# SAM's is the CREATE TABLE from build_corpus.py; range's is from
# build_range_corpus.py. The rowid is handled as a leading
# (rowid, int, not-null) pseudo-column in every layout.
CORPORA = {
    "sam": {
        "db": os.path.join(WS, "corpus", "sam.sqlite"),
        "table": "sam",
        "declared": [
            ("qname", "text", False), ("flag", "int", False),
            ("rname", "text", True), ("pos", "int", True),
            ("mapq", "int", True), ("cigar", "text", True),
            ("rnext", "text", True), ("pnext", "int", True),
            ("tlen", "int", True), ("seq", "text", False),
            ("qual", "text", True), ("tags", "text", True),
            ("rg", "text", True),
        ],
    },
    "range": {
        "db": os.path.join(WS, "corpus", "range.sqlite"),
        "table": "ranges",
        "declared": [
            ("rid", "int", False), ("beg", "int", False),
            ("end", "int", False), ("lvl", "int", False),
            ("name", "text", True), ("score", "real", True),
            ("src", "text", False), ("aux", "blob", True),
        ],
    },
}

TAG = {"null": 0, "int": 1, "real": 2, "text": 3, "blob": 4}
MASK = {"int": 1, "real": 2, "text": 4, "blob": 8, "null": 16}


def vclass(v):
    if v is None:
        return "null"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "real"
    if isinstance(v, str):
        return "text"
    return "blob"


def value_bytes_raw(v):
    """The value's bytes as stored in a SQLite record body."""
    if v is None:
        return b""
    if isinstance(v, float):
        return struct.pack(">d", v)
    if isinstance(v, str):
        return v.encode("utf-8")
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    return v  # ints handled by serial_type/value_bytes


def values_equal(a, b):
    if vclass(a) != vclass(b):
        return False
    if isinstance(a, float):
        return struct.pack(">d", a) == struct.pack(">d", b)
    return a == b


def rows_equal(rows_a, rows_b):
    if len(rows_a) != len(rows_b):
        return False
    for (ra, va), (rb, vb) in zip(rows_a, rows_b):
        if ra != rb or len(va) != len(vb):
            return False
        if any(not values_equal(x, y) for x, y in zip(va, vb)):
            return False
    return True


# -- SQLite record serialization (baseline bytes) --------------------------

def varint(n):
    n &= (1 << 64) - 1
    if n >> 56:
        last = n & 0xFF
        v = n >> 8
        gs = [(v >> (7 * (7 - i))) & 0x7F for i in range(8)]
        return bytes([g | 0x80 for g in gs] + [last])
    gs = []
    v = n
    while True:
        gs.append(v & 0x7F)
        v >>= 7
        if not v:
            break
    gs.reverse()
    return bytes([g | 0x80 for g in gs[:-1]] + gs[-1:])


def storage_form(v):
    """The value as SQLite's record writer stores it: a REAL whose value
    is an integer in int64 range is written with an integer serial type
    (the column's REAL affinity restores the float when read back, so
    typeof() still reports 'real'). Verified against SQLite's own bytes
    by check_serializer_fidelity."""
    if isinstance(v, float) and v.is_integer() \
            and -9223372036854775808.0 <= v < 9223372036854775808.0:
        return int(v)
    return v


def serial_type(v):
    v = storage_form(v)
    if v is None:
        return 0
    if isinstance(v, int):
        if v == 0:
            return 8
        if v == 1:
            return 9
        for t, nb in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (6, 8)):
            if -(1 << (8 * nb - 1)) <= v < (1 << (8 * nb - 1)):
                return t
        raise AssertionError("int out of int64 range")
    if isinstance(v, float):
        return 7
    if isinstance(v, str):
        return 13 + 2 * len(v.encode("utf-8"))
    return 12 + 2 * len(v)


def value_bytes(v, t):
    v = storage_form(v)
    if t == 0 or t in (8, 9):
        return b""
    if t == 7:
        return struct.pack(">d", v)
    if t >= 12:
        return value_bytes_raw(v)
    return v.to_bytes(serial_len(t), "big", signed=True)


def record_payload(values):
    types = [serial_type(v) for v in values]
    tbody = b"".join(varint(t) for t in types)
    hlen = len(tbody) + 1
    while len(varint(hlen)) + len(tbody) != hlen:
        hlen = len(varint(hlen)) + len(tbody)
    body = b"".join(value_bytes(v, t) for v, t in zip(values, types))
    return varint(hlen) + tbody + body


def record_bytes(row):
    rowid, values = row
    return varint(rowid) + record_payload(values)


def check_serializer_fidelity(cfg, rows):
    """Compare record_payload against the payloads SQLite itself wrote,
    extracted from the database file's table-leaf pages."""
    from pageparse import Database
    db = Database(open(cfg["db"], "rb").read())
    payloads = {}
    for p in range(1, db.n_pages + 1):
        owner, kind = db.page_kind[p]
        if owner == cfg["table"] and kind == "table-leaf":
            for cell in db.parse_table_leaf(p):
                payloads[cell.rowid] = cell
    n_checked = 0
    for rowid, values in rows:
        cell = payloads[rowid]
        mine = record_payload(values)
        types = cell.serial_types
        tbody = b"".join(varint(t) for t in types)
        hlen = len(tbody) + 1
        while len(varint(hlen)) + len(tbody) != hlen:
            hlen = len(varint(hlen)) + len(tbody)
        theirs = varint(hlen) + tbody + b"".join(cell.values)
        assert mine == theirs, f"serializer mismatch at rowid {rowid}"
        n_checked += 1
    print(f"serializer fidelity: {n_checked} records match SQLite's own bytes")


# -- duck-typed layout ------------------------------------------------------

def duck_encode(rows):
    n = len(rows)
    ncols = 1 + len(rows[0][1])
    cols = [[r[0] for r in rows]]
    cols += [[r[1][j] for r in rows] for j in range(ncols - 1)]
    header = bytearray(struct.pack("<I", n))
    profiles = []
    for vals in cols:
        classes = {vclass(v) for v in vals}
        mask = 0
        for c in classes:
            mask |= MASK[c]
        total = sum(len(value_bytes_raw(v)) for v in vals
                    if vclass(v) in ("text", "blob"))
        header += struct.pack("<BI", mask, total)
        profiles.append(classes)
    body = bytearray()
    for vals, classes in zip(cols, profiles):
        if len(classes) > 1:
            body += bytes(TAG[vclass(v)] for v in vals)
        if "int" in classes:
            body += np.array(
                [v if isinstance(v, int) else 0 for v in vals], dtype="<i8"
            ).tobytes()
        if "real" in classes:
            body += np.array(
                [v if isinstance(v, float) else 0.0 for v in vals], dtype="<f8"
            ).tobytes()
        if classes & {"text", "blob"}:
            body += np.array(
                [len(value_bytes_raw(v)) if vclass(v) in ("text", "blob") else 0
                 for v in vals], dtype="<u4").tobytes()
            body += b"".join(value_bytes_raw(v) for v in vals
                             if vclass(v) in ("text", "blob"))
    return bytes(header) + bytes(body)


def duck_decode(data, ncols):
    n, = struct.unpack_from("<I", data, 0)
    off = 4
    profiles = []
    for _ in range(ncols):
        mask, total = struct.unpack_from("<BI", data, off)
        off += 5
        classes = {c for c, bit in MASK.items() if mask & bit}
        profiles.append((classes, total))
    cols = []
    for classes, total in profiles:
        tags = None
        if len(classes) > 1:
            tags = data[off:off + n]
            off += n
        ints = floats = lens = None
        if "int" in classes:
            ints = np.frombuffer(data, dtype="<i8", count=n, offset=off)
            off += 8 * n
        if "real" in classes:
            floats = np.frombuffer(data, dtype="<f8", count=n, offset=off)
            off += 8 * n
        blob = None
        if classes & {"text", "blob"}:
            lens = np.frombuffer(data, dtype="<u4", count=n, offset=off)
            off += 4 * n
            blob = data[off:off + total]
            off += total
        vals = []
        boff = 0
        for i in range(n):
            cls = None
            if tags is not None:
                cls = {v: k for k, v in TAG.items()}[tags[i]]
            elif classes:
                cls = next(iter(classes))
            if cls is None or cls == "null":
                vals.append(None)
            elif cls == "int":
                vals.append(int(ints[i]))
            elif cls == "real":
                vals.append(float(floats[i]))
            else:
                ln = int(lens[i])
                raw = blob[boff:boff + ln]
                boff += ln
                vals.append(raw.decode("utf-8") if cls == "text" else raw)
        cols.append(vals)
    assert off == len(data), "duck decode did not consume the chunk"
    rows = [(int(cols[0][i]), [cols[j][i] for j in range(1, ncols)])
            for i in range(n)]
    return rows


def duck_sddl(ncols, profiles):
    lines = ["nrows : UInt32LE"]
    for j in range(ncols):
        lines.append(f"m{j} : UInt8")
        lines.append(f"t{j} : UInt32LE")
    for j, classes in enumerate(profiles):
        if len(classes) > 1:
            lines.append(": UInt8[nrows]")
        if "int" in classes:
            lines.append(": Int64LE[nrows]")
        if "real" in classes:
            lines.append(": Float64LE[nrows]")
        if classes & {"text", "blob"}:
            lines.append(": UInt32LE[nrows]")
            lines.append(f": Byte[t{j}]")
    return "\n".join(lines) + "\n"


# -- schema-conforming layout ------------------------------------------------

def schema_profile(declared):
    return [("rowid", "int", False)] + list(declared)


def schema_encode(rows, declared):
    prof = schema_profile(declared)
    n = len(rows)
    cols = [[r[0] for r in rows]]
    cols += [[r[1][j] for r in rows] for j in range(len(declared))]
    header = bytearray(struct.pack("<I", n))
    for (_name, kind, _nul), vals in zip(prof, cols):
        if kind in ("text", "blob"):
            total = sum(len(value_bytes_raw(v)) for v in vals if v is not None)
            header += struct.pack("<I", total)
    body = bytearray()
    for (_name, kind, nullable), vals in zip(prof, cols):
        for v in vals:
            cls = vclass(v)
            assert cls == kind or (v is None and nullable), \
                f"schema violation: {cls} in {kind} column"
        if nullable:
            body += bytes(0 if v is None else 1 for v in vals)
        if kind == "int":
            body += np.array(
                [v if isinstance(v, int) else 0 for v in vals], dtype="<i8"
            ).tobytes()
        elif kind == "real":
            body += np.array(
                [v if isinstance(v, float) else 0.0 for v in vals], dtype="<f8"
            ).tobytes()
        else:
            body += np.array(
                [len(value_bytes_raw(v)) if v is not None else 0
                 for v in vals], dtype="<u4").tobytes()
            body += b"".join(value_bytes_raw(v) for v in vals if v is not None)
    return bytes(header) + bytes(body)


def schema_decode(data, declared):
    prof = schema_profile(declared)
    n, = struct.unpack_from("<I", data, 0)
    off = 4
    totals = {}
    for j, (_name, kind, _nul) in enumerate(prof):
        if kind in ("text", "blob"):
            totals[j], = struct.unpack_from("<I", data, off)
            off += 4
    cols = []
    for j, (_name, kind, nullable) in enumerate(prof):
        bitmap = None
        if nullable:
            bitmap = data[off:off + n]
            off += n
        if kind == "int":
            arr = np.frombuffer(data, dtype="<i8", count=n, offset=off)
            off += 8 * n
            vals = [None if (bitmap is not None and not bitmap[i])
                    else int(arr[i]) for i in range(n)]
        elif kind == "real":
            arr = np.frombuffer(data, dtype="<f8", count=n, offset=off)
            off += 8 * n
            vals = [None if (bitmap is not None and not bitmap[i])
                    else float(arr[i]) for i in range(n)]
        else:
            lens = np.frombuffer(data, dtype="<u4", count=n, offset=off)
            off += 4 * n
            blob = data[off:off + totals[j]]
            off += totals[j]
            vals = []
            boff = 0
            for i in range(n):
                if bitmap is not None and not bitmap[i]:
                    vals.append(None)
                    continue
                ln = int(lens[i])
                raw = blob[boff:boff + ln]
                boff += ln
                vals.append(raw.decode("utf-8") if kind == "text" else raw)
            assert boff == totals[j]
        cols.append(vals)
    assert off == len(data), "schema decode did not consume the chunk"
    return [(int(cols[0][i]), [cols[j][i] for j in range(1, len(prof))])
            for i in range(n)]


def schema_sddl(declared):
    prof = schema_profile(declared)
    lines = ["nrows : UInt32LE"]
    tname = {}
    for j, (_name, kind, _nul) in enumerate(prof):
        if kind in ("text", "blob"):
            tname[j] = f"t{j}"
            lines.append(f"t{j} : UInt32LE")
    for j, (_name, kind, nullable) in enumerate(prof):
        if nullable:
            lines.append(": Byte[nrows]")
        if kind == "int":
            lines.append(": Int64LE[nrows]")
        elif kind == "real":
            lines.append(": Float64LE[nrows]")
        else:
            lines.append(": UInt32LE[nrows]")
            lines.append(f": Byte[{tname[j]}]")
    return "\n".join(lines) + "\n"


# -- schema-record layout (row-wise records described by an SDDL schema) -----
#
# Rows are serialized row-wise as consecutive records conforming to the
# declared schema. Fixed-width numerics; text/blob as a length field
# plus a fixed-width slot sized by the chunk's maximum value length
# (carried in the chunk header, passed to the record as a parameter /
# outer variable). The fixed slot is forced by the SDDL tooling: in
# this OpenZL build, neither SDDL1 nor the SDDL2 compiler accepts a
# record whose member sizes or presence depend on the record's own
# fields (SDDL1: member values are visible only through the completed
# record's scope, so a sibling length read fails at run time; SDDL2:
# "Scan records are not yet supported" at compile time). Nullability is
# therefore expressed as a presence field plus an always-present slot,
# not a conditional field. The SDDL description is generated from the
# declared schema, one record definition per table; the engine does
# the decomposition into per-field streams.

def schemarec_encode(rows, declared):
    prof = schema_profile(declared)
    n = len(rows)
    cols = [[r[0] for r in rows]]
    cols += [[r[1][j] for r in rows] for j in range(len(declared))]
    slots = {}
    header = bytearray(struct.pack("<I", n))
    for j, ((_name, kind, _nul), vals) in enumerate(zip(prof, cols)):
        if kind in ("text", "blob"):
            slot = max([len(value_bytes_raw(v)) for v in vals
                        if v is not None] + [0])
            slot = max(slot, 1)
            slots[j] = slot
            header += struct.pack("<I", slot)
    body = bytearray()
    for i in range(n):
        for j, ((_name, kind, nullable), vals) in enumerate(zip(prof, cols)):
            v = vals[i]
            assert vclass(v) == kind or (v is None and nullable), \
                "schema violation in schemarec encode"
            if nullable:
                body += struct.pack("<B", 0 if v is None else 1)
            if kind == "int":
                body += struct.pack("<q", v if v is not None else 0)
            elif kind == "real":
                body += struct.pack("<d", v if v is not None else 0.0)
            else:
                raw = value_bytes_raw(v) if v is not None else b""
                body += struct.pack("<I", len(raw))
                body += raw + b"\x00" * (slots[j] - len(raw))
    return bytes(header) + bytes(body)


def schemarec_decode(data, declared):
    prof = schema_profile(declared)
    n, = struct.unpack_from("<I", data, 0)
    off = 4
    slots = {}
    for j, (_name, kind, _nul) in enumerate(prof):
        if kind in ("text", "blob"):
            slots[j], = struct.unpack_from("<I", data, off)
            off += 4
    rows = []
    for _i in range(n):
        vals = []
        for j, (_name, kind, nullable) in enumerate(prof):
            present = True
            if nullable:
                present = data[off] == 1
                off += 1
            if kind == "int":
                v, = struct.unpack_from("<q", data, off)
                off += 8
                vals.append(v if present else None)
            elif kind == "real":
                v, = struct.unpack_from("<d", data, off)
                off += 8
                vals.append(v if present else None)
            else:
                ln, = struct.unpack_from("<I", data, off)
                off += 4
                raw = data[off:off + ln]
                off += slots[j]
                if not present:
                    vals.append(None)
                else:
                    vals.append(raw.decode("utf-8") if kind == "text" else raw)
        rows.append((vals[0], vals[1:]))
    assert off == len(data), "schemarec decode did not consume the chunk"
    return rows


def schemarec_sddl1(declared):
    prof = schema_profile(declared)
    lines = ["nrows : UInt32LE"]
    for j, (_name, kind, _nul) in enumerate(prof):
        if kind in ("text", "blob"):
            lines.append(f"mx{j} : UInt32LE")
    lines.append("Row = {")
    for j, (_name, kind, nullable) in enumerate(prof):
        if nullable:
            lines.append("  : UInt8")
        if kind == "int":
            lines.append("  : Int64LE")
        elif kind == "real":
            lines.append("  : Float64LE")
        else:
            lines.append("  : UInt32LE")
            lines.append(f"  : Byte[mx{j}]")
    lines.append("}")
    lines.append(": Row[nrows]")
    return "\n".join(lines) + "\n"


def schemarec_sddl2(declared):
    prof = schema_profile(declared)
    params = [f"p{j}" for j, (_n, kind, _nu) in enumerate(prof)
              if kind in ("text", "blob")]
    lines = [f"record Row({', '.join(params)}) {{"]
    pi = 0
    for j, (_name, kind, nullable) in enumerate(prof):
        fields = []
        if nullable:
            fields.append(f"c{j}pres: UInt8")
        if kind == "int":
            fields.append(f"c{j}: Int64LE")
        elif kind == "real":
            fields.append(f"c{j}: Float64LE")
        else:
            fields.append(f"c{j}len: UInt32LE")
            fields.append(f"c{j}: Bytes(p{j})")
            pi += 1
        lines.append("  " + ",\n  ".join(fields) + ",")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    lines.append("nrows: UInt32LE")
    args = []
    for j, (_name, kind, _nul) in enumerate(prof):
        if kind in ("text", "blob"):
            lines.append(f"mx{j}: UInt32LE")
            args.append(f"mx{j}")
    lines.append(f"rows: Row({', '.join(args)})[nrows]")
    return "\n".join(lines) + "\n"


def duck_sddl2(ncols, profiles):
    lines = ["nrows: UInt32LE"]
    for j in range(ncols):
        lines.append(f"m{j}: UInt8")
        lines.append(f"t{j}: UInt32LE")
    for j, classes in enumerate(profiles):
        if len(classes) > 1:
            lines.append(": UInt8[nrows]")
        if "int" in classes:
            lines.append(": Int64LE[nrows]")
        if "real" in classes:
            lines.append(": Float64LE[nrows]")
        if classes & {"text", "blob"}:
            lines.append(": UInt32LE[nrows]")
            lines.append(f": Bytes(t{j})")
    return "\n".join(lines) + "\n"


def coltear_sddl2(declared):
    prof = schema_profile(declared)
    lines = ["nrows: UInt32LE"]
    for j, (_name, kind, _nul) in enumerate(prof):
        if kind in ("text", "blob"):
            lines.append(f"t{j}: UInt32LE")
    for j, (_name, kind, nullable) in enumerate(prof):
        if nullable:
            lines.append(": UInt8[nrows]")
        if kind == "int":
            lines.append(": Int64LE[nrows]")
        elif kind == "real":
            lines.append(": Float64LE[nrows]")
        else:
            lines.append(": UInt32LE[nrows]")
            lines.append(f": Bytes(t{j})")
    return "\n".join(lines) + "\n"


# -- round-1 hand-rolled transform at chunk granularity ----------------------

def handrolled_encode(rows, ozl):
    skeleton = bytearray()
    cells = []
    for rowid, values in rows:
        types = [serial_type(v) for v in values]
        payload = record_payload(values)
        hlen, hp = parse_varint(payload, 0)
        skeleton += varint(rowid) + payload[:hlen]
        cell = Cell()
        cell.serial_types = types
        cell.values = [value_bytes(v, t) for v, t in zip(values, types)]
        cells.append(cell)
    streams = column_streams(cells)
    specs = [("serial", bytes(skeleton))] + list(streams)
    frame = ozl(specs)
    kinds = [k for k, _ in streams]
    return frame, bytes(skeleton), kinds


def handrolled_decode(skeleton, streams, declared):
    rows = []
    pos = 0
    cursors = [0] * len(streams)
    while pos < len(skeleton):
        rowid, pos = parse_varint(skeleton, pos)
        hlen, hp = parse_varint(skeleton, pos)
        hend = pos + hlen
        types = []
        q = hp
        while q < hend:
            t, q = parse_varint(skeleton, q)
            types.append(t)
        pos = hend
        vals = []
        for j, t in enumerate(types):
            kind, payload = streams[j]
            ln = serial_len(t)
            if kind == "int":
                v = int(payload[cursors[j]])
                cursors[j] += 1
                vals.append(None if t == 0 else
                            0 if t == 8 else 1 if t == 9 else v)
            elif kind == "float":
                v = payload[cursors[j]]
                cursors[j] += 1
                vals.append(None if t == 0 else float(v))
            elif kind == "text":
                data = payload[0] if isinstance(payload, tuple) else payload
                if t == 0:
                    vals.append(None)
                else:
                    vals.append(data[cursors[j]:cursors[j] + ln].decode("utf-8"))
                cursors[j] += ln
            else:  # raw
                raw = payload[cursors[j]:cursors[j] + ln]
                cursors[j] += ln
                if t == 0:
                    vals.append(None)
                elif t == 7:
                    vals.append(struct.unpack(">d", raw)[0])
                elif t >= 13 and t % 2 == 1:
                    vals.append(raw.decode("utf-8"))
                elif t >= 12:
                    vals.append(raw)
                else:
                    vals.append(int_value(raw, t))
        # A REAL column's integral values are stored with integer serial
        # types (see storage_form); the column affinity restores them to
        # floats on read, and so does this decoder.
        for j, v in enumerate(vals):
            if declared[j][1] == "real" and isinstance(v, int):
                vals[j] = float(v)
        rows.append((rowid, vals))
    return rows


# -- codec plumbing -----------------------------------------------------------

def make_sddl(desc):
    comp = zl.Compressor()
    comp.set_parameter(zl.CParam.FormatVersion, 15)
    succ = zl.graphs.Compress()(comp)
    graph = zl.graphs.SDDL(description=desc, successor=succ)(comp)
    comp.select_starting_graph(graph)

    def compress(data):
        arr = np.frombuffer(data, dtype=np.uint8)
        ctx = zl.CCtx()
        ctx.ref_compressor(comp)
        return ctx.compress([zl.Input(zl.Type.Serial, arr)])

    return compress


class Arm:
    def __init__(self):
        self.stored = 0
        self.enc_t = 0.0
        self.dec_t = 0.0


# -- SDDL2 phase (compiler + assembler + C driver; see sddl2_driver.c) --------

SDDL2_BUILD = os.environ.get("SDDL2_BUILD", "/tmp/sddl2build")
SDDL2_COMPILER = os.path.join(SDDL2_BUILD, "tools", "sddl2", "sddl2_compiler")
SDDL2_ASSEMBLER = os.path.join(SDDL2_BUILD, "tools", "sddl2", "sddl2_assembler")
SDDL2_DRIVER = os.environ.get("SDDL2_DRIVER", "/tmp/sddl2_driver")


def sddl2_compile(desc, workdir, tag, cache):
    if desc in cache:
        return cache[desc]
    import subprocess
    src = os.path.join(workdir, f"{tag}.sddl")
    asm = os.path.join(workdir, f"{tag}.asm")
    zlb = os.path.join(workdir, f"{tag}.zlb")
    with open(src, "w") as f:
        f.write(desc)
    r = subprocess.run([SDDL2_COMPILER, "-i", src, "-o", asm],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"SDDL2 compile failed for {tag}: {r.stderr[:400]}")
    r = subprocess.run([SDDL2_ASSEMBLER, "-i", asm, "-o", zlb],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"SDDL2 assemble failed for {tag}: {r.stderr[:400]}")
    cache[desc] = zlb
    return zlb


def run_sddl2_phase(corpus, cfg, rows, raw_total, chunk_sizes, conforms):
    import subprocess
    import tempfile
    declared = cfg["declared"]
    ncols = 1 + len(declared)
    if not (os.path.exists(SDDL2_DRIVER) and os.path.exists(SDDL2_COMPILER)):
        print("\nSDDL2 phase skipped: driver/compiler not found "
              f"({SDDL2_DRIVER}, {SDDL2_COMPILER})")
        return
    dctx = zl.DCtx()
    cache = {}
    layouts = [("duck", duck_encode, lambda rows_: None)]
    if conforms:
        layouts += [("coltear", lambda r: schema_encode(r, declared), None),
                    ("schemarec", lambda r: schemarec_encode(r, declared), None)]
    decoders = {
        "duck": lambda data: duck_decode(data, ncols),
        "coltear": lambda data: schema_decode(data, declared),
        "schemarec": lambda data: schemarec_decode(data, declared),
    }

    def desc_for(layout, chunk):
        if layout == "duck":
            profiles = []
            for j in range(ncols):
                vals = [chunk[r][0] if j == 0 else chunk[r][1][j - 1]
                        for r in range(len(chunk))]
                profiles.append({vclass(v) for v in vals})
            return duck_sddl2(ncols, profiles)
        if layout == "coltear":
            return coltear_sddl2(declared)
        return schemarec_sddl2(declared)

    # Chunk files live under the workspace, not /tmp: /tmp is a small
    # tmpfs here, and the fixed-slot layout's uncompressed bytes for a
    # whole corpus pass exceed it. Files are removed after each group.
    scratch = os.path.join(HERE, "..", "..", "sddl2-scratch")
    os.makedirs(scratch, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chunks-", dir=scratch) as td:
        for cs in chunk_sizes:
            arms = {}
            for layout, encode, _ in layouts:
                arm = Arm()
                arms[f"ozl-sddl2-{layout}"] = arm
                groups = {}
                for i in range(0, len(rows), cs):
                    chunk = rows[i:i + cs]
                    data = encode(chunk)
                    desc = desc_for(layout, chunk)
                    groups.setdefault(desc, []).append((i // cs, data, chunk))
                for desc, items in groups.items():
                    zlb = sddl2_compile(desc, td, f"{corpus}-{layout}-{cs}", cache)
                    manifest = os.path.join(td, "manifest.txt")
                    with open(manifest, "w") as mf:
                        for idx, data, _chunk in items:
                            inp = os.path.join(td, f"in-{idx}.bin")
                            outp = os.path.join(td, f"out-{idx}.zl")
                            with open(inp, "wb") as f:
                                f.write(data)
                            mf.write(f"{inp}\t{outp}\n")
                    r = subprocess.run([SDDL2_DRIVER, zlb, manifest, "27"],
                                       capture_output=True, text=True)
                    if r.returncode != 0:
                        raise RuntimeError(
                            f"SDDL2 driver failed ({layout}, cs={cs}): "
                            f"{r.stderr[:400]}")
                    _tin, tout, elapsed_ms = r.stdout.split()
                    arm.stored += int(tout)
                    arm.enc_t += float(elapsed_ms) / 1000.0
                    for idx, data, chunk in items:
                        frame = open(os.path.join(td, f"out-{idx}.zl"),
                                     "rb").read()
                        t0 = time.perf_counter()
                        out = dctx.decompress(frame)
                        arm.dec_t += time.perf_counter() - t0
                        assert out[0].content.as_bytes() == data
                        assert rows_equal(decoders[layout](data), chunk)
                        os.remove(os.path.join(td, f"in-{idx}.bin"))
                        os.remove(os.path.join(td, f"out-{idx}.zl"))
            print(f"\n== SDDL2, chunk size {cs} ==")
            for name, a in arms.items():
                print(f"{name:20s} stored {a.stored:>12,} B  ratio "
                      f"{raw_total / a.stored:5.2f}x  "
                      f"enc {raw_total / a.enc_t / 1e6:7.1f} MB/s  "
                      f"dec {raw_total / a.dec_t / 1e6:7.1f} MB/s")


def main():
    corpus = sys.argv[1]
    chunk_sizes = [int(x) for x in (sys.argv[2].split(",")
                                    if len(sys.argv) > 2 else ["256", "1024", "4096"])]
    max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 62
    cfg = CORPORA[corpus]
    declared = cfg["declared"]
    ncols = 1 + len(declared)

    con = sqlite3.connect(cfg["db"])
    rows = [(r[0], list(r[1:])) for r in
            con.execute(f'SELECT rowid, * FROM "{cfg["table"]}" ORDER BY rowid')]
    con.close()
    rows = rows[:max_rows]
    print(f"{corpus}: {len(rows)} rows, {ncols} columns (incl. rowid)")

    # conformance, value by value, from the loaded rows
    violations = []
    for j, (name, kind, nullable) in enumerate(declared):
        bad = {}
        for _rid, vals in rows:
            cls = vclass(vals[j])
            if cls != kind and not (cls == "null" and nullable):
                bad[cls] = bad.get(cls, 0) + 1
        if bad:
            violations.append((name, kind, nullable, bad))
    conforms = not violations
    print(f"schema conformance: {'CONFORMS' if conforms else 'VIOLATIONS ' + str(violations)}")
    check_serializer_fidelity(cfg, rows)

    recs = [record_bytes(r) for r in rows]
    raw_total = sum(len(r) for r in recs)
    print(f"raw concatenated records: {raw_total:,} B")

    # zstd dictionary: trained on sampled blocks of 64 consecutive
    # records, as production trains on sampled pages.
    rng = random.Random(42)
    starts = rng.sample(range(len(recs) - 64), min(200, len(recs) - 64))
    samples = [b"".join(recs[s:s + 64]) for s in starts]
    zdict = zstandard.train_dictionary(98304, samples)
    zc3 = zstandard.ZstdCompressor(level=3)
    zc3d = zstandard.ZstdCompressor(level=3, dict_data=zdict)
    zc9d = zstandard.ZstdCompressor(level=9, dict_data=zdict)
    zd = zstandard.ZstdDecompressor()
    zd_d = zstandard.ZstdDecompressor(dict_data=zdict)

    ozl_multi = make_openzl()
    generic = lambda data: ozl_multi([("serial", data)])  # noqa: E731
    dctx = zl.DCtx()
    sddl_cache = {}

    def sddl_for(desc):
        if desc not in sddl_cache:
            sddl_cache[desc] = make_sddl(desc)
        return sddl_cache[desc]

    schema_desc = schema_sddl(declared)
    schemarec_desc1 = schemarec_sddl1(declared)

    for cs in chunk_sizes:
        arms = {name: Arm() for name in
                ("zstd3-nodict", "zstd3-dict", "zstd9-dict",
                 "ozl-generic-duck", "ozl-sddl-duck",
                 "ozl-generic-coltear", "ozl-sddl-coltear",
                 "ozl-sddl1-schemarec", "ozl-handrolled")}
        layout_bytes = {"duck": 0, "coltear": 0, "schemarec": 0}
        nchunks = 0
        t_start = time.perf_counter()
        for i in range(0, len(rows), cs):
            chunk = rows[i:i + cs]
            nchunks += 1
            raw_block = b"".join(recs[i:i + cs])

            for name, zc, zdc in (("zstd3-nodict", zc3, zd),
                                  ("zstd3-dict", zc3d, zd_d),
                                  ("zstd9-dict", zc9d, zd_d)):
                a = arms[name]
                t0 = time.perf_counter()
                f = zc.compress(raw_block)
                a.enc_t += time.perf_counter() - t0
                t0 = time.perf_counter()
                back = zdc.decompress(f, max_output_size=len(raw_block))
                a.dec_t += time.perf_counter() - t0
                assert back == raw_block
                a.stored += len(f)

            duck = duck_encode(chunk)
            layout_bytes["duck"] += len(duck)
            profiles = []
            for j in range(ncols):
                vals = [chunk[r][0] if j == 0 else chunk[r][1][j - 1]
                        for r in range(len(chunk))]
                profiles.append({vclass(v) for v in vals})
            for name, comp_fn in (("ozl-generic-duck", generic),
                                  ("ozl-sddl-duck",
                                   sddl_for(duck_sddl(ncols, profiles)))):
                a = arms[name]
                t0 = time.perf_counter()
                f = comp_fn(duck)
                a.enc_t += time.perf_counter() - t0
                t0 = time.perf_counter()
                out = dctx.decompress(f)
                a.dec_t += time.perf_counter() - t0
                assert out[0].content.as_bytes() == duck
                assert rows_equal(duck_decode(duck, ncols), chunk)
                a.stored += len(f)

            if conforms:
                sbytes = schema_encode(chunk, declared)
                layout_bytes["coltear"] += len(sbytes)
                for name, comp_fn in (("ozl-generic-coltear", generic),
                                      ("ozl-sddl-coltear", sddl_for(schema_desc))):
                    a = arms[name]
                    t0 = time.perf_counter()
                    f = comp_fn(sbytes)
                    a.enc_t += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    out = dctx.decompress(f)
                    a.dec_t += time.perf_counter() - t0
                    assert out[0].content.as_bytes() == sbytes
                    assert rows_equal(schema_decode(sbytes, declared), chunk)
                    a.stored += len(f)

                rbytes = schemarec_encode(chunk, declared)
                layout_bytes["schemarec"] += len(rbytes)
                a = arms["ozl-sddl1-schemarec"]
                comp_fn = sddl_for(schemarec_desc1)
                t0 = time.perf_counter()
                f = comp_fn(rbytes)
                a.enc_t += time.perf_counter() - t0
                t0 = time.perf_counter()
                out = dctx.decompress(f)
                a.dec_t += time.perf_counter() - t0
                assert out[0].content.as_bytes() == rbytes
                assert rows_equal(schemarec_decode(rbytes, declared), chunk)
                a.stored += len(f)

            a = arms["ozl-handrolled"]
            t0 = time.perf_counter()
            f, skel, kinds = handrolled_encode(chunk, ozl_multi)
            a.enc_t += time.perf_counter() - t0
            t0 = time.perf_counter()
            outs = dctx.decompress(f)
            a.dec_t += time.perf_counter() - t0
            assert outs[0].content.as_bytes() == skel
            back = handrolled_decode(
                skel, outputs_to_streams(outs[1:], kinds), declared)
            assert rows_equal(back, chunk), "handrolled round-trip mismatch"
            a.stored += len(f)
        wall = time.perf_counter() - t_start
        print(f"\n== chunk size {cs} ({nchunks} chunks, wall {wall:.1f}s) ==")
        print(f"uncompressed layout bytes: duck {layout_bytes['duck']:,} "
              f"({layout_bytes['duck'] / raw_total:.3f}x raw records)"
              + (f"; coltear {layout_bytes['coltear']:,} "
                 f"({layout_bytes['coltear'] / raw_total:.3f}x)"
                 f"; schemarec {layout_bytes['schemarec']:,} "
                 f"({layout_bytes['schemarec'] / raw_total:.3f}x)"
                 if conforms else ""))
        for name, a in arms.items():
            if a.stored == 0:
                continue
            print(f"{name:20s} stored {a.stored:>12,} B  ratio "
                  f"{raw_total / a.stored:5.2f}x  "
                  f"enc {raw_total / a.enc_t / 1e6:7.1f} MB/s  "
                  f"dec {raw_total / a.dec_t / 1e6:7.1f} MB/s")

    if os.environ.get("SPIKE_SDDL2", "1") == "1":
        run_sddl2_phase(corpus, cfg, rows, raw_total, chunk_sizes, conforms)


if __name__ == "__main__":
    main()
