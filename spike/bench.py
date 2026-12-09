#!/usr/bin/env python3
"""OpenZL vs zstd page-compression benchmark for the spike.

Arms (all compress identical bytes; every arm is verified to round-trip
byte-exactly or the run fails):
  zstd3-nodict   production codec without a dictionary (a young db)
  zstd3-dict     production codec: zstd level 3 + dictionary trained as
                 production trains it (100 sampled pages, 96 KiB target)
  ozl-generic    OpenZL graphs.Compress on the raw page (one Serial input)
  ozl-structured OpenZL graphs.Compress on skeleton + per-column typed
                 streams (table leaf pages only)
Batch arms repeat zstd3-dict / ozl-generic / ozl-structured over runs of
16 consecutive same-table leaf pages, to separate block-size effects
from codec/structure effects.

Whole-database totals apply the production storage rule uniformly to
every arm: page 1 is stored raw, and any page whose compressed form is
>= 80% of the page size is stored raw.

Usage: bench.py DB.sqlite [MAX_LEAF_PAGES]
"""
import random
import sys
import time

import numpy as np
import zstandard
import openzl.ext as zl

sys.path.insert(0, "repo/spike")
from pageparse import Database, column_streams, join_page, join_pages, split_page

BATCH = 16


# -- codec plumbing -------------------------------------------------------

def make_openzl():
    comp = zl.Compressor()
    comp.select_starting_graph(zl.graphs.Compress()(comp))

    def compress(specs):
        """specs: list of ('serial', bytes) | ('int', ndarray) |
        ('float', ndarray) | ('text', (bytes, lens)) | ('raw', bytes).
        Inputs are constructed here, in the same scope that calls
        compress, because the 0.3.0 Python binding does not keep input
        buffers alive: a buffer owned only by a temporary is freed
        before the codec reads it, and the frame then fails its content
        checksum at decompression time. Every payload in specs must
        itself be bound by the caller for the duration of the call."""
        inputs = []
        for kind, payload in specs:
            if kind == "serial" or kind == "raw":
                inputs.append(zl.Input(zl.Type.Serial,
                                       np.frombuffer(payload, dtype=np.uint8)))
            elif kind == "int":
                inputs.append(zl.Input(zl.Type.Numeric,
                                       np.ascontiguousarray(payload, dtype="<i8")))
            elif kind == "float":
                inputs.append(zl.Input(zl.Type.Numeric,
                                       np.ascontiguousarray(payload, dtype="<f8")))
            elif kind == "text":
                data, lens = payload
                inputs.append(zl.Input(zl.Type.String,
                                       np.frombuffer(data, dtype=np.uint8),
                                       np.ascontiguousarray(lens, dtype="<u4")))
        ctx = zl.CCtx()
        ctx.ref_compressor(comp)
        ctx.set_parameter(zl.CParam.FormatVersion, zl.MAX_FORMAT_VERSION)
        return ctx.compress(inputs)

    return compress


def stream_specs(skeleton, streams):
    return [("serial", skeleton)] + list(streams)


def outputs_to_streams(outputs, kinds):
    streams = []
    for out, kind in zip(outputs, kinds):
        raw = out.content.as_bytes()
        if kind == "int":
            streams.append(("int", np.frombuffer(raw, dtype="<i8")))
        elif kind == "float":
            streams.append(("float", np.frombuffer(raw, dtype="<f8")))
        elif kind == "text":
            streams.append(("text", raw))
        else:
            streams.append(("raw", raw))
    return streams


class Timer:
    def __init__(self):
        self.t = 0.0

    def time(self, fn, *args):
        t0 = time.perf_counter()
        r = fn(*args)
        self.t += time.perf_counter() - t0
        return r


def stored(frame_len, page_size):
    """Production storage rule: raw unless compression saves > 20%."""
    return page_size if frame_len * 10 >= 8 * page_size else frame_len


def main():
    dbfile = sys.argv[1]
    max_leaf = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 30
    data = open(dbfile, "rb").read()
    db = Database(data)
    ps = db.page_size
    print(f"{dbfile}: {db.n_pages} pages x {ps} B")

    # production dictionary: 100 sampled pages, 96 KiB target
    rng = random.Random(42)
    sample_pg = rng.sample(range(1, db.n_pages + 1), min(100, db.n_pages))
    samples = [db.page(p) for p in sample_pg]
    zdict = zstandard.train_dictionary(98304, samples)
    zc_nodict = zstandard.ZstdCompressor(level=3)
    zc_dict = zstandard.ZstdCompressor(level=3, dict_data=zdict)
    zd = zstandard.ZstdDecompressor()
    zd_dict = zstandard.ZstdDecompressor(dict_data=zdict)
    ozl = make_openzl()
    dctx = zl.DCtx()

    leaf_pages = [p for p in range(1, db.n_pages + 1)
                  if db.page_kind[p][1] == "table-leaf"]
    other_pages = [p for p in range(1, db.n_pages + 1)
                   if db.page_kind[p][1] != "table-leaf"]
    leaf_pages = leaf_pages[:max_leaf]
    print(f"table-leaf pages in scope: {len(leaf_pages)}; other pages: {len(other_pages)}")

    totals = {}   # arm -> stored bytes over in-scope leaf pages
    raw_totals = {}
    timers = {}
    for arm in ("zstd3-nodict", "zstd3-dict", "ozl-generic", "ozl-structured"):
        totals[arm] = 0
        raw_totals[arm] = 0
        timers[arm] = Timer()
        timers[arm + ":dec"] = Timer()

    splits = {}
    for p in leaf_pages:
        page = db.page(p)
        f = timers["zstd3-nodict"].time(zc_nodict.compress, page)
        assert zd.decompress(f, max_output_size=ps) == page
        totals["zstd3-nodict"] += stored(len(f), ps)
        raw_totals["zstd3-nodict"] += len(f)

        f = timers["zstd3-dict"].time(zc_dict.compress, page)
        assert zd_dict.decompress(f, max_output_size=ps) == page
        totals["zstd3-dict"] += stored(len(f), ps)
        raw_totals["zstd3-dict"] += len(f)

        f = timers["ozl-generic"].time(ozl, [("serial", page)])
        out = timers["ozl-generic:dec"].time(dctx.decompress, f)
        assert out[0].content.as_bytes() == page
        totals["ozl-generic"] += stored(len(f), ps)
        raw_totals["ozl-generic"] += len(f)

        def do_split():
            skel, streams = split_page(db, p)
            splits[p] = (skel, streams)
            return skel, streams

        skel, streams = timers["ozl-structured"].time(do_split)
        kinds = [k for k, _ in streams]
        f = timers["ozl-structured"].time(ozl, stream_specs(skel, streams))

        def do_join():
            outs = dctx.decompress(f)
            assert outs[0].content.as_bytes() == skel
            return join_page(db, p, skel, outputs_to_streams(outs[1:], kinds))

        back = timers["ozl-structured:dec"].time(do_join)
        assert back == page, f"structured round-trip mismatch on page {p}"
        totals["ozl-structured"] += stored(len(f), ps)
        raw_totals["ozl-structured"] += len(f)

    n = len(leaf_pages)
    print(f"\n== table-leaf pages (n={n}, {n * ps} B raw) ==")
    for arm in ("zstd3-nodict", "zstd3-dict", "ozl-generic", "ozl-structured"):
        print(f"{arm:16s} stored {totals[arm]:>12,} B  ratio {n * ps / totals[arm]:5.2f}x  "
              f"raw-frame {raw_totals[arm]:>12,} B  "
              f"enc {n / timers[arm].t:8.0f} pg/s  dec {n / timers[arm + ':dec'].t if timers[arm + ':dec'].t else 0:8.0f} pg/s")

    # other pages: production vs openzl-generic, whole-db completion
    other_tot = {"zstd3-dict": 0, "ozl-generic": 0}
    for p in other_pages:
        page = db.page(p)
        if p == 1:
            other_tot["zstd3-dict"] += ps
            other_tot["ozl-generic"] += ps
            continue
        f = zc_dict.compress(page)
        assert zd_dict.decompress(f, max_output_size=ps) == page
        other_tot["zstd3-dict"] += stored(len(f), ps)
        f = ozl([("serial", page)])
        assert dctx.decompress(f)[0].content.as_bytes() == page
        other_tot["ozl-generic"] += stored(len(f), ps)

    print(f"\n== whole database (in-scope leaves + all other pages) ==")
    scope_raw = (n + len(other_pages)) * ps
    for arm, tot in (("zstd3-dict (production)", totals["zstd3-dict"] + other_tot["zstd3-dict"]),
                     ("ozl-generic", totals["ozl-generic"] + other_tot["ozl-generic"]),
                     ("ozl-structured+generic", totals["ozl-structured"] + other_tot["ozl-generic"])):
        print(f"{arm:26s} stored {tot:>12,} B  ratio {scope_raw / tot:5.2f}x")

    # -- batch arms over consecutive same-owner leaf pages ----------------
    runs = []
    cur = []
    for p in leaf_pages:
        if cur and (p != cur[-1] + 1 or db.page_kind[p][0] != db.page_kind[cur[-1]][0]):
            runs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        runs.append(cur)
    batches = [r[i:i + BATCH] for r in runs for i in range(0, len(r) - BATCH + 1, BATCH)]
    btot = {"zstd3-dict": 0, "ozl-generic": 0, "ozl-structured": 0}
    braw = 0
    for batch in batches:
        pages = [db.page(p) for p in batch]
        blob = b"".join(pages)
        braw += len(blob)
        f = zc_dict.compress(blob)
        assert zd_dict.decompress(f, max_output_size=len(blob)) == blob
        btot["zstd3-dict"] += len(f)
        f = ozl([("serial", blob)])
        assert dctx.decompress(f)[0].content.as_bytes() == blob
        btot["ozl-generic"] += len(f)
        skels = []
        all_cells = []
        for p in batch:
            skel, _streams = splits[p]
            skels.append(skel)
            all_cells.extend(db.parse_table_leaf(p))
        streams = column_streams(all_cells)
        kinds = [k for k, _ in streams]
        skel_blob = b"".join(skels)
        f = ozl(stream_specs(skel_blob, streams))
        outs = dctx.decompress(f)
        skel_back = outs[0].content.as_bytes()
        back = join_pages(db, batch,
                          [skel_back[i * ps:(i + 1) * ps] for i in range(len(batch))],
                          outputs_to_streams(outs[1:], kinds))
        assert back == pages, "batch structured round-trip mismatch"
        btot["ozl-structured"] += len(f)
    print(f"\n== batch-{BATCH} arms ({len(batches)} batches, {braw} B raw) ==")
    if batches:
        for arm in ("zstd3-dict", "ozl-generic", "ozl-structured"):
            print(f"{arm:16s} {btot[arm]:>12,} B  ratio {braw / btot[arm]:5.2f}x")

    # frame overhead on incompressible data
    rnd = rng.randbytes(ps)
    f = ozl([("serial", rnd)])
    print(f"\nopenzl frame overhead on {ps} B of random data: frame {len(f)} B "
          f"(+{len(f) - ps}); zstd3 frame {len(zc_nodict.compress(rnd))} B")


if __name__ == "__main__":
    main()
