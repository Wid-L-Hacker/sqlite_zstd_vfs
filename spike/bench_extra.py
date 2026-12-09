#!/usr/bin/env python3
"""Add-on measurements: SAM at 16 KiB pages (the page size test_sam
itself uses with this data), an extra zstd level-9 dictionary baseline
(the level test_sam uses), and larger structured batches on the 4 KiB
corpus. Reuses bench.py's codec plumbing.

Usage: bench_extra.py corpus/sam16k.sqlite corpus/sam.sqlite
"""
import random
import sys

import zstandard
import openzl.ext as zl

sys.path.insert(0, "repo/spike")
from pageparse import Database, column_streams, join_page, join_pages, split_page
from bench import make_openzl, outputs_to_streams, stored, stream_specs


def run_db(dbfile, with_batch64=False):
    data = open(dbfile, "rb").read()
    db = Database(data)
    ps = db.page_size
    rng = random.Random(42)
    samples = [db.page(p) for p in rng.sample(range(1, db.n_pages + 1), min(100, db.n_pages))]
    zdict = zstandard.train_dictionary(98304, samples)
    arms = {
        "zstd3-dict": zstandard.ZstdCompressor(level=3, dict_data=zdict),
        "zstd9-dict": zstandard.ZstdCompressor(level=9, dict_data=zdict),
    }
    zds = {k: zstandard.ZstdDecompressor(dict_data=zdict) for k in arms}
    ozl = make_openzl()
    dctx = zl.DCtx()
    leaf = [p for p in range(1, db.n_pages + 1) if db.page_kind[p][1] == "table-leaf"]
    tot = {k: 0 for k in list(arms) + ["ozl-generic", "ozl-structured"]}
    splits = {}
    for p in leaf:
        page = db.page(p)
        for name, zc in arms.items():
            f = zc.compress(page)
            assert zds[name].decompress(f, max_output_size=ps) == page
            tot[name] += stored(len(f), ps)
        f = ozl([("serial", page)])
        assert dctx.decompress(f)[0].content.as_bytes() == page
        tot["ozl-generic"] += stored(len(f), ps)
        skel, streams = split_page(db, p)
        splits[p] = (skel, streams)
        kinds = [k for k, _ in streams]
        f = ozl(stream_specs(skel, streams))
        outs = dctx.decompress(f)
        assert join_page(db, p, skel, outputs_to_streams(outs[1:], kinds)) == page
        tot["ozl-structured"] += stored(len(f), ps)
    raw = len(leaf) * ps
    print(f"\n{dbfile}: {len(leaf)} leaf pages x {ps} B = {raw} B raw")
    for name, t in tot.items():
        print(f"  {name:16s} stored {t:>12,} B  ratio {raw / t:5.2f}x")

    if with_batch64:
        runs, cur = [], []
        for p in leaf:
            if cur and (p != cur[-1] + 1 or db.page_kind[p][0] != db.page_kind[cur[-1]][0]):
                runs.append(cur)
                cur = []
            cur.append(p)
        if cur:
            runs.append(cur)
        for bsz in (64,):
            batches = [r[i:i + bsz] for r in runs for i in range(0, len(r) - bsz + 1, bsz)]
            btot = {"zstd3-dict": 0, "ozl-generic": 0, "ozl-structured": 0}
            braw = 0
            for batch in batches:
                pages = [db.page(p) for p in batch]
                blob = b"".join(pages)
                braw += len(blob)
                f = arms["zstd3-dict"].compress(blob)
                assert zds["zstd3-dict"].decompress(f, max_output_size=len(blob)) == blob
                btot["zstd3-dict"] += len(f)
                f = ozl([("serial", blob)])
                assert dctx.decompress(f)[0].content.as_bytes() == blob
                btot["ozl-generic"] += len(f)
                skels = [splits[p][0] for p in batch]
                cells = []
                for p in batch:
                    cells.extend(db.parse_table_leaf(p))
                streams = column_streams(cells)
                kinds = [k for k, _ in streams]
                skel_blob = b"".join(skels)
                f = ozl(stream_specs(skel_blob, streams))
                outs = dctx.decompress(f)
                sb = outs[0].content.as_bytes()
                back = join_pages(db, batch,
                                  [sb[i * ps:(i + 1) * ps] for i in range(len(batch))],
                                  outputs_to_streams(outs[1:], kinds))
                assert back == pages
                btot["ozl-structured"] += len(f)
            print(f"  batch-{bsz} ({len(batches)} batches, {braw} B raw):")
            for name, t in btot.items():
                print(f"    {name:16s} {t:>12,} B  ratio {braw / t:5.2f}x")


if __name__ == "__main__":
    run_db(sys.argv[1])
    run_db(sys.argv[2], with_batch64=True)
