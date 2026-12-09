#!/usr/bin/env python3
"""Build the SAM corpus at 64 KiB pages (follow-up to build_corpus.py).

Identical to build_corpus.build_sam -- same test_sam 13-column table,
same NA12878 BAM rows, same insertion path (single executemany, index,
VACUUM) -- except PRAGMA page_size=65536 and the output filename. The
point is to measure the codec arms on real 64 KiB pages rather than on
batched 4 KiB pages as a proxy.

Usage: build_corpus_64k.py OUTDIR [SAM_ROWS]
"""
import os
import sqlite3
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus import BAM, SAM_SCHEMA, _int


def build_sam64k(outdir, n_rows):
    path = os.path.join(outdir, "sam64k.sqlite")
    if os.path.exists(path):
        os.unlink(path)
    proc = subprocess.run(
        ["samtools", "view", BAM], stdout=subprocess.PIPE, text=True, check=True
    )
    con = sqlite3.connect(path)
    con.execute("PRAGMA page_size=65536")
    con.execute("PRAGMA journal_mode=OFF")
    con.execute(SAM_SCHEMA)
    rows = []
    for line in proc.stdout.splitlines()[:n_rows]:
        f = line.split("\t")
        tags = "\t".join(f[11:-1]) if len(f) > 12 else ""
        rg = f[-1][5:] if len(f) >= 12 else ""
        rows.append(
            (
                f[0], _int(f[1]), f[2], _int(f[3]), f[4], f[5], f[6],
                _int(f[7]), _int(f[8]), f[9], f[10], tags, rg,
            )
        )
    con.executemany("INSERT INTO sam VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute("CREATE INDEX sam_pos ON sam(rname, pos)")
    con.commit()
    con.execute("VACUUM")
    con.close()
    print(f"sam64k.sqlite: {len(rows)} rows, {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    outdir = sys.argv[1]
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    os.makedirs(outdir, exist_ok=True)
    build_sam64k(outdir, n_rows)
