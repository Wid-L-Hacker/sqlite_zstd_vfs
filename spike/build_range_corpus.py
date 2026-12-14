#!/usr/bin/env python3
"""Build the round-2 spike's synthetic GRI-style range corpus.

A 200k-row table of genomic-range-shaped data: integer-dense (rid, beg,
end, lvl), sorted by (rid, beg) as range tables typically are, plus a
nullable text column, a nullable real column, a low-cardinality text
column, and a nullable blob column. Every value conforms to the declared
schema (the schema-conforming arm's precondition), with real NULLs in the
nullable columns so the null-bitmap path is exercised. Deterministic:
fixed RNG seed.

Usage: build_range_corpus.py OUTDIR [ROWS]
"""
import os
import random
import sqlite3
import sys

SCHEMA = """CREATE TABLE ranges(rid INTEGER NOT NULL, beg INTEGER NOT NULL,
end INTEGER NOT NULL, lvl INTEGER NOT NULL, name TEXT, score REAL,
src TEXT NOT NULL, aux BLOB)"""

N_REFS = 25


def build(outdir, n_rows):
    path = os.path.join(outdir, "range.sqlite")
    if os.path.exists(path):
        os.unlink(path)
    rng = random.Random(20261213)
    gene_pool = ["GENE%05d" % i for i in range(4000)]
    gene_pool += ["NR_%06d" % i for i in range(1000)]
    srcs = ["refseq", "ensembl", "ucsc", "genbank"]
    src_w = [55, 25, 15, 5]
    lvl_w = [40, 25, 15, 8, 5, 3, 2, 2]
    rows = []
    per_ref = n_rows // N_REFS
    for rid in range(N_REFS):
        beg = rng.randint(0, 10000)
        for _ in range(per_ref):
            beg += rng.randint(2000, 60000)
            end = beg + rng.randint(120, 40000)
            lvl = rng.choices(range(8), weights=lvl_w)[0]
            name = None if rng.random() < 0.12 else rng.choice(gene_pool)
            score = None if rng.random() < 0.20 else round(rng.uniform(0, 100), 3)
            src = rng.choices(srcs, weights=src_w)[0]
            aux = None if rng.random() < 0.30 else rng.randbytes(8)
            rows.append((rid, beg, end, lvl, name, score, src, aux))
    rows = rows[:n_rows]
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute(SCHEMA)
    con.executemany("INSERT INTO ranges VALUES(?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    print(f"range.sqlite: {len(rows)} rows, {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    outdir = sys.argv[1]
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    os.makedirs(outdir, exist_ok=True)
    build(outdir, n_rows)
