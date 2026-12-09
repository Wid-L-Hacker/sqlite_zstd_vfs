#!/usr/bin/env python3
"""Build the spike corpora as plain SQLite database files.

Two corpora, both drawn from this repo's own test fixtures:
- sam.sqlite: the test_sam table (13 declared columns) over a subsample of
  the in-repo NA12878 BAM, built with plain SQLite at the default 4 KiB
  page size (test_sam itself uses the zstd VFS at 16 KiB; here we want
  raw pages, so we build uncompressed and extract pages ourselves).
- chinook.sqlite: the Chinook sample database used by the roundtrip
  tests, downloaded from its canonical source.

Usage: build_corpus.py OUTDIR [SAM_ROWS]
"""
import os
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BAM = os.path.join(HERE, "..", "test", "NA12878.chr21:20000000-22500000.bam")
CHINOOK_URL = "https://github.com/lerocha/chinook-database/raw/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"

SAM_SCHEMA = """CREATE TABLE sam(qname TEXT NOT NULL, flag INTEGER NOT NULL, rname TEXT,
pos INTEGER, mapq INTEGER, cigar TEXT, rnext TEXT, pnext INTEGER, tlen INTEGER,
seq TEXT NOT NULL, qual TEXT, tags TEXT, rg TEXT)"""


def _int(s):
    try:
        return int(s)
    except ValueError:
        return 0


def build_sam(outdir, n_rows):
    path = os.path.join(outdir, "sam.sqlite")
    if os.path.exists(path):
        os.unlink(path)
    proc = subprocess.run(
        ["samtools", "view", BAM], stdout=subprocess.PIPE, text=True, check=True
    )
    con = sqlite3.connect(path)
    con.execute("PRAGMA page_size=4096")
    con.execute("PRAGMA journal_mode=OFF")
    con.execute(SAM_SCHEMA)
    rows = []
    for line in proc.stdout.splitlines()[:n_rows]:
        f = line.split("\t")
        tags = "\t".join(f[11:-1]) if len(f) > 12 else ""
        rg = f[-1][5:] if len(f) >= 12 else ""
        rows.append(
            (
                f[0], _int(f[1]), f[2], _int(f[3]), _int(f[4]), f[5], f[6],
                _int(f[7]), _int(f[8]), f[9], f[10], tags, rg,
            )
        )
    con.executemany("INSERT INTO sam VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute("CREATE INDEX sam_pos ON sam(rname, pos)")
    con.commit()
    con.execute("VACUUM")
    con.close()
    print(f"sam.sqlite: {len(rows)} rows, {os.path.getsize(path)} bytes")


def build_chinook(outdir):
    path = os.path.join(outdir, "chinook.sqlite")
    subprocess.run(["wget", "-nv", "-O", path, CHINOOK_URL], check=True)
    print(f"chinook.sqlite: {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    outdir = sys.argv[1]
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    os.makedirs(outdir, exist_ok=True)
    build_sam(outdir, n_rows)
    build_chinook(outdir)
