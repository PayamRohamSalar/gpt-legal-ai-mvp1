"""Build SQLite FTS5 index over chunks.text for keyword/BM25 retrieval."""
from __future__ import annotations
import sqlite3
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/db/legal_assistant.db")
args = parser.parse_args()

Path(args.db).parent.mkdir(parents=True, exist_ok=True)
con = sqlite3.connect(args.db)
cur = con.cursor()

# Create FTS table if not exists
cur.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='rowid', tokenize='unicode61');")
# Populate from base table
cur.execute("DELETE FROM chunks_fts;")
cur.execute("INSERT INTO chunks_fts(rowid, text) SELECT rowid, text FROM chunks;")
con.commit()
print("FTS index built: chunks_fts")