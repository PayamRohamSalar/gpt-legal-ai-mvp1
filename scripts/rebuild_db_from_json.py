"""Rebuild a fresh SQLite DB from Phase1/2 JSON outputs.

Inputs (defaults):
  data/processed/documents.json  (list of documents)
  data/processed/chunks.json     (list of chunks)
Output:
  data/db/legal_assistant.db

Usage:
  python -m scripts.rebuild_db_from_json \
    --docs data/processed/documents.json \
    --chunks data/processed/chunks.json \
    --out data/db/legal_assistant.db
"""
from __future__ import annotations
import json, sqlite3
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--docs", default="data/processed/documents.json")
parser.add_argument("--chunks", default="data/processed/chunks.json")
parser.add_argument("--out", default="data/db/legal_assistant.db")
args = parser.parse_args()

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
con = sqlite3.connect(args.out)
cur = con.cursor()

# Minimal schema compatible with Phase3 pipeline
cur.execute("DROP TABLE IF EXISTS documents;")
cur.execute("DROP TABLE IF EXISTS chunks;")
cur.execute("DROP TABLE IF EXISTS kv;")

cur.execute(
    "CREATE TABLE documents (
"
    "  id TEXT PRIMARY KEY,
"
    "  doc_title TEXT,
"
    "  doc_type TEXT,
"
    "  year INTEGER,
"
    "  source TEXT
"
    ");"
)
cur.execute(
    "CREATE TABLE chunks (
"
    "  chunk_id TEXT PRIMARY KEY,
"
    "  doc_id TEXT,
"
    "  section_type TEXT,
"
    "  article_number TEXT,
"
    "  text TEXT
"
    ");"
)
cur.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT);")

# Load JSONs
docs = json.loads(Path(args.docs).read_text(encoding="utf-8"))
chs = json.loads(Path(args.chunks).read_text(encoding="utf-8"))

# Insert
cur.executemany(
    "INSERT INTO documents(id, doc_title, doc_type, year, source) VALUES(?,?,?,?,?)",
    [(
        d.get("id"), d.get("doc_title"), d.get("doc_type"), d.get("year"), d.get("source")
    ) for d in docs]
)
cur.executemany(
    "INSERT INTO chunks(chunk_id, doc_id, section_type, article_number, text) VALUES(?,?,?,?,?)",
    [(
        c.get("chunk_id"), c.get("doc_id"), c.get("section_type"), c.get("article_number"), c.get("text")
    ) for c in chs]
)
con.commit()
print(f"[OK] Rebuilt DB at {args.out}")