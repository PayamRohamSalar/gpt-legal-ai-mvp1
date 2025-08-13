"""Re-embed chunks with E5 'passage:' prefix and upsert into Chroma."""
from __future__ import annotations
import argparse
import sqlite3
from typing import List
import chromadb
from chromadb.utils import embedding_functions

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/db/legal_assistant.db")
parser.add_argument("--vstore", default="data/vector")
parser.add_argument("--collection", default="legal_chunks")
parser.add_argument("--batch_size", type=int, default=64)
args = parser.parse_args()

con = sqlite3.connect(args.db)
con.row_factory = sqlite3.Row
chunks = con.execute("SELECT chunk_id, text FROM chunks").fetchall()
client = chromadb.PersistentClient(path=args.vstore)
coll = client.get_or_create_collection(args.collection)

# Use default embedding function configured in Chroma runtime, or rely on server-side if any.
# If using sentence-transformers locally, configure client accordingly.

def batched(iterable: List, n: int):
    for i in range(0, len(iterable), n):
        yield iterable[i:i+n]

for batch in batched(chunks, args.batch_size):
    ids = [r["chunk_id"] for r in batch]
    texts = ["passage: " + (r["text"] or "") for r in batch]
    coll.upsert(ids=ids, documents=texts)

print("Re-embed completed with 'passage:' prefix (stored as documents).")