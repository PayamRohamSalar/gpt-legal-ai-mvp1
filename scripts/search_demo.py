# -*- coding: utf-8 -*-
"""
Simple search demo:
python scripts/search_demo.py --vstore data/vector --collection legal_chunks --query "آیین‌نامه اجرایی"
"""
from __future__ import annotations
import argparse
from pathlib import Path
from rich import print as rprint
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))  # add project root to sys.path


from src.llm.embeddings import LocalSentenceTransformerEmbedding
from src.vector_store.vector_store import VectorStore

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vstore", type=Path, required=True)
    p.add_argument("--collection", type=str, default="legal_chunks")
    p.add_argument("--model_name", type=str, default="intfloat/multilingual-e5-base")
    p.add_argument("--query", type=str, required=True)
    p.add_argument("--top_k", type=int, default=5)
    return p.parse_args()

def main():
    args = parse_args()
    emb = LocalSentenceTransformerEmbedding(model_name=args.model_name, normalize=True, batch_size=64)
    vs = VectorStore(args.vstore, collection_name=args.collection)
    qemb = emb.embed_query(args.query)
    res = vs.semantic_search(qemb, top_k=args.top_k, where=None)
    ids = res.get("ids", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    docs = res.get("documents", [[]])[0]  # may be None if we didn't pass documents
    rprint(f"[bold]Query:[/bold] {args.query}")
    for i, cid in enumerate(ids):
        m = metas[i] if i < len(metas) else {}
        snippet = (docs[i][:120] + "…") if docs and i < len(docs) and docs[i] else ""
        rprint(f"{i+1:>2}. {cid} | doc={m.get('doc_id')} | {m.get('section_type')} {m.get('article_number')} | {snippet}")

if __name__ == "__main__":
    main()
