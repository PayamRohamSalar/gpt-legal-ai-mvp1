# -*- coding: utf-8 -*-
"""
CLI to build the vector index end-to-end for Phase 2.
Example:
python scripts/build_vector_index.py \
  --chunks data/processed/chunks.json \
  --meta data/processed/metadata.json \
  --db data/db/legal_assistant.db \
  --vstore data/vector \
  --embed_mode local \
  --model_name intfloat/multilingual-e5-base \
  --batch_size 64
"""
from __future__ import annotations
import argparse
from pathlib import Path
from rich import print as rprint
from rich.table import Table
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))  # add project root to sys.path


from src.llm.embeddings import LocalSentenceTransformerEmbedding, OpenAIEmbedding
from src.rag.index_builder import build_index

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--vstore", type=Path, required=True)
    p.add_argument("--collection", type=str, default="legal_chunks")
    p.add_argument("--embed_mode", type=str, choices=["local", "openai"], default="local")
    p.add_argument("--model_name", type=str, default="intfloat/multilingual-e5-base")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--normalize", action="store_true", default=True)
    return p.parse_args()

def make_embedder(mode: str, model_name: str, normalize: bool, batch_size: int):
    if mode == "local":
        return LocalSentenceTransformerEmbedding(model_name=model_name, normalize=normalize, batch_size=batch_size)
    else:
        return OpenAIEmbedding(model="text-embedding-3-large", normalize=normalize, batch_size=1000)

def main():
    args = parse_args()
    embedder = make_embedder(args.embed_mode, args.model_name, args.normalize, args.batch_size)

    rprint("[bold cyan]Building vector index...[/bold cyan]")
    summary = build_index(
        chunks_path=args.chunks,
        meta_path=args.meta,
        db_path=args.db,
        vstore_dir=args.vstore,
        embedder=embedder,
        collection_name=args.collection,
        batch_size=args.batch_size,
        record_version=True
    )

    table = Table(title="Index Build Summary")
    table.add_column("Metric"); table.add_column("Value")
    for k in ["documents_in_db", "chunks_in_db", "vectors_in_store", "duration_sec", "sample_search_ok"]:
        table.add_row(k, str(summary.get(k)))
    rprint(table)

    # quick demo searches
    from src.vector_store.vector_store import VectorStore
    vs = VectorStore(args.vstore, collection_name=args.collection)
    samples = ["ماده واحده", "هیئت بدوی", "آیین‌نامه اجرایی"]
    rprint("[bold green]Sample semantic searches:[/bold green]")
    for q in samples:
        qemb = embedder.embed_query(q)
        res = vs.semantic_search(qemb, top_k=5, where=None)
        ids = res.get("ids", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        rprint(f"\n[bold]{q}[/bold] → top {len(ids)} hits")
        for i, mid in enumerate(ids):
            m = metas[i] if i < len(metas) else {}
            s_type = m.get("section_type")
            art = m.get("article_number")
            doc = m.get("doc_id")
            rprint(f"  {i+1:>2}. {mid} | {doc} | {s_type} {art}")

if __name__ == "__main__":
    main()
