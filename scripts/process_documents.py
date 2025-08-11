# -*- coding: utf-8 -*-
"""
Phase 1 Orchestrator — Split → Clean → Parse → Metadata → Chunk
Run:
  python -m scripts.process_documents \
    --in_dir data/raw \
    --out_dir data/processed \
    --max_len 1000 --min_len 200 --overlap 100
You can skip steps:
  --skip_split --skip_clean --skip_parse --skip_meta --skip_chunk
And limit docs for a quick dry-run:
  --limit 5
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Make sure we can import the `src` package even if running as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Imports from our pipeline
from src.data_processing import document_splitter as splitter
from src.data_processing import text_processor as cleaner
from src.data_processing import document_parser as parser_mod
from src.data_processing import metadata_generator as meta_mod
from src.data_processing import chunker as chunk_mod


def run_split(in_dir: Path, out_individual: Path, out_metadata_light: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run splitting on all Part*.docx and write two JSONs."""
    files = sorted(in_dir.glob("Part*.docx"))
    if not files:
        print(f"[WARN] No Part*.docx found in {in_dir}")
    all_docs: List[Dict[str, Any]] = []
    all_meta: List[Dict[str, Any]] = []
    for fp in files:
        print(f"[SPLIT] {fp.name}")
        docs, meta = splitter.split_document(fp)
        all_docs.extend(docs)
        all_meta.extend(meta)

    out_individual.parent.mkdir(parents=True, exist_ok=True)
    out_individual.write_text(json.dumps(all_docs, ensure_ascii=False, indent=2), encoding="utf-8")

    out_metadata_light.write_text(json.dumps(all_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SPLIT] Wrote {len(all_docs)} records → {out_individual}")
    print(f"[SPLIT] Wrote light metadata → {out_metadata_light}")
    return all_docs, all_meta


def run_clean(in_json: Path, out_json: Path, limit: int | None) -> List[Dict[str, Any]]:
    """Run text cleaning to add clean_content."""
    records = json.loads(in_json.read_text(encoding="utf-8"))
    if limit is not None:
        records = records[:limit]
    processed = cleaner.process_records(records)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(processed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CLEAN] {len(processed)} records → {out_json}")
    return processed


def run_parse(in_json: Path, out_json: Path, report_json: Path, limit: int | None) -> List[Dict[str, Any]]:
    """Run structural parser (chapters/articles/subsections)."""
    parser_mod.parse_all(in_json, out_json, report_json, limit=limit)
    parsed_docs = json.loads(out_json.read_text(encoding="utf-8"))
    print(f"[PARSE] Parsed {len(parsed_docs)} docs → {out_json}")
    print(f"[PARSE] Report → {report_json}")
    return parsed_docs


def run_metadata(in_split_json: Path, parsed_json: Path | None, out_meta_json: Path, out_report_json: Path) -> List[Dict[str, Any]]:
    """Enrich metadata (date/authority/keywords/length…); optionally use parsed counts."""
    split_records = json.loads(in_split_json.read_text(encoding="utf-8"))
    parsed_index = None
    if parsed_json and parsed_json.exists():
        parsed_docs = json.loads(parsed_json.read_text(encoding="utf-8"))
        parsed_index = meta_mod.build_id_index(parsed_docs)

    metas = meta_mod.generate_metadata(split_records, parsed_index=parsed_index, max_keywords=5)
    out_meta_json.write_text(json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")

    report = meta_mod.summarize_metadata(metas)
    out_report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[META] Saved → {out_meta_json} ({len(metas)} records)")
    print(f"[META] Report → {out_report_json}")
    return metas


def run_chunk(in_parsed_json: Path, out_chunks_json: Path, out_report_json: Path,
              max_len: int, min_len: int, overlap: int) -> List[Dict[str, Any]]:
    """Build RAG chunks with priority: Article > Note > Clause > Sentence."""
    parsed_docs = json.loads(in_parsed_json.read_text(encoding="utf-8"))
    chunks, rpt = chunk_mod.chunk_documents(parsed_docs, max_len=max_len, min_len=min_len, overlap=overlap)
    out_chunks_json.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    out_report_json.write_text(json.dumps(rpt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CHUNK] {len(chunks)} chunks → {out_chunks_json}")
    print(f"[CHUNK] Report → {out_report_json}")
    return chunks


def write_processing_report(out_path: Path,
                            total_docs: int,
                            cleaned_count: int,
                            parsed_stats: Dict[str, Any] | None,
                            meta_summary: Dict[str, Any] | None,
                            chunk_summary: Dict[str, Any] | None) -> None:
    """Aggregate a simple end-to-end report."""
    report: Dict[str, Any] = {
        "total_split_documents": total_docs,
        "total_cleaned": cleaned_count,
    }
    if parsed_stats:
        report["parsed_summary"] = parsed_stats
    if meta_summary:
        report["metadata_summary"] = meta_summary
    if chunk_summary:
        report["chunking_summary"] = chunk_summary

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[REPORT] Pipeline summary → {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Run Phase-1 pipeline end-to-end")
    ap.add_argument("--in_dir", default="data/raw", help="Input directory with Part*.docx")
    ap.add_argument("--out_dir", default="data/processed", help="Output directory for JSON files")
    ap.add_argument("--skip_split", action="store_true", help="Skip splitting")
    ap.add_argument("--skip_clean", action="store_true", help="Skip cleaning")
    ap.add_argument("--skip_parse", action="store_true", help="Skip parsing")
    ap.add_argument("--skip_meta", action="store_true", help="Skip metadata enrichment")
    ap.add_argument("--skip_chunk", action="store_true", help="Skip chunking")
    ap.add_argument("--limit", type=int, default=None, help="Process only first N docs (for rapid testing)")
    ap.add_argument("--max_len", type=int, default=1000, help="Chunk max length")
    ap.add_argument("--min_len", type=int, default=200, help="Chunk min length")
    ap.add_argument("--overlap", type=int, default=100, help="Chunk overlap")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Standard file names (Phase 1)
    f_split = out_dir / "individual_laws.json"
    f_split_meta_light = out_dir / "metadata_light.json"
    f_clean = out_dir / "processed_texts.json"
    f_parsed = out_dir / "documents_parsed.json"
    f_parse_report = out_dir / "parsing_report.json"
    f_meta = out_dir / "metadata.json"
    f_meta_report = out_dir / "metadata_report.json"
    f_chunks = out_dir / "chunks.json"
    f_chunk_report = out_dir / "chunking_report.json"
    f_pipeline_report = out_dir / "processing_report.json"

    # 1) Split
    if not args.skip_split:
        split_docs, split_meta = run_split(in_dir, f_split, f_split_meta_light)
    else:
        print("[SKIP] Split")
        if not f_split.exists():
            raise FileNotFoundError(f"Expected {f_split} to exist when skipping split.")
        split_docs = json.loads(f_split.read_text(encoding="utf-8"))

    total_split = len(split_docs)

    # If limit is set, trim split_docs and write a temp version for downstream
    if args.limit is not None and not args.skip_split:
        # Keep a snapshot for limited processing (do not overwrite main split unless intended)
        f_split_limited = out_dir / "individual_laws_limited.json"
        split_docs_limited = split_docs[:args.limit]
        f_split_limited.write_text(json.dumps(split_docs_limited, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[LIMIT] Wrote limited split ({len(split_docs_limited)}) → {f_split_limited}")

    # 2) Clean
    if not args.skip_clean:
        # If limit set and we didn't skip split, use limited file; else use standard
        in_clean = f_split if (args.limit is None or args.skip_split) else (out_dir / "individual_laws_limited.json")
        _ = run_clean(in_clean, f_clean, limit=None)  # already limited upstream if needed
    else:
        print("[SKIP] Clean")
        if not f_clean.exists():
            raise FileNotFoundError(f"Expected {f_clean} to exist when skipping clean.")
    cleaned_records = json.loads(f_clean.read_text(encoding="utf-8"))
    cleaned_count = len(cleaned_records)

    # 3) Parse
    if not args.skip_parse:
        parser_mod.parse_all(f_clean, f_parsed, f_parse_report, limit=None)
    else:
        print("[SKIP] Parse")
        if not f_parsed.exists():
            raise FileNotFoundError(f"Expected {f_parsed} to exist when skipping parse.")
    parsed_report = json.loads(f_parse_report.read_text(encoding="utf-8")) if f_parse_report.exists() else None

    # 4) Metadata (enrich)
    if not args.skip_meta:
        _ = run_metadata(f_split, f_parsed, f_meta, f_meta_report)
    else:
        print("[SKIP] Metadata")
        if not f_meta.exists():
            raise FileNotFoundError(f"Expected {f_meta} to exist when skipping metadata.")
    meta_summary = json.loads(f_meta_report.read_text(encoding="utf-8")) if f_meta_report.exists() else None

    # 5) Chunk
    if not args.skip_chunk:
        _ = run_chunk(f_parsed, f_chunks, f_chunk_report, args.max_len, args.min_len, args.overlap)
    else:
        print("[SKIP] Chunk")
        if not f_chunks.exists():
            raise FileNotFoundError(f"Expected {f_chunks} to exist when skipping chunk.")
    chunk_summary = json.loads(f_chunk_report.read_text(encoding="utf-8")) if f_chunk_report.exists() else None

    # 6) Final pipeline report
    write_processing_report(
        f_pipeline_report,
        total_docs=total_split,
        cleaned_count=cleaned_count,
        parsed_stats=parsed_report,
        meta_summary=meta_summary,
        chunk_summary=chunk_summary
    )

    print("\n[OK] Phase-1 pipeline completed.")


if __name__ == "__main__":
    main()