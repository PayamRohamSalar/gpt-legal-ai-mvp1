"""CLI to run the QA pipeline from terminal."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

from src.rag.pipeline import QAPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--q", "--question", dest="q", required=True, help="Persian question")
parser.add_argument("--filters", dest="filters", default=None, help="JSON filters for metadata")
parser.add_argument("--json-out", dest="json_out", default=None, help="Path to save JSON result")
args = parser.parse_args()

qa = QAPipeline()
filters = json.loads(args.filters) if args.filters else None
res = qa.answer(args.q, filters=filters)
print("\n===== پاسخ =====\n")
print(res["answer_text"])
print("\n===== استنادات (JSON) =====\n")
print(json.dumps(res["citations"], ensure_ascii=False, indent=2))

if args.json_out:
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved JSON to {args.json_out}")