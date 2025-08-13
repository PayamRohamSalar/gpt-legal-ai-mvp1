# File: scripts/ask.py
from __future__ import annotations
from pathlib import Path

"""
CLI entrypoint for asking legal questions via the RAG pipeline.

Usage:
  python -m scripts.ask --q "سؤال شما" [--json-out out/ans.json] [--filters '{"section_type":"ماده"}']
"""

import argparse
import json
import sys
from typing import Any, Dict, Optional

from src.rag.pipeline import QAPipeline
from src.rag.answer_builder import AnswerResult


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True, help="User question in Persian")
    ap.add_argument("--json-out", default=None, help="Optional path to save JSON payload")
    ap.add_argument("--filters", default=None, help="Optional JSON string for Chroma 'where' filter")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    filters: Optional[Dict[str, Any]] = None
    if args.filters:
        try:
            filters = json.loads(args.filters)
        except Exception:
            print("Invalid --filters JSON; ignoring.", file=sys.stderr)

    qa = QAPipeline()
    res: AnswerResult = qa.answer(args.q, filters=filters)

    # ---- Pretty print ----
    print("\n===== پاسخ =====\n")
    print(res.answer_text)

    print("\n===== استنادات (JSON) =====\n")
    print(json.dumps(res.json_payload, ensure_ascii=False, indent=2))

    # ---- Save JSON if requested ----

    if args.json_out:
        try:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)   # <-- ساخت پوشه
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res.json_payload, f, ensure_ascii=False, indent=2)
            print(f"\nSaved JSON to: {args.json_out}")
        except Exception as e:
            print(f"\n[warn] Could not write JSON to {args.json_out}: {e}", file=sys.stderr)

    # ---- Validation summary ----
    v = res.validation or {}
    ok = v.get("ok", False)
    if not ok:
        print("\n[validation] Some issues detected:")
        for k in ("quote_mismatches", "bad_refs"):
            items = v.get(k, [])
            if items:
                print(f"  - {k}:")
                for it in items:
                    print(f"    * {it}")
    else:
        print("\n[validation] OK")

if __name__ == "__main__":
    main()
