"""SQLite helpers for documents & chunks."""
from __future__ import annotations
import sqlite3
from typing import Any, Dict, Iterable, Optional

from .config import settings

class SQLite:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.SQLITE_DB_PATH
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,))
        row = cur.fetchone()
        return dict(row) if row else None

    def get_doc(self, doc_id: str) -> Optional[Dict[str, Any]]:
        cur = self.conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,))
        row = cur.fetchone()
        return dict(row) if row else None

    def get_chunks(self, chunk_ids: Iterable[str]):
        q = f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' for _ in chunk_ids)})"
        cur = self.conn.execute(q, list(chunk_ids))
        return [dict(r) for r in cur.fetchall()]

    def search_kw(self, query: str, limit: int = 10):
        # Requires FTS built by scripts/build_keyword_index.py
        sql = (
            "SELECT c.rowid as rowid, c.chunk_id, c.doc_id, c.section_type, c.article_number, c.text, "
            "bm25(chunks_fts) as score "
            "FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?"
        )
        try:
            cur = self.conn.execute(sql, (query, limit))
            return [dict(r) for r in cur.fetchall()]
        except sqlite3.OperationalError:
            return []