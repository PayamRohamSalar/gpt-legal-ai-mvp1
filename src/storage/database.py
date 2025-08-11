# -*- coding: utf-8 -*-
"""
Database layer for Phase 2.
Creates and manages SQLite schema (documents, chunks, kv) and provides
bulk upsert/query helpers with sensible pragmas and indices.
All comments/docstrings are in English per project conventions.
"""
from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Iterable, Dict, Any, Optional, List

class Database:
    """SQLite database wrapper with schema initialization and bulk operations."""
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    def connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    # ---- schema ----
    def init_db(self) -> None:
        """Create tables and indices if not exist."""
        con = self.connect()
        cur = con.cursor()

        cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            section_title TEXT,
            doc_title TEXT,
            category TEXT,
            approval_date_raw TEXT,
            approval_date_std TEXT,
            approval_authority TEXT,
            source_file TEXT,
            length_words INTEGER,
            length_chars INTEGER,
            articles INTEGER,
            tabareh INTEGER,
            band INTEGER
        );
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT,
            section_title TEXT,
            chapter_number TEXT,
            chapter_title TEXT,
            section_type TEXT,
            article_number TEXT,
            subsection_type TEXT,
            subsection_number TEXT,
            text TEXT,
            start_idx INTEGER,
            end_idx INTEGER,
            FOREIGN KEY(doc_id) REFERENCES documents(id)
        );
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS kv (
            store TEXT,
            key TEXT,
            value TEXT,
            PRIMARY KEY (store, key)
        );
        """)

        # Helpful indices
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_article ON chunks(article_number);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_section_type ON chunks(section_type);")
        con.commit()

    # ---- kv helpers ----
    def set_kv(self, store: str, key: str, value: str) -> None:
        con = self.connect()
        con.execute("""
            INSERT INTO kv(store, key, value) VALUES(?,?,?)
            ON CONFLICT(store, key) DO UPDATE SET value=excluded.value;
        """, (store, key, value))
        con.commit()

    def get_kv(self, store: str, key: str) -> Optional[str]:
        con = self.connect()
        row = con.execute("SELECT value FROM kv WHERE store=? AND key=?", (store, key)).fetchone()
        return row[0] if row else None

    # ---- upsert documents/chunks ----
    def upsert_documents(self, metas: Iterable[Dict[str, Any]], batch_size: int = 1000) -> int:
        """
        Insert or update document metadata in bulk. Returns count.
        Expects records like those in data/processed/metadata.json.
        """
        con = self.connect()
        cur = con.cursor()
        buf: List[tuple] = []
        count = 0
        sql = """
        INSERT INTO documents(id, section_title, doc_title, category, approval_date_raw,
                              approval_date_std, approval_authority, source_file,
                              length_words, length_chars, articles, tabareh, band)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET
            section_title=excluded.section_title,
            doc_title=excluded.doc_title,
            category=excluded.category,
            approval_date_raw=excluded.approval_date_raw,
            approval_date_std=excluded.approval_date_std,
            approval_authority=excluded.approval_authority,
            source_file=excluded.source_file,
            length_words=excluded.length_words,
            length_chars=excluded.length_chars,
            articles=excluded.articles,
            tabareh=excluded.tabareh,
            band=excluded.band;
        """
        for m in metas:
            buf.append((
                m.get("id"),
                m.get("section_title"),
                m.get("doc_title"),
                m.get("category"),
                m.get("approval_date_raw"),
                m.get("approval_date_std"),
                m.get("approval_authority"),
                m.get("source_file"),
                m.get("length_words"),
                m.get("length_chars"),
                m.get("articles"),
                m.get("tabareh"),
                m.get("band"),
            ))
            if len(buf) >= batch_size:
                cur.executemany(sql, buf); con.commit()
                count += len(buf); buf.clear()
        if buf:
            cur.executemany(sql, buf); con.commit()
            count += len(buf)
        return count

    def upsert_chunks(self, chunks: Iterable[Dict[str, Any]], batch_size: int = 1000) -> int:
        """
        Insert or update text chunks in bulk. Returns count.
        Expects records like those in data/processed/chunks.json.
        """
        con = self.connect()
        cur = con.cursor()
        buf: List[tuple] = []
        count = 0
        sql = """
        INSERT INTO chunks(chunk_id, doc_id, section_title, chapter_number, chapter_title,
                           section_type, article_number, subsection_type, subsection_number,
                           text, start_idx, end_idx)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(chunk_id) DO UPDATE SET
            doc_id=excluded.doc_id,
            section_title=excluded.section_title,
            chapter_number=excluded.chapter_number,
            chapter_title=excluded.chapter_title,
            section_type=excluded.section_type,
            article_number=excluded.article_number,
            subsection_type=excluded.subsection_type,
            subsection_number=excluded.subsection_number,
            text=excluded.text,
            start_idx=excluded.start_idx,
            end_idx=excluded.end_idx;
        """
        for c in chunks:
            buf.append((
                c.get("chunk_id"),
                c.get("doc_id"),
                c.get("section_title"),
                c.get("chapter_number"),
                c.get("chapter_title"),
                c.get("section_type"),
                c.get("article_number"),
                c.get("subsection_type"),
                c.get("subsection_number"),
                c.get("text"),
                c.get("start_idx"),
                c.get("end_idx"),
            ))
            if len(buf) >= batch_size:
                cur.executemany(sql, buf); con.commit()
                count += len(buf); buf.clear()
        if buf:
            cur.executemany(sql, buf); con.commit()
            count += len(buf)
        return count

    # ---- basic getters ----
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        con = self.connect()
        row = con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if not row: return None
        cols = [d[0] for d in con.execute("PRAGMA table_info(documents);")]
        return dict(zip(cols, row))

    def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        con = self.connect()
        row = con.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        if not row: return None
        cols = [d[0] for d in con.execute("PRAGMA table_info(chunks);")]
        return dict(zip(cols, row))
