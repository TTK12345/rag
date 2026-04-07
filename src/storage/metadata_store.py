"""SQLite-backed metadata store for documents and chunks."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


class MetadataStore:
    """Persist document and chunk metadata in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    section_hint TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    text TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                """
            )

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        file_path: str,
        file_hash: str,
        status: str = "uploaded",
    ) -> None:
        """Insert or update a document record."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, file_path, file_hash, status, uploaded_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    file_path = excluded.file_path,
                    file_hash = excluded.file_hash,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (doc_id, filename, file_path, file_hash, status, now, now),
            )

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Return one document record by id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        """Return document records with chunk counts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    d.doc_id,
                    d.filename,
                    d.file_hash,
                    d.status,
                    d.uploaded_at,
                    d.updated_at,
                    COALESCE(c.chunk_count, 0) AS chunk_count
                FROM documents d
                LEFT JOIN (
                    SELECT doc_id, COUNT(*) AS chunk_count
                    FROM chunks
                    GROUP BY doc_id
                ) c ON d.doc_id = c.doc_id
                ORDER BY d.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def set_document_status(self, doc_id: str, status: str) -> None:
        """Update indexing status for a document."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE doc_id = ?",
                (status, now, doc_id),
            )

    def get_chunk_hash_map(self, doc_id: str) -> dict[str, str]:
        """Return existing chunk_id -> content_hash mapping for a document."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, content_hash FROM chunks WHERE doc_id = ?",
                (doc_id,),
            ).fetchall()
        return {row["chunk_id"]: row["content_hash"] for row in rows}

    def upsert_chunks(self, chunks: Iterable[Any]) -> None:
        """Insert or update chunk rows from dictionaries or dataclasses."""
        now = datetime.now(UTC).isoformat()
        serialized_chunks: list[dict[str, Any]] = []
        for chunk in chunks:
            if is_dataclass(chunk):
                serialized_chunks.append(asdict(chunk))
            elif isinstance(chunk, dict):
                serialized_chunks.append(chunk)
            else:
                raise TypeError("chunk must be a dataclass or dict")

        if not serialized_chunks:
            return

        rows = [
            (
                chunk["chunk_id"],
                chunk["doc_id"],
                chunk["page"],
                chunk["char_start"],
                chunk["char_end"],
                chunk["section_hint"],
                chunk["content_hash"],
                chunk["text"],
                now,
            )
            for chunk in serialized_chunks
        ]

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, page, char_start, char_end,
                    section_hint, content_hash, text, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    page = excluded.page,
                    char_start = excluded.char_start,
                    char_end = excluded.char_end,
                    section_hint = excluded.section_hint,
                    content_hash = excluded.content_hash,
                    text = excluded.text,
                    updated_at = excluded.updated_at
                """,
                rows,
            )

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        """Delete chunk rows by chunk ids."""
        if not chunk_ids:
            return
        with self._connect() as conn:
            conn.executemany(
                "DELETE FROM chunks WHERE chunk_id = ?",
                [(chunk_id,) for chunk_id in chunk_ids],
            )

    def list_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        """Return all chunks for a document ordered by page and offset."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_id, page, char_start, char_end,
                       section_hint, content_hash, text
                FROM chunks
                WHERE doc_id = ?
                ORDER BY page ASC, char_start ASC
                """,
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_chunks_for_retrieval(self, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Return chunk rows for sparse retrieval."""
        with self._connect() as conn:
            if not doc_ids:
                rows = conn.execute(
                    """
                    SELECT chunk_id, doc_id, page, text
                    FROM chunks
                    ORDER BY updated_at DESC
                    """
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"""
                    SELECT chunk_id, doc_id, page, text
                    FROM chunks
                    WHERE doc_id IN ({placeholders})
                    ORDER BY updated_at DESC
                    """,
                    tuple(doc_ids),
                ).fetchall()
        return [dict(row) for row in rows]

    def count_chunks(self, doc_id: str) -> int:
        """Return number of chunks for a given document."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM chunks WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return int(row["c"])
