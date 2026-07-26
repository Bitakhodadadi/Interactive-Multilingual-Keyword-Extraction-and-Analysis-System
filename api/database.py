"""
Database operations for the Keyword Extraction API.

Uses raw sqlite3 (matching the existing project pattern)
with context manager for safe connection handling.
"""

import os
import sqlite3
import hashlib
import json
import time
from contextlib import contextmanager
from typing import Optional

from api.config import DB_PATH


def _generate_doc_id(text: str, language: str) -> str:
    """Generate a deterministic doc_id from text content."""
    hash_hex = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{language}_{hash_hex}"


@contextmanager
def get_db_connection(db_path: str = None):
    """Context manager for SQLite connections."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    # Enable WAL mode for better concurrent access
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ensure_tables():
    """Create tables if they don't exist (idempotent)."""
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS api_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                language TEXT NOT NULL,
                original_text TEXT NOT NULL,
                preprocessed_text TEXT,
                keywords_json TEXT,
                cluster_id INTEGER,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_api_doc_id
            ON api_analyses(doc_id)
        """)


def save_analysis(
    doc_id: str,
    language: str,
    original_text: str,
    preprocessed_text: str,
    keywords: list,
    cluster_id: Optional[int] = None,
) -> int:
    """
    Save an analysis result to the database.

    Returns the row id of the saved record.
    """
    ensure_tables()
    with get_db_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO api_analyses (doc_id, language, original_text,
                                      preprocessed_text, keywords_json,
                                      cluster_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                language,
                original_text,
                preprocessed_text,
                json.dumps(keywords, ensure_ascii=False),
                cluster_id,
                time.strftime("%Y-%m-%dT%H:%M:%S"),
            ),
        )
        return cursor.lastrowid


def get_cluster_keywords(cluster_id: int) -> list:
    """
    Get top keywords for a cluster from the pre-computed cluster_keywords table.
    """
    with get_db_connection() as conn:
        # Check if the table exists
        table_check = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cluster_keywords'"
        ).fetchone()

        if not table_check:
            return []

        rows = conn.execute(
            """
            SELECT keyword, weight
            FROM cluster_keywords
            WHERE cluster_id = ?
            ORDER BY rank
            """,
            (cluster_id,),
        ).fetchall()

        return [{"keyword": row["keyword"], "weight": row["weight"]} for row in rows]


def get_db_size_mb() -> float:
    """Get database file size in megabytes."""
    if not os.path.exists(DB_PATH):
        return 0.0
    return os.path.getsize(DB_PATH) / (1024 * 1024)


def is_db_connected() -> bool:
    """Check if the database file exists and is accessible."""
    try:
        if not os.path.exists(DB_PATH):
            return False
        with get_db_connection() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False
