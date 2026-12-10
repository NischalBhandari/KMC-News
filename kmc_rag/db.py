from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from .config import settings


@contextmanager
def connect():
    with psycopg.connect(settings.database_url, autocommit=False) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        register_vector(conn)
        yield conn


def init_schema() -> None:
    sql = (Path(__file__).resolve().parent.parent / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(sql)
