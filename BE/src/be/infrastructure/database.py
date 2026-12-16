import os
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from be.config import settings

_PARQUET_LOCK = threading.Lock()


@dataclass(frozen=True)
class UserSampleRecord:
    id: str
    filename: str
    thumb_filename: str
    category: str
    caption: str
    x: float
    y: float
    z: float
    created_at: str


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_samples (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL DEFAULT '',
            thumb_filename TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            caption TEXT NOT NULL DEFAULT '',
            x REAL NOT NULL,
            y REAL NOT NULL,
            z REAL NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_user_samples_created_at
        ON user_samples(created_at DESC);
        """
    )


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    settings.USER_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.USER_DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        _ensure_schema(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        _ensure_schema(conn)


def insert_user_sample(
    sample_id: str,
    filename: str,
    thumb_filename: str,
    x: float,
    y: float,
    z: float,
    category: str = "",
    caption: str = "",
) -> UserSampleRecord:
    created_at = datetime.now(UTC).isoformat()
    record = UserSampleRecord(
        id=sample_id,
        filename=filename,
        thumb_filename=thumb_filename,
        category=category.strip(),
        caption=caption.strip(),
        x=x,
        y=y,
        z=z,
        created_at=created_at,
    )
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO user_samples (
                id, filename, thumb_filename, category, caption, x, y, z, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                record.id,
                record.filename,
                record.thumb_filename,
                record.category,
                record.caption,
                record.x,
                record.y,
                record.z,
                record.created_at,
            ),
        )
    return record


def insert_user_samples_batch(
    items: Sequence[tuple[str, str, str, float, float, float, str, str]],
) -> list[UserSampleRecord]:
    if not items:
        return []

    created_at = datetime.now(UTC).isoformat()
    records = [
        UserSampleRecord(
            id=str(sample_id),
            filename=str(filename),
            thumb_filename=str(thumb_filename),
            category=str(category).strip(),
            caption=str(caption).strip(),
            x=float(x),
            y=float(y),
            z=float(z),
            created_at=created_at,
        )
        for sample_id, filename, thumb_filename, x, y, z, category, caption in items
    ]

    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO user_samples (
                id, filename, thumb_filename, category, caption, x, y, z, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                (
                    r.id,
                    r.filename,
                    r.thumb_filename,
                    r.category,
                    r.caption,
                    r.x,
                    r.y,
                    r.z,
                    r.created_at,
                )
                for r in records
            ],
        )

    return records


def _user_features_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("category", pa.string()),
            pa.field("caption", pa.string()),
            pa.field("x", pa.float32()),
            pa.field("y", pa.float32()),
            pa.field("z", pa.float32()),
            pa.field("embedding", pa.list_(pa.float32(), settings.EMBEDDING_DIM)),
            pa.field("created_at", pa.string()),
        ]
    )


def _records_to_arrow_table(
    records: Sequence[dict[str, Any]], schema: pa.Schema
) -> pa.Table:
    dim = settings.EMBEDDING_DIM
    embeddings_arr = np.vstack(
        [np.asarray(r["embedding"], dtype=np.float32).reshape(dim) for r in records]
    )
    emb_array = pa.FixedSizeListArray.from_arrays(
        pa.array(embeddings_arr.reshape(-1), type=pa.float32()),
        list_size=dim,
    )
    return pa.table(
        {
            "id": pa.array([str(r["id"]) for r in records], type=pa.string()),
            "category": pa.array(
                [str(r.get("category", "")) for r in records], type=pa.string()
            ),
            "caption": pa.array(
                [str(r.get("caption", "")) for r in records], type=pa.string()
            ),
            "x": pa.array([float(r["x"]) for r in records], type=pa.float32()),
            "y": pa.array([float(r["y"]) for r in records], type=pa.float32()),
            "z": pa.array([float(r["z"]) for r in records], type=pa.float32()),
            "embedding": emb_array,
            "created_at": pa.array(
                [str(r["created_at"]) for r in records], type=pa.string()
            ),
        },
        schema=schema,
    )


def persist_features_to_parquet(records: Sequence[dict[str, Any]]) -> Path:
    target_path = settings.USER_FEATURES_PATH
    if not records:
        return target_path

    schema = _user_features_schema()
    new_table = _records_to_arrow_table(records, schema)

    with _PARQUET_LOCK:
        if target_path.exists():
            existing_table = pq.read_table(target_path)
            if existing_table.schema != schema:
                existing_table = existing_table.cast(schema)
            combined = pa.concat_tables([existing_table, new_table])
        else:
            combined = new_table

        ids = combined.column("id").to_pylist()
        seen: set[str] = set()
        keep_indices_rev: list[int] = []
        for idx in range(len(ids) - 1, -1, -1):
            row_id = ids[idx]
            if row_id not in seen:
                seen.add(row_id)
                keep_indices_rev.append(idx)

        if len(keep_indices_rev) < len(ids):
            keep_indices_rev.reverse()
            deduped = combined.take(keep_indices_rev)
        else:
            deduped = combined

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".parquet.tmp")
        try:
            pq.write_table(deduped, tmp_path, compression="snappy")
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return target_path


def list_user_samples() -> list[UserSampleRecord]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, thumb_filename, category, caption, x, y, z, created_at
            FROM user_samples
            ORDER BY created_at DESC;
            """
        ).fetchall()

    return [
        UserSampleRecord(
            id=str(row["id"]),
            filename=str(row["filename"]),
            thumb_filename=str(row["thumb_filename"]),
            category=str(row["category"]),
            caption=str(row["caption"]),
            x=float(row["x"]),
            y=float(row["y"]),
            z=float(row["z"]),
            created_at=str(row["created_at"]),
        )
        for row in rows
    ]
