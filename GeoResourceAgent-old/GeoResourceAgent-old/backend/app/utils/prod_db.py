"""
Prod agent SQLite DB: register uploaded CSV in the "running" table so csv_to_database_table can load it.
Uses same layout as src (database/{userID}.db, running table with data/type/description).
"""
import os
import sqlite3
import logging

from app.core.config import _BACKEND_ROOT

logger = logging.getLogger("geoagent.prod_db")

DATABASE_DIR = os.path.join(_BACKEND_ROOT, "database")
# Use TEXT for data so path strings are stored/retrieved correctly (src tools expect path as string)
RUNNING_TABLE_COLUMNS = {"data": "TEXT", "type": "TEXT", "description": "TEXT"}


def _ensure_database_and_running_table(conversation_id: int) -> str:
    """Ensure database/conv_{id}.db and running table exist. Returns absolute path to the db file."""
    os.makedirs(DATABASE_DIR, exist_ok=True)
    db_name = f"conv_{conversation_id}"
    db_path = os.path.join(DATABASE_DIR, f"{db_name}.db")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='running';"
    )
    if cur.fetchone() is None:
        cols = ", ".join(f"{k} {v}" for k, v in RUNNING_TABLE_COLUMNS.items())
        cur.execute(f"CREATE TABLE running ({cols});")
        conn.commit()
    conn.close()
    return db_path


def register_csv_for_prod_agent(conversation_id: int, attachment_path: str) -> int | None:
    """
    Register an uploaded CSV file in the prod agent's running table for this conversation.
    Call this when the user sends a message with a CSV attachment.

    Args:
        conversation_id: Conversation ID (used as userID = conv_{id}).
        attachment_path: Absolute path to the uploaded CSV file on disk.

    Returns:
        The rowid of the inserted running table row, or None if path is invalid or not a CSV.
    """
    if not attachment_path or not attachment_path.strip().lower().endswith(".csv"):
        return None
    path = os.path.abspath(attachment_path)
    if not os.path.isfile(path):
        logger.warning("register_csv_for_prod_agent: file not found %s", path)
        return None
    try:
        _ensure_database_and_running_table(conversation_id)
        db_path = os.path.join(DATABASE_DIR, f"conv_{conversation_id}.db")
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO running (data, type, description) VALUES (?, ?, ?);",
            (path, "userinput", "Uploaded CSV"),
        )
        row_id = cur.lastrowid
        conn.commit()
        conn.close()
        logger.info(
            "Registered CSV for prod agent: conv_%s rowid=%s path=%s",
            conversation_id,
            row_id,
            path,
        )
        return row_id
    except Exception as e:
        logger.exception("register_csv_for_prod_agent failed: %s", e)
        return None


def is_csv_attachment(attachment_path: str | None) -> bool:
    """True if attachment_path looks like a CSV file."""
    if not attachment_path or not attachment_path.strip():
        return False
    return attachment_path.strip().lower().endswith(".csv")
