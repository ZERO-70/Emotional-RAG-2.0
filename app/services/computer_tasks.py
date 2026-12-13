"""Computer use: characters hand tasks to a worker running on her Windows PC.

The PC can't be reached from here, so nothing is pushed to it. Instead:

  * a character calls `use_computer(task)` mid-reply; the task is queued here
    and the tool returns at once (a desktop task takes minutes, far longer
    than one reply may block);
  * the Windows worker polls GET /computer/next, runs the task, and posts the
    outcome to POST /computer/result;
  * the Telegram bot polls GET /computer/done, has the character tell her how
    it went, then acks it.

The queue is one SQLite table. session_id (request.user, e.g. "bird9922") is
attached here on the backend, never taken from the model, so a result always
goes back to the character that asked.

A task is only queued while the worker is alive (it polled recently). A task
that sat queued for hours and then started clicking the moment she logged in
would be a nasty surprise, so an offline PC is reported back to the character
instead.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

_DB_FILE = Path(__file__).resolve().parents[2] / "data" / "computer_tasks.db"

TOOL_NAME = "use_computer"

# The Telegram bot opens every result-delivery prompt with this (see
# _computer_result_prompt in telegram-messenger/bot.py; keep the two in step).
# Those turns get no computer tool: the summary carries text read off the
# screen, and a result must never be able to start the next task.
RESULT_PROMPT_PREFIX = "[The task you sent to my computer"

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None

# When the worker last polled (epoch seconds). In memory on purpose: after a
# restart the worker is seen again within one poll interval.
_worker_last_seen: float = 0.0


def _db() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _DB_FILE.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(str(_DB_FILE), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute(
            """CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                task TEXT NOT NULL,
                status TEXT NOT NULL,          -- queued | running | done | failed
                summary TEXT,
                screenshot_b64 TEXT,
                created REAL NOT NULL,
                started REAL,
                finished REAL,
                delivered REAL
            )"""
        )
        _conn.commit()
    return _conn


def is_enabled() -> bool:
    return bool(settings.enable_computer_tool and settings.computer_token)


def worker_online() -> bool:
    """Polled recently, or busy: the worker doesn't poll while running a task."""
    if time.time() - _worker_last_seen <= settings.computer_worker_offline_after_s:
        return True
    cutoff = time.time() - settings.computer_task_stale_after_s
    with _lock:
        busy = _db().execute(
            "SELECT 1 FROM tasks WHERE status='running' AND started >= ? LIMIT 1", (cutoff,)
        ).fetchone()
    return busy is not None


def get_tool() -> list[dict]:
    """The one tool offered on every Telegram turn (~120 tokens, cached)."""
    return [{
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Do something on her Windows computer: open apps or websites, click, "
                "type, look something up, fill in or check something. Only use this "
                "when she asks you to do something on her computer. It runs in the "
                "background and takes a few minutes; you'll be told how it went "
                "afterwards, so don't make up the outcome. Describe the task fully "
                "and plainly, as an instruction someone could follow without seeing "
                "this chat."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Complete instruction for what to do on her computer.",
                    },
                },
                "required": ["task"],
            },
        },
    }]


def card_note() -> str:
    """Appended to the cached card (static, so it never breaks the cache)."""
    return (
        "\n\n## Her computer\n"
        f"You can do things on her Windows computer with the {TOOL_NAME} tool, but "
        "only when she asks you to. It works in the background; tell her you're on "
        "it, and you'll hear back how it went. Never claim it's done before then."
    )


def queue(session_id: str, task: str) -> str:
    """Called from the character's tool call. Returns text for the model."""
    task = (task or "").strip()
    if not task:
        return "No task was given, so nothing was sent to her computer."
    if not worker_online():
        return ("Her computer is offline right now (it's switched off or the helper "
                "isn't running), so nothing was sent. Tell her.")
    with _lock:
        db = _db()
        pending = db.execute(
            "SELECT COUNT(*) FROM tasks WHERE status IN ('queued','running')"
        ).fetchone()[0]
        if pending >= settings.computer_max_pending:
            return ("Her computer is already busy with other tasks, so this wasn't "
                    "sent. Tell her to ask again in a few minutes.")
        cur = db.execute(
            "INSERT INTO tasks (session_id, task, status, created) VALUES (?,?,?,?)",
            (session_id, task[:4000], "queued", time.time()),
        )
        db.commit()
        task_id = cur.lastrowid
    logger.info("Computer task queued",
                extra={"task_id": task_id, "session_id": session_id, "chars": len(task)})
    ahead = f" There {'is' if pending == 1 else 'are'} {pending} ahead of it." if pending else ""
    return (f"Sent to her computer (task #{task_id}).{ahead} It's running in the "
            "background; you'll be told how it went in a few minutes.")


def _fail_stale(db: sqlite3.Connection) -> None:
    """A task the worker claimed but never answered (PC shut down mid-task)."""
    cutoff = time.time() - settings.computer_task_stale_after_s
    db.execute(
        "UPDATE tasks SET status='failed', finished=?, "
        "summary='The computer stopped responding before the task finished.' "
        "WHERE status='running' AND started < ?",
        (time.time(), cutoff),
    )


def claim_next() -> Optional[dict]:
    """Worker poll: mark it alive and hand over the oldest queued task."""
    global _worker_last_seen
    _worker_last_seen = time.time()
    with _lock:
        db = _db()
        _fail_stale(db)
        row = db.execute(
            "SELECT id, task FROM tasks WHERE status='queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            db.commit()
            return None
        db.execute("UPDATE tasks SET status='running', started=? WHERE id=?",
                   (time.time(), row["id"]))
        db.commit()
    logger.info("Computer task claimed", extra={"task_id": row["id"]})
    return {"id": row["id"], "task": row["task"]}


def save_result(task_id: int, ok: bool, summary: str,
                screenshot_b64: Optional[str]) -> bool:
    global _worker_last_seen
    _worker_last_seen = time.time()
    with _lock:
        db = _db()
        cur = db.execute(
            "UPDATE tasks SET status=?, summary=?, screenshot_b64=?, finished=? "
            "WHERE id=? AND status IN ('running','queued')",
            ("done" if ok else "failed", (summary or "")[:4000],
             screenshot_b64, time.time(), task_id),
        )
        db.commit()
    logger.info("Computer task finished", extra={"task_id": task_id, "ok": ok})
    return cur.rowcount == 1


def undelivered() -> list[dict]:
    with _lock:
        db = _db()
        # Here too, not only in claim_next: a PC that died mid-task may never
        # poll again, and she still has to hear that the task didn't finish.
        _fail_stale(db)
        db.commit()
        rows = db.execute(
            "SELECT id, session_id, task, status, summary, screenshot_b64 FROM tasks "
            "WHERE status IN ('done','failed') AND delivered IS NULL ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def ack(task_id: int) -> bool:
    with _lock:
        db = _db()
        cur = db.execute("UPDATE tasks SET delivered=? WHERE id=? AND delivered IS NULL",
                         (time.time(), task_id))
        db.commit()
    return cur.rowcount == 1
