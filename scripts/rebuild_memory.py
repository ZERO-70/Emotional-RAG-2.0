"""One-off memory rebuild for the Telegram characters (run on the server, from
the app directory, with the app's venv).

  python scripts/rebuild_memory.py backfill [session_id ...]
      Summarize every full run of past messages into episodes (same runs and
      prompt as the live app; existing episodes are skipped, so it can be
      re-run to fill gaps). SQLite only, safe while the app is running.

  python scripts/rebuild_memory.py rebuild [session_id ...]
      For each character: give it a fresh memory page if Notion no longer
      finds the old one (the old id is kept as old_page_id), rebuild the memory
      by folding its episodes into it oldest to newest plus its latest
      messages, then rebuild the shared pile and write a first inner life.
      Holds the app's compaction off for an hour while it runs.

  python scripts/rebuild_memory.py pile      start a fresh shared pile from the memories
  python scripts/rebuild_memory.py inner     rewrite every inner life now

Without session ids it does all characters in the Telegram roster.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings  # noqa: E402
from app.core.memory import MemoryManager  # noqa: E402
from app.services import inner_life, notion_state  # noqa: E402
from app.services.llm_provider import UnifiedLLMClient  # noqa: E402
from app.services.openrouter_client import OpenRouterClient  # noqa: E402
from app.services.rag_engine import RAGEngine  # noqa: E402

log = logging.getLogger("rebuild")

CONCURRENCY = 8
FOLD_CHARS = 40000  # episodes per memory fold, ~10k tokens


def _targets(args: list[str]) -> dict[str, str]:
    roster = inner_life._characters()
    if not args:
        return roster
    missing = [a for a in args if a not in roster]
    if missing:
        sys.exit(f"not in the roster: {missing}")
    return {a: roster[a] for a in args}


async def _name(mm: MemoryManager, chat_id: str, fallback: str) -> tuple[str, str]:
    persona = await mm.get_persona(chat_id)
    return notion_state.extract_character_name(persona, fallback), persona


async def backfill(mm: MemoryManager, llm, targets: dict[str, str]) -> None:
    size = settings.summarize_after_messages
    sem = asyncio.Semaphore(CONCURRENCY)
    totals = {"done": 0, "failed": 0}

    async def one(chat_id, rows, name):
        async with sem:
            ok = await mm.summarize_chunk(chat_id, rows, llm, name)
            totals["done" if ok else "failed"] += 1
            n = totals["done"] + totals["failed"]
            if n % 50 == 0:
                log.info("progress: %d done, %d failed", totals["done"], totals["failed"])

    jobs = []
    for chat_id, roster_name in targets.items():
        name, _ = await _name(mm, chat_id, roster_name)
        conn = await mm.get_db_connection(chat_id)
        async with conn.execute("SELECT end_msg_id FROM summaries WHERE end_msg_id IS NOT NULL") as c:
            have = {r[0] for r in await c.fetchall()}
        async with conn.execute("SELECT id, role, content, timestamp FROM messages ORDER BY id") as c:
            rows = await c.fetchall()
        chunks = [rows[i:i + size] for i in range(0, len(rows) - size + 1, size)]
        todo = [ch for ch in chunks if ch[-1]["id"] not in have]
        log.info("%s (%s): %d messages, %d runs, %d to summarize",
                 chat_id, name, len(rows), len(chunks), len(todo))
        jobs += [one(chat_id, ch, name) for ch in todo]
    await asyncio.gather(*jobs)
    log.info("backfill finished: %d written, %d failed", totals["done"], totals["failed"])


async def _readable(key: str) -> tuple[bool, str]:
    """(page still exists, its markdown)."""
    page_id = notion_state._get_entry(key).get("page_id")
    if not page_id:
        return False, ""
    try:
        return True, await notion_state._read_markdown(page_id)
    except RuntimeError as e:
        if "object_not_found" in str(e):
            return False, ""
        raise


def _retire(key: str) -> None:
    """Forget a page Notion can't find, so the next get_or_create makes a new one."""
    data = notion_state._load_map()
    entry = data.get(key, {})
    if entry.get("page_id"):
        entry["old_page_id"] = entry.pop("page_id")
        data[key] = entry
        notion_state._save_map(data)
        log.info("%s: old page not found, retired %s", key, entry["old_page_id"])


async def rebuild(mm: MemoryManager, llm, targets: dict[str, str]) -> None:
    settings.enable_inner_life = True  # this process only; the app keeps its own flag
    # Hold off the app's own compactions while pages are swapped and rewritten.
    for chat_id in targets:
        if notion_state._get_entry(chat_id):
            notion_state._update_entry(chat_id, last_compaction_ts=time.time() + 3600)

    docs: dict[str, tuple[str, str]] = {}
    for chat_id, roster_name in targets.items():
        name, persona = await _name(mm, chat_id, roster_name)
        exists, existing = await _readable(chat_id)
        if not exists:
            _retire(chat_id)
            existing = ""
        page_id = await notion_state.get_or_create_page_id(chat_id, name)
        if not page_id:
            log.error("%s: no memory page, skipping", chat_id)
            continue

        conn = await mm.get_db_connection(chat_id)
        async with conn.execute(
            "SELECT episode_date, summary_text FROM summaries "
            "WHERE end_msg_id IS NOT NULL ORDER BY end_msg_id"
        ) as c:
            episodes = [f"- {r[0]}: {r[1]}" for r in await c.fetchall()]
        batches, batch, size = [], [], 0
        for ep in episodes:
            if batch and size + len(ep) > FOLD_CHARS:
                batches.append(batch)
                batch, size = [], 0
            batch.append(ep)
            size += len(ep)
        if batch:
            batches.append(batch)

        doc = existing
        for i, b in enumerate(batches, 1):
            new = None
            for _ in range(2):
                new = await notion_state.compact_memory(
                    name, doc, "\n".join(b), llm,
                    label="EPISODES FROM YOUR HISTORY TOGETHER (summarised, oldest to newest)")
                if new:
                    break
            if new:
                doc = new
            else:
                log.warning("%s: fold %d/%d unusable twice, skipped", chat_id, i, len(batches))
        recent = await mm.get_recent_messages(chat_id, limit=settings.character_state_recent_msgs)
        convo = notion_state._conversation_text(recent)
        if convo:
            doc = await notion_state.compact_memory(name, doc, convo, llm) or doc
        if not doc.strip():
            log.error("%s: nothing to write", chat_id)
            continue

        try:
            await notion_state._write_markdown(page_id, doc)
        except RuntimeError as e:
            # A page in Notion's trash still reads fine but refuses writes.
            if "in the trash" not in str(e):
                raise
            _retire(chat_id)
            page_id = await notion_state.get_or_create_page_id(chat_id, name)
            await notion_state._write_markdown(page_id, doc)
        total = await mm.get_message_count(chat_id)
        notion_state._update_entry(chat_id, last_compaction_ts=time.time(),
                                   msgs_at_last_compaction=total)
        docs[chat_id] = (name, persona)
        log.info("%s: memory rebuilt from %d episodes in %d folds (%d chars)",
                 chat_id, len(episodes), len(batches), len(doc))

    await rebuild_pile(docs, llm)
    await rebuild_inner(mm, llm, docs)


async def rebuild_pile(docs: dict, llm, fresh: bool = False) -> None:
    """Fold each character's memory into the shared pile. fresh=True starts a
    new pile page (the old one is left in place in Notion, just forgotten)."""
    if not settings.enable_pile_memory:
        return
    exists, _ = await _readable(notion_state.PILE_KEY)
    if fresh or not exists:
        _retire(notion_state.PILE_KEY)
    for chat_id, (name, _) in docs.items():
        memory = await notion_state.read_state(chat_id, force_fresh=True) or ""
        await notion_state.update_pile(name, memory, llm)
    log.info("pile rebuilt from %d characters", len(docs))


async def rebuild_inner(mm: MemoryManager, llm, docs: dict) -> None:
    settings.enable_inner_life = True  # this process only; the app keeps its own flag
    for chat_id, (name, persona) in docs.items():
        key = inner_life.page_key(chat_id)
        exists, _ = await _readable(key)
        if not exists:
            _retire(key)
        ok = await inner_life.update(chat_id, name, persona, mm, llm, "daily",
                                     inner_life._characters().get(chat_id))
        log.info("%s: inner life %s", chat_id, "written" if ok else "FAILED")


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "openai", "app"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if len(sys.argv) < 2 or sys.argv[1] not in ("backfill", "rebuild", "pile", "inner"):
        sys.exit(__doc__)
    targets = _targets(sys.argv[2:])
    mm = MemoryManager(RAGEngine(), None, None, None)
    llm = UnifiedLLMClient(OpenRouterClient(), "openrouter")
    try:
        if sys.argv[1] == "backfill":
            await backfill(mm, llm, targets)
        elif sys.argv[1] == "rebuild":
            await rebuild(mm, llm, targets)
        else:
            docs = {}
            for chat_id, roster_name in targets.items():
                docs[chat_id] = await _name(mm, chat_id, roster_name)
            if sys.argv[1] == "pile":
                await rebuild_pile(docs, llm, fresh=True)
            else:
                await rebuild_inner(mm, llm, docs)
    finally:
        await mm.close_all()
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
