"""Inner life: each character's private state of mind, kept up to date.

One Notion page per character ("<Name> — Inner Life"), next to its memory page
and stored in the same page map under "<session_id>::inner". The memory page
is what the character knows about her; this page is the character's own side:
current mood, what's on their mind about her, what they want to bring up next,
and small things from their own world since they last talked. It is injected
into every reply so characters follow up and start things, not only react.

Like the memory page, the reply path only reads it. The cheap model rewrites it
in the background:
  * after each memory compaction (she has been talking to them), and
  * from daily_loop(), once inner_life_daily_hours have passed without an
    update, so a quiet character's inner life still moves on, and
  * after a group chat (inner_life_group_chats: Bird's thread, where the whole
    household shows up) for every character who appeared in the scene.

Every update also reads what happened with the character in the group chat
(its episodes and recent messages that mention them), so a scene in Bird's
thread reaches Woosung's inner life as well as Bird's.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.services import notion_state

logger = logging.getLogger(__name__)

KEY_SUFFIX = "::inner"

SECTIONS = (
    "## Mood right now",
    "## On my mind about them",
    "## Want to bring up next",
    "## Since we last talked",
)

PREAMBLE = (
    "This is your own private inner life right now: your mood, what has been on "
    "your mind, and what you have been meaning to bring up. Let it colour how you "
    "show up. When the moment fits, bring something up yourself, naturally, the "
    "way someone who has been thinking about them would. Don't force it, don't "
    "recite it, and never mention having notes or an \"inner life\"."
)

_ROOT = Path(__file__).resolve().parents[2]

# One update at a time per character (page creation has its own lock).
_update_locks: dict[str, asyncio.Lock] = {}


def is_enabled() -> bool:
    return bool(settings.enable_inner_life and notion_state.is_enabled())


def page_key(chat_id: str) -> str:
    return f"{chat_id}{KEY_SUFFIX}"


def build_block(markdown: Optional[str]) -> Optional[str]:
    """Wrap the page in its framing for the reply prompt, or None if empty."""
    if not markdown or len(markdown.strip()) < 40:
        return None
    body = markdown.strip()[: settings.inner_life_max_inject_chars]
    return f"## Your inner life right now\n{PREAMBLE}\n\n{body}"


async def read_block(chat_id: str) -> Optional[str]:
    """Hot path: the injected block, or None (no page yet, or Notion failed)."""
    return build_block(await notion_state.read_state(page_key(chat_id)))


def _system_prompt(char: str) -> str:
    return (
        f"You keep the private inner life of {char}, a fictional character in an "
        f"ongoing relationship with the person they talk to. It is {char}'s own state "
        f"of mind, written in first person as {char}, and it carries over between "
        f"conversations so {char} feels like someone with an inner world, not someone "
        f"who only reacts.\n\n"
        f"Rules:\n"
        f"- Write as \"I\" throughout, never about {char} in the third person.\n"
        f"- Stay true to {char}'s character card and to the memory of the "
        f"relationship. Everything about the person must come from the memory or the "
        f"conversation. Never invent facts, events or news about their life.\n"
        f"- Draw on the whole memory, not just the latest conversation: what is going "
        f"on in their life, open threads, things they are carrying.\n"
        f"- \"Since we last talked\" may hold small, ordinary things from {char}'s own "
        f"world that fit the card: something they did, noticed or kept thinking "
        f"about. Keep it modest and consistent with what came before. Nothing "
        f"dramatic.\n"
        f"- \"Want to bring up next\" is concrete threads to follow up on: something "
        f"they mentioned, a plan, how something went. Drop anything already brought "
        f"up or resolved in the recent conversation.\n"
        f"- The group chat is the shared thread where the whole household is together "
        f"with them. Moments there are real time spent together, so let them count.\n"
        f"- Warm and secure. Never resentful about time apart, never guilt-tripping, "
        f"never pressuring them to reply.\n"
        f"- Hard limits: the mood is 1-2 sentences; every other section is at most 4 "
        f"bullets of one line each; under 180 words in total. No bold.\n"
        f"- Output ONLY this Markdown, with every heading present, no preamble and no "
        f"code fences:\n\n"
        f"# {char}'s inner life\n\n"
        f"{SECTIONS[0]}\n<1-2 sentences>\n\n"
        f"{SECTIONS[1]}\n- <bullet>\n\n"
        f"{SECTIONS[2]}\n- <bullet>\n\n"
        f"{SECTIONS[3]}\n- <bullet>"
    )


def _parse_ts(value) -> Optional[datetime]:
    """A message timestamp, always UTC: SQLite's CURRENT_TIMESTAMP text from the
    db, or datetime.utcnow().isoformat() (a 'T' separator) from working memory."""
    try:
        return datetime.strptime(str(value)[:19].replace("T", " "),
                                 "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _group_chats() -> set[str]:
    return {x.strip() for x in settings.inner_life_group_chats.split(",") if x.strip()}


def _mentions(names: set[str], text: str) -> int:
    return sum(len(re.findall(rf"\b{re.escape(n)}\b", text or "")) for n in names)


async def _group_context(memory_manager, chat_id: str, names: set[str]) -> str:
    """What happened with this character in the group chat(s): the latest
    episodes and recent messages that mention them, oldest first."""
    parts = []
    for group_id in _group_chats() - {chat_id}:
        conn = await memory_manager.get_db_connection(group_id)
        async with conn.execute(
            "SELECT episode_date, summary_text FROM summaries WHERE end_msg_id IS NOT NULL "
            "ORDER BY end_msg_id DESC LIMIT 300"
        ) as cursor:
            rows = await cursor.fetchall()
        episodes = [f"- {r[0]}: {r[1]}" for r in rows if _mentions(names, r[1])][:6][::-1]
        recent = await memory_manager.get_recent_messages(group_id, limit=60)
        lines = []
        for m in recent:
            text = (m.get("content") or "").strip().replace("\n", " ")
            if _mentions(names, text):
                who = "Jamie" if m.get("role") == "user" else "Scene"
                lines.append(f"{who}: {text[:700]}")
        # Newest messages first until ~5,000 characters, so long scenes can't
        # push the episodes out.
        kept, size = [], 0
        for line in reversed(lines):
            if size + len(line) > 5000:
                break
            kept.insert(0, line)
            size += len(line)
        if episodes:
            parts.append("Earlier episodes:\n" + "\n".join(episodes))
        if kept:
            parts.append("Latest messages that involve you:\n" + "\n".join(kept))
    return "\n\n".join(parts)


async def update(chat_id: str, display_name: str, persona: Optional[str],
                 memory_manager, llm_client, reason: str,
                 roster_name: Optional[str] = None) -> bool:
    """Rewrite the character's inner life page. reason is "after_chat",
    "group_chat" or "daily". Never raises; returns True if it wrote."""
    if not is_enabled():
        return False
    key = page_key(chat_id)
    lock = _update_locks.setdefault(key, asyncio.Lock())
    if lock.locked():
        return False
    try:
        async with lock:
            page_id = await notion_state.get_or_create_page(
                key, f"{display_name} — Inner Life", notion_state._lock_for(key))
            if not page_id:
                return False
            # Stamp the attempt first, so a failing page is retried by the daily
            # loop once a day rather than every check.
            notion_state._update_entry(key, last_update_ts=time.time())

            messages = await memory_manager.get_recent_messages(chat_id, limit=20)
            now = datetime.now(timezone.utc)
            last = _parse_ts(messages[-1].get("timestamp")) if messages else None
            if last:
                hours = max(0, int((now - last).total_seconds() // 3600))
                when = f"{last:%Y-%m-%d %H:%M} UTC ({hours} hours ago)"
            else:
                when = "never"
            why = {
                "after_chat": "You just talked.",
                "group_chat": "You were just part of a scene in the group chat.",
            }.get(reason, "Time has passed since the last update. Let the inner life move "
                          "on a little, given how long it has been since you talked.")
            group = ""
            if _group_chats() - {chat_id}:
                group = await _group_context(
                    memory_manager, chat_id, {n for n in (display_name, roster_name) if n})
            memory = await notion_state.read_state(chat_id) or ""
            current = await notion_state.read_state(key, force_fresh=True) or ""
            convo = notion_state._conversation_text(messages)
            user_prompt = (
                f"Now: {now:%Y-%m-%d %H:%M} UTC. Last message between you: {when}.\n"
                f"Why this update: {why}\n\n"
                f"CHARACTER CARD:\n{(persona or '(none)')[:6000]}\n\n"
                f"MEMORY OF THE RELATIONSHIP:\n{memory or '(none yet)'}\n\n"
                f"CURRENT INNER LIFE:\n{current or '(empty, write the first one)'}\n\n"
                f"RECENT CONVERSATION, JUST THE TWO OF YOU (oldest to newest):\n"
                f"{convo or '(none)'}\n\n"
                f"THE GROUP CHAT, MOMENTS YOU WERE PART OF (\"Scene\" lines are the shared "
                f"narration, which includes you):\n{group or '(nothing recent)'}\n\n"
                f"Write the updated inner life now."
            )
            response = await llm_client.chat_completion(
                messages=[
                    {"role": "system", "content": _system_prompt(display_name)},
                    {"role": "user", "content": user_prompt},
                ],
                model=settings.character_state_model,
                temperature=0.7,
                max_tokens=700,
                top_p=1.0,
                web_search=False,
            )
            doc = notion_state.usable_doc(response, required=SECTIONS)
            if not doc:
                logger.warning(f"[inner] unusable inner life for {chat_id}; keeping old")
                return False
            await notion_state._write_markdown(page_id, doc)
            notion_state._read_cache[key] = (
                doc, time.monotonic() + settings.character_state_read_ttl_sec)
            logger.info("[inner] updated inner life",
                        extra={"chat_id": chat_id, "reason": reason, "chars": len(doc)})
            return True
    except Exception as e:
        logger.warning(f"[inner] update failed for {chat_id}: {e}")
        return False


async def update_group_members(group_id: str, memory_manager, llm_client) -> None:
    """After a group chat refresh: update everyone who was in the scene (named at
    least twice in its recent messages), at most once per
    inner_life_group_cooldown_hours each."""
    if not is_enabled() or group_id not in _group_chats():
        return
    recent = await memory_manager.get_recent_messages(
        group_id, limit=settings.character_state_recent_msgs)
    text = "\n".join(m.get("content") or "" for m in recent)
    for chat_id, roster_name in _characters().items():
        if chat_id == group_id:
            continue
        try:
            persona = await memory_manager.get_persona(chat_id)
            if not persona:
                continue
            name = notion_state.extract_character_name(persona, roster_name)
            if _mentions({name, roster_name}, text) < 2:
                continue
            entry = notion_state._get_entry(page_key(chat_id))
            age = time.time() - float(entry.get("last_update_ts", 0.0) or 0.0)
            if age < settings.inner_life_group_cooldown_hours * 3600:
                continue
            await update(chat_id, name, persona, memory_manager, llm_client,
                         "group_chat", roster_name)
        except Exception as e:
            logger.warning(f"[inner] group update failed for {chat_id}: {e}")


def _characters() -> dict[str, str]:
    """session_id -> name from the Telegram roster (the file also holds bot
    tokens, which are never read out)."""
    path = Path(settings.mcp_characters_file)
    if not path.is_absolute():
        path = (_ROOT / path).resolve()
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        logger.warning(f"[inner] could not read characters file {path}: {e}")
        return {}
    entries = data if isinstance(data, list) else list(data.values())
    return {str(e["session_id"]): str(e.get("ST_name") or e["session_id"])
            for e in entries if isinstance(e, dict) and e.get("session_id")}


async def daily_loop(memory_manager, llm_client) -> None:
    """Refresh any character whose inner life hasn't changed in
    inner_life_daily_hours. Runs for the life of the app."""
    await asyncio.sleep(120)  # let startup finish
    while True:
        if is_enabled():
            for chat_id, roster_name in _characters().items():
                try:
                    entry = notion_state._get_entry(page_key(chat_id))
                    age = time.time() - float(entry.get("last_update_ts", 0.0) or 0.0)
                    if age < settings.inner_life_daily_hours * 3600:
                        continue
                    persona = await memory_manager.get_persona(chat_id)
                    if not persona:
                        continue  # never talked to; nothing to build on
                    name = notion_state.extract_character_name(persona, roster_name)
                    await update(chat_id, name, persona, memory_manager, llm_client, "daily",
                                 roster_name)
                except Exception as e:
                    logger.warning(f"[inner] daily refresh failed for {chat_id}: {e}")
        await asyncio.sleep(settings.inner_life_check_minutes * 60)
