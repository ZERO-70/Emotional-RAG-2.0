"""Per-character relational-state memory, persisted in Notion.

Each character keeps ONE Notion page — a living "relationship memory" — shared
across all of its chats. It is keyed by the session_id that SillyTavern sends as
`request.user` (e.g. bird9922), which is identical across every topic/DM for that
character, so continuity carries across chats for free.

Design goals (see also chat.py integration):
  * The Opus reply path never writes to Notion. Writes are 100% backend-driven.
  * Reads are injected into context but OFFSET against RAG, so total prompt
    tokens stay flat — the memory displaces fuzzy retrieval rather than adding to
    it (the memory is a better continuity signal anyway).
  * The "intelligence" (a curated memory doc) is produced by a CHEAP model in a
    background task, never on the Opus hot path.

Notion I/O uses the same local MCP client as the agentic tools (notion_mcp).
Verified call shapes:
  - create: API-post-page {parent:{data_source_id}, properties:{Name:{title:[...]}}}  -> JSON with "id"
  - write : API-update-page-markdown {page_id, type:"replace_content", replace_content:{new_str}}
  - read  : API-retrieve-page-markdown {page_id} -> JSON with "markdown"
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.services import notion_mcp

logger = logging.getLogger(__name__)

# session_id -> {page_id, title, created_ts, last_compaction_ts, msgs_at_last_compaction}
_MAP_FILE = Path(__file__).resolve().parents[2] / "data" / "character_state_pages.json"

# Per-character locks serialise page creation and compaction (single backend
# process => this fully prevents double-writes to the same page).
_locks: dict[str, asyncio.Lock] = {}
# In-process read cache: chat_id -> (markdown, expiry_monotonic). Avoids a Notion
# round-trip on every turn when chatting rapidly.
_read_cache: dict[str, tuple[str, float]] = {}

# Shared "pile" memory: one page all characters read + contribute to. Stored in
# the same map under this reserved key; a single lock serialises writes to it.
PILE_KEY = "__pile__"
_pile_lock = asyncio.Lock()


# --------------------------------------------------------------------------- #
# Prompts — deliberately crafted; these are the heart of the feature.
# --------------------------------------------------------------------------- #

# Prepended to the memory doc when it is injected into the character's context.
# It must make the model USE the memory as lived continuity without ever
# breaking character or announcing that a "memory file" exists.
INJECTION_PREAMBLE = (
    "The following is your own living memory of the person you are talking to — "
    "what you already know and remember about them and your history together, "
    "carried over from every past conversation, including ones in other chats. "
    "Treat all of it as things you genuinely remember and know to be true. Let it "
    "shape how you speak to them and keep continuity naturally: pick up where you "
    "left off, remember what matters to them, and stay emotionally consistent. "
    "Never quote it, list it back, read it aloud, or refer to having \"notes\", a "
    "\"memory\", \"files\", or a \"summary\" — simply be someone who remembers."
)


# Every compaction must return all of these, in order. A reply missing one was
# cut off or drifted from the format, and is thrown away (see _usable_doc).
MEMORY_SECTIONS = (
    "## Who we are to each other",
    "## What I know about them",
    "## Where things stand right now",
    "## To remember / follow up on",
    "## Recent moments",
)


def _compaction_system_prompt(char: str, user_ref: str) -> str:
    return (
        f"You maintain the private, persistent memory that the fictional character "
        f"{char} carries about {user_ref} — the person they talk to. This memory is "
        f"how {char} stays continuous across separate conversations: when {char} "
        f"opens a new chat, this is what they already remember.\n\n"
        f"You are given the CURRENT MEMORY (may be empty the first time) and the "
        f"LATEST CONVERSATION. Produce the UPDATED MEMORY.\n\n"
        f"Rules:\n"
        f"- Merge, do not replace. Keep everything in the current memory that still "
        f"holds true; update what has changed; fold in what is new. Never drop a "
        f"durable fact just because it was not mentioned again.\n"
        f"- Record ONLY what the person explicitly said or what is already in the "
        f"current memory. Never invent or infer. Do NOT add real-world facts, "
        f"company or brand names, job titles, places, dates, or biography the "
        f"person did not state — even if the character's name or a word like "
        f"\"bakery\" resembles a real business. If they said \"a bakery downtown\", "
        f"record exactly that; never expand it into a specific named company. When "
        f"unsure, leave it out.\n"
        f"- Never confuse the character with the person: {char}'s own traits, job, "
        f"or backstory are NOT facts about {user_ref}.\n"
        f"- Write it as {char}'s own inner memory — warm, specific, and human, in "
        f"third person. It is a relationship memory, not a transcript or a list of "
        f"topics discussed.\n"
        f"- If the conversation makes the person's real name clear, use it instead "
        f"of \"{user_ref}\" throughout.\n"
        f"- Prioritise, in order: who they are to each other and the current tone; "
        f"concrete durable facts about them; the emotional throughline and anything "
        f"unresolved; promises or threads to follow up on; a short list of the most "
        f"meaningful recent moments.\n"
        f"- Hard size limits (the memory is cut off past "
        f"{settings.character_state_max_inject_chars - 200:,} characters, so "
        f"anything over the limits is lost): \"Who we are to each other\" is at "
        f"most 3 sentences, rewritten fresh each time, never appended to; every "
        f"other section is bullets of one line each, at most 12 bullets for what "
        f"you know about them, 6 for where things stand, 6 to follow up on, and 6 "
        f"recent moments (newest first). When a section is full, merge or drop the "
        f"least important bullet. No bold or other "
        f"emphasis.\n"
        f"- Output ONLY the updated memory as Markdown in EXACTLY this structure, "
        f"with every heading present, no preamble, no commentary, and no code "
        f"fences:\n\n"
        f"# {char}'s memory of {user_ref}\n\n"
        f"{MEMORY_SECTIONS[0]}\n"
        f"<at most 3 sentences on the relationship and its current tone>\n\n"
        f"{MEMORY_SECTIONS[1]}\n"
        f"- <durable facts, preferences, life details>\n\n"
        f"{MEMORY_SECTIONS[2]}\n"
        f"- <current mood between us, anything ongoing or unresolved>\n\n"
        f"{MEMORY_SECTIONS[3]}\n"
        f"- <promises, open threads, things to bring up next time>\n\n"
        f"{MEMORY_SECTIONS[4]}\n"
        f"- <the most meaningful recent moments, newest first>"
    )


def _compaction_user_prompt(existing: str, conversation: str,
                            label: str = "LATEST CONVERSATION (oldest to newest)") -> str:
    existing_block = existing.strip() if existing and existing.strip() else "(empty — this is the first time)"
    return (
        f"CURRENT MEMORY:\n{existing_block}\n\n"
        f"{label}:\n{conversation}\n\n"
        f"Produce the updated memory now."
    )


# Prepended to the SHARED pile memory when injected into any character's context.
PILE_INJECTION_PREAMBLE = (
    "The following is shared memory across everyone you are connected to — the group "
    "and their life with the person you talk to — including things that happened in "
    "conversations you were not part of. Treat it as things you are aware of and would "
    "naturally know, so continuity holds across everyone. Never quote it, list it back, "
    "or mention \"shared notes\" or a \"file\" — just be someone who is in the loop."
)


def _pile_system_prompt(char: str, user_ref: str) -> str:
    return (
        f"You maintain the SHARED memory of a group (\"the pile\") — the characters "
        f"connected to {user_ref} and their shared life together. You are given the "
        f"CURRENT SHARED MEMORY and {char}'s LATEST CONVERSATION. Fold in only the "
        f"developments the WHOLE group should know.\n\n"
        f"Rules:\n"
        f"- Include only group-relevant things: {user_ref}'s life updates, shared events "
        f"and plans, group dynamics, things characters would tell each other. LEAVE OUT "
        f"private one-on-one moments that only concern {char}. Never include "
        f"romantic, sexual or physically intimate details, mental-health crises or "
        f"suicidal feelings, medical details (diagnoses, labs, medication), or money "
        f"troubles: {user_ref} shared those with one character, and they stay with "
        f"that character. If the current shared memory already holds something that "
        f"breaks these rules, remove it.\n"
        f"- Merge, do not replace. Keep what still holds; update what changed; add what's "
        f"new. Record ONLY what the conversation or current memory supports — never invent.\n"
        f"- Third person, warm and concrete, one line per bullet. Keep the whole document "
        f"under {settings.pile_max_inject_chars - 200:,} characters (anything longer is cut "
        f"off); trim the oldest/least important shared events so it stays tight.\n"
        f"- If nothing group-relevant is new and nothing in it breaks these rules, "
        f"return the current shared memory UNCHANGED.\n"
        f"- Output ONLY the shared memory as Markdown in EXACTLY this structure, no preamble "
        f"or code fences:\n\n"
        f"# The Pile — shared memory\n\n"
        f"## Who's in the pile\n"
        f"- <the characters and who they are to {user_ref}>\n\n"
        f"## What's going on with {user_ref}\n"
        f"- <current life updates everyone should know>\n\n"
        f"## Shared events & plans\n"
        f"- <things happening across the group, plans, ongoing threads>\n\n"
        f"## Group dynamics\n"
        f"- <how things stand between everyone right now>"
    )


def _pile_user_prompt(existing: str, char: str, conversation: str) -> str:
    existing_block = existing.strip() if existing and existing.strip() else "(empty — start it)"
    return (
        f"CURRENT SHARED MEMORY:\n{existing_block}\n\n"
        f"{char}'S LATEST CONVERSATION (oldest to newest):\n{conversation}\n\n"
        f"Produce the updated shared memory now."
    )


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def is_enabled() -> bool:
    return bool(settings.enable_character_state)


def _parent_id() -> str:
    return settings.character_state_parent_id or settings.notion_default_parent_id or ""


def _lock_for(chat_id: str) -> asyncio.Lock:
    lock = _locks.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        _locks[chat_id] = lock
    return lock


def _extract_text(result: dict) -> str:
    parts = []
    for block in (result or {}).get("content", []) or []:
        if isinstance(block, dict):
            parts.append(block.get("text", "") if block.get("type") == "text" else json.dumps(block))
    return "\n".join(p for p in parts if p)


async def _call(name: str, arguments: dict) -> dict:
    """Run one Notion MCP tool and return the parsed JSON payload it produced
    (Notion tools return their response object as JSON text).

    A Notion API error (404 unshared page, 400 bad body) comes back as a normal
    tool result whose JSON is {"object": "error", ...}, not as isError. It is
    raised here: before, a 404 page read as an empty memory and every write to
    it was logged as a success."""
    res = await notion_mcp._rpc("tools/call", {"name": name, "arguments": arguments})
    if res.get("isError"):
        raise RuntimeError(f"{name} error: {_extract_text(res)[:200]}")
    text = _extract_text(res)
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"_raw": text}
    if isinstance(obj, dict) and obj.get("object") == "error":
        raise RuntimeError(
            f"{name} Notion {obj.get('status')} {obj.get('code')}: {str(obj.get('message'))[:160]}")
    return obj


def extract_character_name(persona: Optional[str], fallback: str) -> str:
    """Best-effort character display name from the card. SillyTavern's main
    prompt opens most cards with "Write Fen's next reply in a fictional chat";
    the rest say "You are Jay."."""
    if persona:
        for pattern in (r"\bWrite ([A-Z][\w'’.\- ]{0,40}?)'s next reply\b",
                        r"\bYou are\s+([A-Z][\w'’.\- ]{0,40}?)[.,\n]"):
            m = re.search(pattern, persona)
            if m and m.group(1).strip():
                return m.group(1).strip()[:60]
    return fallback


# --------------------------------------------------------------------------- #
# Mapping persistence (sync read-modify-write = atomic w.r.t. the event loop)
# --------------------------------------------------------------------------- #

def _load_map() -> dict:
    try:
        with open(_MAP_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save_map(data: dict) -> None:
    try:
        _MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{_MAP_FILE}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        import os
        os.replace(tmp, _MAP_FILE)
    except OSError as e:
        logger.warning(f"[state] failed to save page map: {e}")


def _get_entry(chat_id: str) -> dict:
    return _load_map().get(chat_id, {})


def _update_entry(chat_id: str, **fields) -> None:
    data = _load_map()
    entry = data.setdefault(chat_id, {})
    entry.update(fields)
    _save_map(data)


# --------------------------------------------------------------------------- #
# Page lifecycle
# --------------------------------------------------------------------------- #

async def get_or_create_page(key: str, title: str, lock: asyncio.Lock) -> Optional[str]:
    """Return the page id stored under `key` in the page map, creating the page
    (with this title, under the state parent) on first use. Shared by a
    character's memory page, the pile, and each character's inner life page.
    Non-fatal: returns None on any failure so callers can proceed without it."""
    entry = _get_entry(key)
    if entry.get("page_id"):
        return entry["page_id"]

    parent = _parent_id()
    if not parent:
        logger.warning("[state] no parent id configured (character_state_parent_id / notion_default_parent_id)")
        return None

    async with lock:
        # Double-check after acquiring the lock.
        entry = _get_entry(key)
        if entry.get("page_id"):
            return entry["page_id"]
        try:
            obj = await _call("API-post-page", {
                "parent": {"data_source_id": parent},
                "properties": {"Name": {"title": [{"text": {"content": title}}]}},
            })
            page_id = obj.get("id")
            if not page_id:
                logger.warning(f"[state] create returned no id for {key}: {str(obj)[:200]}")
                return None
            _update_entry(
                key,
                page_id=page_id,
                title=title,
                created_ts=time.time(),
                last_compaction_ts=0.0,
                msgs_at_last_compaction=0,
            )
            logger.info(f"[state] created page for {key} ({title}) -> {page_id}")
            return page_id
        except Exception as e:
            logger.warning(f"[state] create page failed for {key}: {e}")
            return None


async def get_or_create_page_id(chat_id: str, display_name: str) -> Optional[str]:
    """The character's memory page id, creating the page on first use."""
    return await get_or_create_page(
        chat_id, f"{display_name} — Relational Memory", _lock_for(chat_id))


async def _read_markdown(page_id: str) -> str:
    obj = await _call("API-retrieve-page-markdown", {"page_id": page_id})
    return (obj.get("markdown") or "").strip()


async def _write_markdown(page_id: str, markdown: str) -> None:
    await _call("API-update-page-markdown", {
        "page_id": page_id,
        "type": "replace_content",
        "replace_content": {"new_str": markdown},
    })


async def read_state(chat_id: str, force_fresh: bool = False) -> Optional[str]:
    """Return the character's memory markdown (cached with a short TTL). None on
    failure/timeout so the caller proceeds without it."""
    now = time.monotonic()
    if not force_fresh:
        cached = _read_cache.get(chat_id)
        if cached and cached[1] > now:
            return cached[0]

    page_id = _get_entry(chat_id).get("page_id")
    if not page_id:
        return None
    try:
        md = await asyncio.wait_for(
            _read_markdown(page_id),
            timeout=settings.character_state_read_timeout_sec,
        )
        _read_cache[chat_id] = (md, now + settings.character_state_read_ttl_sec)
        return md
    except asyncio.TimeoutError:
        logger.warning(f"[state] read timed out for {chat_id}")
    except Exception as e:
        logger.warning(f"[state] read failed for {chat_id}: {e}")
    cached = _read_cache.get(chat_id)
    return cached[0] if cached else None


def build_injection_block(markdown: Optional[str]) -> Optional[str]:
    """Wrap a memory doc in the in-character framing preamble, or None if the doc
    is empty/too thin to be worth the tokens."""
    if not markdown:
        return None
    body = markdown.strip()
    # Skip a doc that has structure but no real content yet.
    if len(body) < 40:
        return None
    body = body[: settings.character_state_max_inject_chars]
    return f"## Persistent memory (yours to keep)\n{INJECTION_PREAMBLE}\n\n{body}"


# --- Shared pile page -------------------------------------------------------

async def get_or_create_pile_page() -> Optional[str]:
    """Return the shared pile page id, creating it once. Non-fatal (None on fail)."""
    return await get_or_create_page(PILE_KEY, settings.pile_page_title, _pile_lock)


def build_pile_block(markdown: Optional[str]) -> Optional[str]:
    """Wrap the shared pile memory in its framing preamble, or None if too thin."""
    if not markdown:
        return None
    body = markdown.strip()
    if len(body) < 40:
        return None
    body = body[: settings.pile_max_inject_chars]
    return f"## Shared memory (the pile)\n{PILE_INJECTION_PREAMBLE}\n\n{body}"


# --------------------------------------------------------------------------- #
# Compaction (background, cheap model)
# --------------------------------------------------------------------------- #

def _conversation_text(messages: list[dict], per_msg_cap: int = 600) -> str:
    lines = []
    for m in messages:
        role = (m.get("role") or "").upper()
        content = (m.get("content") or "").strip().replace("\n", " ")
        if not content:
            continue
        if len(content) > per_msg_cap:
            content = content[:per_msg_cap] + "…"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def usable_doc(response, required: tuple = (), min_sections: int = 0) -> Optional[str]:
    """The cheap model's Markdown, or None when it must not overwrite a page.

    A reply that hit max_tokens is cut off mid-document. Saving it used to wipe
    the sections after the cut, and the next compaction then merged into the
    damaged copy, so the loss compounded."""
    choice = response.choices[0]
    if choice.finish_reason == "length":
        return None
    doc = (choice.message.content or "").strip()
    # Strip accidental code fences.
    if doc.startswith("```"):
        doc = doc.strip("`")
        doc = doc.split("\n", 1)[-1] if "\n" in doc else doc
        doc = doc.strip()
    if len(doc) < 40 or "# " not in doc:
        return None
    if any(h not in doc for h in required):
        return None
    if doc.count("\n## ") < min_sections:
        return None
    return doc


def _user_ref(user_ref: Optional[str]) -> str:
    return user_ref or settings.memory_user_name or "the user"


async def compact_memory(display_name: str, existing: str, conversation: str, llm_client,
                         user_ref: Optional[str] = None,
                         label: str = "LATEST CONVERSATION (oldest to newest)") -> Optional[str]:
    """One cheap-model merge of `conversation` into the memory doc `existing`.
    Returns the new doc, or None if the reply can't be trusted."""
    user_ref = _user_ref(user_ref)
    messages = [
        {"role": "system", "content": _compaction_system_prompt(display_name, user_ref)},
        {"role": "user", "content": _compaction_user_prompt(existing, conversation, label)},
    ]
    params = dict(model=settings.character_state_model, temperature=0.2, max_tokens=1500,
                  top_p=1.0, web_search=False)  # a memory must never absorb live web facts
    doc = usable_doc(await llm_client.chat_completion(messages=messages, **params),
                     required=MEMORY_SECTIONS)
    return await _tighten(doc, settings.character_state_max_inject_chars, messages, params,
                          llm_client, required=MEMORY_SECTIONS)


async def _tighten(doc: Optional[str], limit: int, messages: list, params: dict, llm_client,
                   required: tuple = (), min_sections: int = 0) -> Optional[str]:
    """Haiku tends to overrun the size limits in the prompt, and everything past
    the injection cap never reaches the character, so an oversized doc gets one
    rewrite asking for it to be tightened. The shorter usable one wins."""
    if not doc or len(doc) <= limit:
        return doc
    tighter = usable_doc(await llm_client.chat_completion(messages=messages + [
        {"role": "assistant", "content": doc},
        {"role": "user", "content": (
            f"That is {len(doc)} characters; anything past {limit} is lost. Rewrite it "
            f"under {limit - 300} characters with the same headings: shorten bullets, "
            f"merge overlapping ones, drop the least important, and don't repeat the "
            f"same thing in two sections.")},
    ], **params), required=required, min_sections=min_sections)
    return tighter if tighter and len(tighter) < len(doc) else doc


async def maybe_compact(chat_id: str, display_name: str, memory_manager, llm_client,
                        user_ref: Optional[str] = None) -> bool:
    """Background: refresh the character's memory page with a cheap model if
    enough new conversation has accrued. Never raises. Returns True if it wrote."""
    if not is_enabled():
        return False
    try:
        page_id = await get_or_create_page_id(chat_id, display_name)
        if not page_id:
            return False

        cooldown = settings.character_state_compact_cooldown_min * 60
        min_new = settings.character_state_compact_min_new_msgs
        entry = _get_entry(chat_id)
        now = time.time()
        if now - float(entry.get("last_compaction_ts", 0.0) or 0.0) < cooldown:
            return False
        total = await memory_manager.get_message_count(chat_id)
        if total - int(entry.get("msgs_at_last_compaction", 0) or 0) < min_new:
            return False

        async with _lock_for(chat_id):
            # Re-check gates inside the lock (another turn may have compacted).
            entry = _get_entry(chat_id)
            now = time.time()
            if now - float(entry.get("last_compaction_ts", 0.0) or 0.0) < cooldown:
                return False
            total = await memory_manager.get_message_count(chat_id)
            if total - int(entry.get("msgs_at_last_compaction", 0) or 0) < min_new:
                return False
            # Stamp the attempt, not just a success: a page Notion refuses (or a
            # model that keeps overrunning) is then retried once per cooldown
            # instead of costing a cheap-model call on every turn.
            _update_entry(chat_id, last_compaction_ts=now)

            messages = await memory_manager.get_recent_messages(
                chat_id, limit=settings.character_state_recent_msgs)
            convo = _conversation_text(messages)
            if not convo.strip():
                return False
            existing = await read_state(chat_id, force_fresh=True) or ""

            new_doc = await compact_memory(display_name, existing, convo, llm_client, user_ref)
            if not new_doc:
                logger.warning(f"[state] compaction produced unusable doc for {chat_id}; keeping old")
                return False

            await _write_markdown(page_id, new_doc)
            _read_cache[chat_id] = (new_doc, time.monotonic() + settings.character_state_read_ttl_sec)
            _update_entry(chat_id, msgs_at_last_compaction=total)
            logger.info(
                "[state] compacted memory",
                extra={"chat_id": chat_id, "chars": len(new_doc), "messages_seen": len(messages)},
            )
            # Also fold group-relevant developments into the shared pile memory.
            if settings.enable_pile_memory:
                await update_pile(display_name, convo, llm_client, user_ref)
            return True
    except Exception as e:
        logger.warning(f"[state] compaction failed for {chat_id}: {e}")
        return False


async def update_pile(display_name: str, convo: str, llm_client, user_ref: Optional[str] = None) -> None:
    """Merge group-relevant developments from a character's recent conversation into
    the shared pile page. Cheap model, serialised by _pile_lock. Never raises."""
    user_ref = _user_ref(user_ref)
    try:
        page_id = await get_or_create_pile_page()
        if not page_id:
            return
        async with _pile_lock:
            existing = await read_state(PILE_KEY, force_fresh=True) or ""
            messages = [
                {"role": "system", "content": _pile_system_prompt(display_name, user_ref)},
                {"role": "user", "content": _pile_user_prompt(existing, display_name, convo)},
            ]
            params = dict(model=settings.character_state_model, temperature=0.2,
                          max_tokens=1200, top_p=1.0, web_search=False)
            new_doc = usable_doc(await llm_client.chat_completion(messages=messages, **params),
                                 min_sections=4)
            new_doc = await _tighten(new_doc, settings.pile_max_inject_chars, messages, params,
                                     llm_client, min_sections=4)
            if not new_doc:
                logger.warning(f"[state] pile update produced unusable doc ({display_name}); keeping old")
                return
            if new_doc.strip() == existing.strip():
                return  # nothing group-relevant changed
            await _write_markdown(page_id, new_doc)
            _read_cache[PILE_KEY] = (new_doc, time.monotonic() + settings.character_state_read_ttl_sec)
            logger.info("[state] updated pile memory", extra={"by": display_name, "chars": len(new_doc)})
    except Exception as e:
        logger.warning(f"[state] pile update failed ({display_name}): {e}")
