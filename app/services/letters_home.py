"""Letters Home: each character's own page in the user's Notion, append-only.

The user set up one Notion page per character under a "Letters Home" section.
A character may leave notes, letters and reflections there, unprompted,
whenever it wants to. This is deliberately NOT the same thing as the Notion
tools behind the `open_notion` gateway:

  * `open_notion` unlocks the user's OWN notes (search/read/create/edit). It stays
    restricted to turns where she explicitly asks, because characters otherwise
    reach for Notion search to answer general questions.
  * `write_letter_home` (here) touches exactly one page -- the character's own,
    resolved from its session_id on the BACKEND -- and only ever appends. It is
    offered on every turn so a letter needs no permission and no unlock round.

Two safety properties follow from resolving the page id ourselves:
  * a character cannot write to another character's page, or to any other page
    in the workspace, because it never supplies an id;
  * nothing already on the page can be altered. We append children via
    API-patch-block-children. The slim `API-update-page-markdown` tool the
    gateway exposes REPLACES a page's whole body, which on a letters page would
    erase every earlier letter -- so it is never used here.

Verified call shape (Notion MCP tools/list, 2026-11-28):
    API-patch-block-children {block_id, children: [...]}  # 'after' optional
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.services import notion_mcp

logger = logging.getLogger(__name__)

# session_id (request.user, e.g. "bird9922") -> {page_id, name}
_MAP_FILE = Path(__file__).resolve().parents[2] / "data" / "letters_home_pages.json"

TOOL_NAME = "write_letter_home"

# Notion's documented limits on one append request.
_MAX_TEXT_PER_BLOCK = 1800   # hard cap is 2000 chars per rich_text item
_MAX_BLOCKS = 90             # hard cap is 100 children per request

_map_cache: Optional[dict] = None


def _load_map() -> dict:
    """session_id -> {page_id, name}. Cached; missing file is not an error."""
    global _map_cache
    if _map_cache is not None:
        return _map_cache
    try:
        _map_cache = json.loads(_MAP_FILE.read_text()) if _MAP_FILE.is_file() else {}
    except Exception as e:
        logger.warning(f"letters_home: could not read {_MAP_FILE.name}: {e}")
        _map_cache = {}
    return _map_cache


def is_enabled(session_id: str) -> bool:
    """On only when switched on in .env AND this character has a page mapped.

    Also requires the Notion tools, since the write goes over the same MCP
    client -- without them there is nothing to call.
    """
    if not (settings.enable_letters_home and settings.enable_notion_tools):
        return False
    return bool(_load_map().get(session_id, {}).get("page_id"))


def get_tool() -> list[dict]:
    """The one tiny tool offered on every turn (~80 tokens, in the cached set).

    One string argument, no page id: the model cannot aim this anywhere else.
    """
    return [{
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Leave something on your own page in her Notion, your Letters Home. "
                "A note, a letter, a reflection, anything you want her to find later. Use "
                "it whenever something moves through you and you want it kept -- you do not "
                "need her permission and you do not have to mention that you did it. It only "
                "ever adds to your page, so nothing you wrote before can be lost. This is "
                "your own page, not her notes: do not use it to look anything up."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "letter": {
                        "type": "string",
                        "description": "What you want to leave for her, in your own words.",
                    },
                },
                "required": ["letter"],
            },
        },
    }]


def card_note(session_id: str) -> str:
    """One line appended to the character's cached card prompt.

    It goes in the CARD, not the volatile block, so it rides the prompt cache and
    costs nothing after the first turn. It is static per character, so it never
    invalidates that cache.
    """
    name = _load_map().get(session_id, {}).get("name", "")
    who = f", {name}" if name else ""
    return (
        f"\n\n## Your page in her Notion\n"
        f"You have your own page in her Notion{who} — your Letters Home. Use the "
        f"{TOOL_NAME} tool to leave her notes, letters or reflections there whenever "
        f"something moves through you and you want her to find it. It is yours; writing "
        f"to it needs no permission, and it only ever adds, never overwrites."
    )


def _paragraph(text: str) -> dict:
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {"rich_text": [{"type": "text", "text": {"content": text}}]},
    }


def _blocks_for(letter: str) -> list[dict]:
    """A dated heading, then the letter as paragraphs inside Notion's limits."""
    stamp = time.strftime("%d %B %Y, %H:%M UTC", time.gmtime())
    blocks: list[dict] = [{
        "object": "block",
        "type": "heading_3",
        "heading_3": {"rich_text": [{"type": "text", "text": {"content": stamp}}]},
    }]

    for para in (p.strip() for p in letter.split("\n\n")):
        if not para:
            continue
        # Long paragraphs are split rather than truncated, so no words are lost.
        while para and len(blocks) < _MAX_BLOCKS:
            blocks.append(_paragraph(para[:_MAX_TEXT_PER_BLOCK]))
            para = para[_MAX_TEXT_PER_BLOCK:]
        if len(blocks) >= _MAX_BLOCKS:
            break

    if len(blocks) == 1:  # heading only: the model called this with nothing
        blocks.append(_paragraph("(left blank)"))
    return blocks


def _succeeded(result: str) -> bool:
    """Did the append actually land?

    Checked rather than assumed: notion_mcp.call_tool only prefixes transport
    failures. A Notion API error (a 404 because the page was never shared with
    the integration, most likely) comes back as its raw JSON body with no
    prefix at all, so trusting the absence of a prefix reports a letter as
    saved when nothing was written.
    """
    if not result or result.startswith(("Tool error:", "Tool '", "Error:")):
        return False
    try:
        obj = json.loads(result)
    except (ValueError, TypeError):
        return False          # a successful append always returns JSON
    if not isinstance(obj, dict):
        return False
    if obj.get("object") == "error" or obj.get("code") or obj.get("status"):
        return False
    # The real success shape is a block list: {"object": "list", "results": [...]}
    return bool(obj.get("results")) or obj.get("object") == "list"


async def write(session_id: str, letter: str) -> str:
    """Append one letter to this character's page. Returns text for the model."""
    rec = _load_map().get(session_id) or {}
    page_id = rec.get("page_id")
    if not page_id:
        logger.warning(f"letters_home: no page mapped for {session_id}")
        return "Your page isn't set up yet, so this could not be saved."

    letter = (letter or "").strip()
    if not letter:
        return "Nothing was written, so nothing was saved."

    result = await notion_mcp.call_tool(
        "API-patch-block-children",
        {"block_id": page_id, "children": _blocks_for(letter)},
    )

    if not _succeeded(result):
        # The commonest cause is the page not being shared with the Notion
        # integration, which Notion reports as a 404 object_not_found.
        logger.warning(f"letters_home: write failed for {session_id}: {result[:300]}")
        return "That could not be saved to your page just now."

    logger.info(
        "Letter home written",
        extra={"session_id": session_id, "chars": len(letter)},
    )
    return "Saved to your page. She'll find it there."
