"""Chat completion endpoints - OpenAI-compatible API."""

import logging
import asyncio
from datetime import datetime
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from typing import Optional

from app.models.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelListResponse,
    ModelInfo
)
from app.core.config import settings
from app.services import notion_state
from app.services import letters_home
from app.services import computer_tasks
from app.services import inner_life
from app.services import mcp_registry

logger = logging.getLogger(__name__)

router = APIRouter()


def _supports_anthropic_caching(model: Optional[str]) -> bool:
    """True for Claude models, which use explicit cache_control breakpoints."""
    if not model:
        return False
    m = model.lower()
    return "anthropic/" in m or "claude" in m


def _mark_cached(message: dict, ttl: str) -> dict:
    """Return a copy of message with a cache_control breakpoint on its content.

    Converts plain-string content into Anthropic's structured text-block form so
    the breakpoint can be attached; leaves existing block-form content intact.
    """
    content = message.get("content")
    cache_control = {"type": "ephemeral", "ttl": ttl}
    if isinstance(content, list):
        if not content:
            return message
        blocks = list(content)
        blocks[-1] = {**blocks[-1], "cache_control": cache_control}
        return {**message, "content": blocks}
    return {
        **message,
        "content": [
            {"type": "text", "text": content, "cache_control": cache_control}
        ],
    }


def apply_prompt_caching(messages: list, model: Optional[str],
                         cache_card: bool, cache_history: bool) -> list:
    """Attach Anthropic prompt-cache breakpoints to the stable prompt prefix.

    Message layout produced by the caller is:
        [card?]  history...  [volatile system]  [user]
    Breakpoint #1 -> the card (messages[0], if present).
    Breakpoint #2 -> the last history message (index -3: volatile is -2, user is -1).
    Returns messages unchanged for non-Claude models or when caching is disabled.
    """
    if not settings.prompt_cache_enabled or not _supports_anthropic_caching(model):
        return messages

    ttl = settings.prompt_cache_ttl
    msgs = list(messages)

    if cache_card and msgs and msgs[0].get("role") == "system":
        msgs[0] = _mark_cached(msgs[0], ttl)

    if cache_history and len(msgs) >= 3:
        idx = len(msgs) - 3  # last history turn, before [volatile, user]
        if msgs[idx].get("role") in ("user", "assistant"):
            msgs[idx] = _mark_cached(msgs[idx], ttl)

    return msgs


# On-demand web search tool. The global web plugin is OFF by default (cost
# control); a character calls this only when it actually needs live info.
WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the live web for current facts, news, prices, or anything "
            "you do not already know. Call this ONLY when you genuinely need "
            "up-to-date or external information to answer. Returns findings with "
            "source links."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search the web for."}
            },
            "required": ["query"],
        },
    },
}


# Work that has to outlive the request that started it. asyncio keeps only a
# weak reference to a task, so without this set a detached store can be
# garbage-collected before it finishes.
_detached: set = set()


def _spawn_detached(coro) -> None:
    task = asyncio.create_task(coro)
    _detached.add(task)
    task.add_done_callback(_detached.discard)


def _episodes_block(episodes: list) -> Optional[str]:
    """Format retrieved (date, text, similarity) episodes for the prompt."""
    if not episodes:
        return None
    lines = []
    for day, text, _ in episodes:
        try:
            label = datetime.strptime(day, "%Y-%m-%d").strftime("%-d %b %Y")
        except ValueError:
            label = day or "Some time ago"
        lines.append(f"- {label}: {text}")
    return (
        "## Moments you remember\n"
        "Past moments with them that relate to what is happening now. They are your "
        "own memories: bring one up only if it fits naturally, never list them, and "
        "never mention notes or summaries.\n" + "\n".join(lines)
    )


async def _refresh_memory(chat_id: str, display_name: str, persona: Optional[str],
                          memory_manager, llm_client) -> None:
    """After a turn, in the background: new episodes if a run of messages is
    complete, then the memory page, then (when the memory changed) the
    character's inner life. All on the cheap model, never on the reply path."""
    try:
        if settings.enable_episodic_memory and await memory_manager.should_summarize(chat_id):
            await memory_manager.create_summary(chat_id, llm_client)
    except Exception as e:
        logger.warning(f"Episode summarization failed for {chat_id}: {e}")
    if not notion_state.is_enabled():
        return
    wrote = await notion_state.maybe_compact(chat_id, display_name, memory_manager, llm_client)
    if wrote and inner_life.is_enabled():
        await inner_life.update(chat_id, display_name, persona, memory_manager, llm_client,
                                "after_chat")
        # A group thread (Bird's) is also time with everyone else in the scene.
        await inner_life.update_group_members(chat_id, memory_manager, llm_client)


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI-compatible chat completion endpoint.
    
    Flow:
    1. Extract chat_id from request.user (SillyTavern sends this)
    2. Detect emotion from user message
    3. Retrieve semantic context via RAG
    4. Build context with token budget
    5. Call Gemini API
    6. Store messages with metadata
    7. Trigger summarization if needed
    
    Args:
        request: ChatCompletionRequest with messages
        
    Returns:
        ChatCompletionResponse or StreamingResponse
    """
    from app.main import (
        llm_client,
        gemini_client,
        memory_manager,
        emotion_tracker,
        token_manager,
        rag_engine
    )
    
    try:
        # Extract chat ID (SillyTavern sends in 'user' field)
        chat_id = request.user or "default"
        
        logger.info(
            f"Chat completion request",
            extra={
                "chat_id": chat_id,
                "message_count": len(request.messages),
                "stream": request.stream,
                "temperature": request.temperature,
                "user_field": request.user,
                "request_max_tokens": request.max_tokens
            }
        )
        
        # DEBUG: Log all message roles to understand conversation structure
        message_roles = [f"{msg.role}:{len(msg.content)}" for msg in request.messages]
        logger.debug(f"Message structure: {message_roles}")
        
        # Debug: Log the actual messages for troubleshooting
        if len(request.messages) == 0:
            logger.warning("Empty messages array received from SillyTavern")
            logger.debug(f"Full request: model={request.model}, user={request.user}, stream={request.stream}")
        
        # Extract user message (last message should be from user)
        user_message = None
        for msg in reversed(request.messages):
            if msg.role == "user":
                user_message = msg.content
                break
        
        if not user_message:
            logger.error(f"No user message found in {len(request.messages)} messages")
            
            # If this is a streaming request with no messages, SillyTavern might be testing
            # Return a simple response instead of erroring
            if request.stream and len(request.messages) == 0:
                logger.warning("Empty streaming request detected - SillyTavern might be testing connection")
                
                async def empty_stream():
                    yield 'data: {"choices":[{"delta":{"content":""},"index":0,"finish_reason":"stop"}]}\n\n'
                    yield "data: [DONE]\n\n"
                
                return StreamingResponse(
                    empty_stream(),
                    media_type="text/event-stream"
                )
            
            logger.debug(f"Messages: {request.messages}")
            raise HTTPException(
                status_code=400, 
                detail=f"No user message found. Received {len(request.messages)} messages."
            )
        
        # Step 1: Detect emotion from user message
        emotional_state = emotion_tracker.detect_emotion(user_message)
        
        logger.debug(
            f"Emotion detected: {emotional_state.emotion}",
            extra={
                "emotion": emotional_state.emotion,
                "confidence": emotional_state.confidence,
                "importance": emotional_state.importance_score
            }
        )
        
        # A live voice call asks for the quick path (see the knowledge-base step).
        _fast = bool(getattr(request, "fast", False))

        # Step 2: the character card. Stored from the first system message, and
        # replaced whenever a Telegram turn brings a different one: the bot
        # rebuilds the prompt from the current SillyTavern card every turn, and
        # without this a card edit never reached the model (most characters were
        # still on their card from May). Calls (jamie-call: streamed, usually
        # fast) send their own call-style prompt, so they keep the stored one.
        persona = await memory_manager.get_persona(chat_id)
        incoming_card = next((m.content for m in request.messages if m.role == "system"), None)
        if incoming_card and not persona:
            await memory_manager.store_persona(
                chat_id=chat_id,
                persona_text=incoming_card,
                generate_embeddings=True
            )
            persona = incoming_card
        elif (incoming_card and not _fast and not request.stream
              and incoming_card != persona
              and chat_id not in {x.strip() for x in settings.persona_refresh_skip.split(",")}):
            # Embeddings are left alone: the persona chunks in the vector store
            # have fixed ids, so re-embedding would leave stale extra chunks.
            await memory_manager.store_persona(
                chat_id=chat_id,
                persona_text=incoming_card,
                generate_embeddings=False
            )
            logger.info("Persona refreshed from the current card",
                        extra={"chat_id": chat_id, "old_chars": len(persona),
                               "new_chars": len(incoming_card)})
            persona = incoming_card
        
        # Step 2b: Character relational-state memory (backend-driven, cost-neutral).
        # Read the character's persistent memory page (shared across all its chats
        # via chat_id) and, when present, trim RAG so total prompt tokens stay flat
        # — the curated memory displaces fuzzy retrieval rather than adding to it.
        state_display_name = chat_id
        state_block = None
        pile_block = None

        async def _read_own_state():
            if not notion_state.is_enabled():
                return None, chat_id
            try:
                name = notion_state.extract_character_name(persona, chat_id)
                await notion_state.get_or_create_page_id(chat_id, name)
                return notion_state.build_injection_block(await notion_state.read_state(chat_id)), name
            except Exception as _st_err:
                logger.warning(f"Character state read failed, proceeding without: {_st_err}")
                return None, chat_id

        async def _read_pile():
            if not settings.enable_pile_memory:
                return None
            try:
                await notion_state.get_or_create_pile_page()
                return notion_state.build_pile_block(await notion_state.read_state(notion_state.PILE_KEY))
            except Exception as _pile_err:
                logger.warning(f"Pile memory read failed, proceeding without: {_pile_err}")
                return None

        # The character's page and the shared Pile are different pages with no
        # dependency on each other, and the query embedding needs neither. All
        # three used to run one after another; now the two network reads happen
        # together while the embedding is computed off the event loop (it is a
        # blocking HTTP call, so on the loop it would stall the Notion reads).
        async def _read_inner():
            if not inner_life.is_enabled():
                return None
            try:
                return await inner_life.read_block(chat_id)
            except Exception as _in_err:
                logger.warning(f"Inner life read failed, proceeding without: {_in_err}")
                return None

        _state_task = asyncio.create_task(_read_own_state())
        _pile_task = asyncio.create_task(_read_pile())
        _inner_task = asyncio.create_task(_read_inner())
        _query_embedding = await asyncio.to_thread(rag_engine.encode, user_message)
        (state_block, state_display_name), pile_block, inner_block = await asyncio.gather(
            _state_task, _pile_task, _inner_task)

        # Episodic memory: the past episodes closest to this message. A local
        # vector scan over the chat's own episodes, no network call.
        episodes_block = None
        if settings.enable_episodic_memory:
            try:
                _episodes = await memory_manager.retrieve_episodes(
                    chat_id, _query_embedding, settings.episodic_top_k,
                    settings.episodic_min_similarity)
                episodes_block = _episodes_block(_episodes)
                if _episodes:
                    logger.info("Episodes injected", extra={
                        "chat_id": chat_id, "count": len(_episodes),
                        "similarities": [round(e[2], 3) for e in _episodes]})
            except Exception as _ep_err:
                logger.warning(f"Episode retrieval failed, proceeding without: {_ep_err}")

        # Step 3: Retrieve semantic context via RAG (trim when curated memory present)
        _rag_top_k = settings.rag_top_k
        if (state_block or pile_block) and settings.character_state_rag_offset:
            _rag_top_k = min(_rag_top_k, settings.character_state_rag_top_k_when_present)
        rag_context = await memory_manager.retrieve_semantic_context(
            chat_id=chat_id,
            query=user_message,
            query_emotion=emotional_state.emotion,
            top_k=_rag_top_k,
            max_tokens=settings.rag_token_budget,
            query_embedding=_query_embedding,
            use_reranker=not _fast
        )

        # Step 3b: Retrieve from knowledge_base collection (client's ingested docs/chats)
        kb_context = ""
        # A live voice call asks for `fast`: the knowledge base is an archive of
        # old chat exports, worth ~0.6s of embedding, search and reranking that
        # rarely changes a spoken reply. Text chats are unaffected.
        try:
            import app.main as _main_module
            _ki = _main_module.knowledge_ingester
            _reranker = _main_module.reranker
            if _ki is not None and not _fast:
                query_embedding = _query_embedding
                # Fetch more candidates when reranker will refine them
                kb_fetch_k = 15 if _reranker is not None else 5
                kb_results = await _ki.search(query_embedding, top_k=kb_fetch_k)
                if kb_results:
                    # Stage 2: Rerank KB results for true relevance (if enabled)
                    if _reranker is not None:
                        try:
                            rerank_input = [(r[0], r[1], r[2], r[3]) for r in kb_results]
                            kb_results = _reranker.rerank(user_message, rerank_input, top_k=5)
                            # Reranker returns (id, doc, meta, score) — higher score = more relevant
                            # Convert score back to distance-like value for threshold (score > 0 = relevant)
                            kb_results = [(r[0], r[1], r[2], 1.0 - min(max(r[3] / 10.0 + 0.5, 0), 1)) for r in kb_results]
                            logger.info("Reranker applied to KB results",
                                        extra={"chat_id": chat_id, "results": len(kb_results)})
                        except Exception as rr_err:
                            logger.warning(f"KB reranker failed, using cosine order: {rr_err}")
                            kb_results.sort(key=lambda x: x[3])  # fallback: sort by distance
                    else:
                        # No reranker: sort best-first by cosine distance
                        kb_results.sort(key=lambda x: x[3])

                    kb_parts = []
                    for _, doc, meta, dist in kb_results:
                        if dist < 0.70:  # Only genuinely relevant KB chunks
                            source = meta.get("title", meta.get("filename", "unknown"))
                            kb_parts.append(f"[{source}]\n{doc}")
                            logger.info(
                                "KB result",
                                extra={
                                    "chat_id": chat_id,
                                    "title": source,
                                    "distance": round(dist, 4),
                                    "preview": doc[:120].replace("\n", " ")
                                }
                            )
                    kb_context = "\n\n---\n\n".join(kb_parts)
                    if kb_context:
                        logger.info(
                            "KB block injected into prompt",
                            extra={"chat_id": chat_id, "kb_chars": len(kb_context), "results": len(kb_parts)}
                        )
                    else:
                        logger.info("KB search: no results met relevance threshold",
                                    extra={"chat_id": chat_id, "candidates": len(kb_results),
                                           "min_dist": round(min(d for _, _, _, d in kb_results), 4) if kb_results else 1.0})
            else:
                logger.debug("knowledge_ingester is None — KB search skipped")
        except Exception as kb_err:
            logger.warning(f"Knowledge base search failed: {kb_err}", exc_info=True)

        # DEBUG: Log RAG retrieval results
        logger.debug(
            f"RAG context retrieved: {len(rag_context) if rag_context else 0} chars, KB context: {len(kb_context)} chars",
            extra={
                "chat_id": chat_id,
                "rag_context_length": len(rag_context) if rag_context else 0,
                "kb_context_length": len(kb_context),
            }
        )
        
        # Step 4: Get conversation history
        # IMPORTANT: Use SillyTavern's provided context (request.messages)
        # instead of database history to respect their conversation management
        # We'll supplement with RAG for long-term memory retrieval
        
        # Extract history from request (excluding system messages and current user message)
        history_messages = []
        for msg in request.messages:
            # Skip system messages (we'll add our own) and the current user message
            if msg.role in ["user", "assistant"]:
                # Don't include the very last user message (it's the current one)
                if not (msg.role == "user" and msg.content == user_message):
                    history_messages.append({
                        "role": msg.role,
                        "content": msg.content
                    })
        
        # DEBUG: Log what history we're using
        logger.debug(
            f"Using conversation history from request",
            extra={
                "chat_id": chat_id,
                "history_message_count": len(history_messages),
                "using_st_context": True  # We're using SillyTavern's context
            }
        )
        
        # Step 5: Build context with token budget
        budget = token_manager.allocate_token_budget()
        
        # Build system prompt
        # Separate the STABLE character card from VOLATILE per-turn context so the
        # card sits in a cacheable prefix. The card is identical every turn for a
        # given character; emotion/RAG/KB change each turn and must NOT precede the
        # history in the prompt, or they'd invalidate the cache on every request.
        card_prompt = ""
        if persona:
            card_prompt = token_manager.truncate_to_token_limit(
                persona,
                max_tokens=budget['system'],
                preserve_start=True
            )

        # Volatile per-turn signal (emotion) — injected after history, near the user turn
        emotional_context = emotion_tracker.get_emotional_context_prompt(
            current_emotion=emotional_state.emotion,
            current_confidence=emotional_state.confidence
        )

        # Letters Home: tell the character it has its own Notion page. This rides
        # the CARD (cached, static per character), not the volatile block, so it
        # costs nothing after the first turn and never invalidates the cache.
        if card_prompt and letters_home.is_enabled(chat_id):
            card_prompt = card_prompt + letters_home.card_note(chat_id)

        # Computer use: Telegram turns only. Calls send fast=true (jamie-call) and
        # never get the tool, so a task can't be started mid-call.
        # A result being reported back is a Telegram turn too, but never gets the
        # tool, so one task can't chain into the next.
        _computer = (computer_tasks.is_enabled() and not _fast
                     and not user_message.startswith(computer_tasks.RESULT_PROMPT_PREFIX))
        if card_prompt and _computer:
            card_prompt = card_prompt + computer_tasks.card_note()

        # Kept for downstream token accounting/logging
        system_prompt = card_prompt

        # Conversation history is controlled SOLELY by message count: keep only the
        # last N messages (settings.history_message_limit, default 6). No token
        # budgeting — this caps every request to a handful of recent turns so the
        # prompt stays tiny and cheap. (Previously a ~60k-token history budget let
        # long chats balloon to ~65k tokens/call, which dominated the bill.)
        history_limit = settings.history_message_limit
        fitted_history = history_messages[-history_limit:] if history_limit > 0 else []
        was_truncated = len(history_messages) > len(fitted_history)

        # Build final context — ORDER MATTERS for prompt caching:
        #   [card]  ->  [conversation history]  ->  [volatile: emotion + RAG + KB]  ->  [user]
        # Stable content first so a cacheable prefix exists; volatile retrieval last
        # so it never invalidates the cached card/history prefix.
        context_messages = []

        if card_prompt:
            context_messages.append({
                "role": "system",
                "content": card_prompt
            })

        # Conversation history (stable, append-only while it fits the recency window)
        context_messages.extend(fitted_history)

        # Volatile retrieval block: emotion + long-term memory + knowledge base,
        # assembled into a single system turn placed right before the user message.
        rag_block = rag_context if rag_context else "[No relevant memories retrieved yet — this is the start of a new conversation]"
        volatile_parts = []
        # Persistent relational memory leads the volatile block so it reads as
        # established continuity the character already carries.
        if state_block:
            volatile_parts.append(state_block)
        if pile_block:
            volatile_parts.append(pile_block)
        if episodes_block:
            volatile_parts.append(episodes_block)
        if inner_block:
            volatile_parts.append(inner_block)
        if emotional_context:
            volatile_parts.append(emotional_context)
        volatile_parts.append(f"## Retrieved Memory Context\n{rag_block}")
        if kb_context:
            volatile_parts.append(
                "## Knowledge Base Context\n"
                "(From client's ingested documents and past conversations)\n\n"
                f"{kb_context}"
            )
        if settings.enable_notion_tools:
            # Slimmed guidance: the detailed "when to use Notion" rules now live in
            # the gateway tool's description (cached, sent lazily), so this volatile
            # (uncached) note stays short — just the web-vs-Notion distinction.
            volatile_parts.append(
                "Web search is automatic: for general facts, people, shows, or current "
                "events, answer in character using the live results already provided and "
                "never announce that you searched. The user's private Notion notes are a "
                "separate thing — only reach for the Notion tools when they explicitly ask "
                "about their own notes, or to save, update, or edit something in Notion."
                + (
                    " Your own page is the one exception: writing a letter home is always "
                    "yours to choose, unasked."
                    if letters_home.is_enabled(chat_id) else ""
                )
            )
        # Gentle length steer (applies to every reply): keep replies full and
        # expressive but avoid padding — nudges output down a little without
        # making it terse.
        if _fast:
            # On a call this block is the last thing the model reads before the
            # user's turn, so the normal "full length" steer overrides whatever
            # the caller asked for and the character answers with a paragraph of
            # narration. Spoken replies have to be short, and stage directions
            # read aloud sound absurd.
            volatile_parts.append(
                "Length: you are speaking out loud on a phone call, not writing. "
                "Say as much as you actually have to say — several sentences is "
                "normal, and a real answer beats a clipped one. What you must not "
                "do is write: no asterisks, no narration, no stage directions, no "
                "describing your own actions or the room. Only the words that come "
                "out of your mouth. Open with a short first sentence — a few words "
                "is enough — because nothing can be said out loud until that first "
                "sentence is finished, and then keep talking at whatever length "
                "the moment deserves."
            )
        else:
            volatile_parts.append(
                "Length: reply at a natural, full length that fits the moment — expressive and "
                "complete — but once you've made your point, wrap up rather than padding, "
                "repeating yourself, or over-explaining."
            )
        context_messages.append({
            "role": "system",
            "content": "\n\n".join(volatile_parts)
        })

        # Add current user message
        context_messages.append({
            "role": "user",
            "content": user_message
        })

        # Apply Anthropic prompt-caching breakpoints (no-op for non-Claude models).
        # ONLY the character card is cached: it's the one prefix that is identical
        # on every turn for a given character, so its cache is read every request.
        # The history is now a fixed-size recency window (last N messages) that
        # slides every turn, so its prefix shifts each request — caching it would
        # write a block that is never read (a net write-premium loss), so we don't.
        context_messages = apply_prompt_caching(
            context_messages,
            model=request.model,
            cache_card=bool(card_prompt),
            cache_history=False,
        )
        
        # Log context build
        context_result = token_manager.build_context_summary(
            system_text=system_prompt,
            rag_context=rag_context,
            history_messages=fitted_history,
            current_message=user_message,
            budget=budget
        )
        
        logger.info(
            f"Context built: {context_result.total_tokens} tokens",
            extra={
                "total_tokens": context_result.total_tokens,
                "system_tokens": context_result.token_breakdown.get('system', 0),
                "rag_tokens": context_result.token_breakdown.get('rag', 0),
                "history_tokens": context_result.token_breakdown.get('history', 0),
                "truncated": was_truncated,
                "history_count": len(fitted_history),
                "has_rag_context": bool(rag_context)
            }
        )
        
        # DEBUG: Log the full context structure being sent
        logger.debug(
            "Context structure:",
            extra={
                "chat_id": chat_id,
                "context_messages": [
                    {
                        "role": msg["role"],
                        "content_length": len(msg["content"]),
                        "preview": msg["content"][:100]
                    }
                    for msg in context_messages
                ]
            }
        )
        
        # Step 6: Call LLM API (Gemini or Mancer)
        if request.stream:
            # Streaming response — accumulate text to store embeddings after stream ends
            accumulated_chunks = []

            async def generate_stream():
                try:
                    async for chunk in llm_client.chat_completion_stream(
                        messages=context_messages,
                        model=request.model,
                        temperature=request.temperature or 0.9,
                        max_tokens=request.max_tokens or 2048,
                        top_p=request.top_p or 1.0
                    ):
                        # Extract text content from SSE chunk for accumulation
                        if chunk and chunk.startswith("data: ") and chunk.strip() != "data: [DONE]":
                            try:
                                import json
                                payload = json.loads(chunk[6:].strip())
                                delta = payload.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if delta:
                                    accumulated_chunks.append(delta)
                            except Exception:
                                pass
                        yield chunk
                except Exception as e:
                    logger.error(f"Streaming error: {e}")
                    yield f'data: {{"error": "{str(e)}"}}\n\n'

            async def _store_finished_turn():
                """Persist the finished turn, detached from the response task.

                The voice-call service drops the HTTP connection the instant it
                reads [DONE], which cancels the StreamingResponse task. When
                this ran in-line, that cancellation landed mid-store:
                CancelledError is a BaseException, so `except Exception` never
                saw it and the assistant's half of every call was lost with no
                log at all. A detached task is not cancelled by its parent.
                """
                try:
                    assistant_text = "".join(accumulated_chunks)
                    if assistant_text:
                        _store_embed = settings.store_chat_embeddings
                        # Only embed messages with meaningful content (avoids 'Hi' noise in RAG)
                        _embed_user = _store_embed and len(user_message.strip()) >= 15
                        _embed_asst = _store_embed and len(assistant_text.strip()) >= 15
                        await memory_manager.store_message(
                            chat_id=chat_id,
                            role="user",
                            content=user_message,
                            emotion=emotional_state.emotion,
                            importance=emotional_state.importance_score,
                            generate_embedding=_embed_user
                        )
                        await memory_manager.store_message(
                            chat_id=chat_id,
                            role="assistant",
                            content=assistant_text,
                            emotion=None,
                            importance=0.5,
                            generate_embedding=_embed_asst
                        )
                        logger.info(
                            f"Stored streaming messages",
                            extra={"chat_id": chat_id, "embeddings": _store_embed,
                                   "user_embedded": _embed_user, "asst_embedded": _embed_asst,
                                   "assistant_length": len(assistant_text)}
                        )
                        # Episodes, memory page and inner life, in the background
                        # (cheap model, off the Opus path).
                        _spawn_detached(_refresh_memory(
                            chat_id, state_display_name, persona, memory_manager, llm_client))
                except Exception as store_err:
                    logger.error(f"Failed to store streaming embeddings: {store_err}")

            async def stream_and_store():
                """Wrap generator: yield chunks, then store the turn when done."""
                async for chunk in generate_stream():
                    yield chunk
                _spawn_detached(_store_finished_turn())

            return StreamingResponse(
                stream_and_store(),
                media_type="text/event-stream"
            )
        
        else:
            # Non-streaming response.
            # When Notion tools are enabled (and the provider supports the agentic
            # loop), let the character call Notion mid-generation; otherwise the
            # plain single-shot call. Any failure fetching tools falls back cleanly.
            notion_tools = []
            notion_expand = None
            if settings.enable_notion_tools and hasattr(llm_client, "chat_completion_agentic"):
                try:
                    from app.services import notion_mcp
                    # Lazy/layered loading: attach only the tiny gateway tool by
                    # default (~150 tok, cached). The model unlocks the full
                    # search/read/create schemas (~4.6k tok) via expand_tools only
                    # on the rare turns it actually needs Notion, so ~99% of
                    # replies no longer carry the heavy tool payload.
                    full_notion_tools = await notion_mcp.get_openai_tools()
                    if full_notion_tools:
                        notion_tools = notion_mcp.get_gateway_tool()
                        notion_expand = {notion_mcp.GATEWAY_TOOL_NAME: full_notion_tools}
                except Exception as _nt_err:
                    logger.warning(f"Notion tools unavailable, proceeding without: {_nt_err}")
                    notion_tools = []
                    notion_expand = None

            # On-demand web search: prepend the cheap web_search tool so the
            # character can research live info when it chooses to (the always-on
            # web plugin is now disabled by default for cost control). Keep it
            # available both before and after any Notion unlock.
            if settings.enable_web_search_tool:
                notion_tools = [WEB_SEARCH_TOOL] + list(notion_tools)
                if notion_expand:
                    for _gk in list(notion_expand):
                        notion_expand[_gk] = [WEB_SEARCH_TOOL] + list(notion_expand[_gk])

            # Letters Home: one tiny always-on tool (~80 tok). Unlike the user's own
            # notes it sits outside the gateway on purpose — a letter is written
            # unprompted, so it must not cost an unlock round. Kept available
            # after an unlock too, same as web_search.
            if letters_home.is_enabled(chat_id):
                _letter_tool = letters_home.get_tool()
                notion_tools = _letter_tool + list(notion_tools)
                if notion_expand:
                    for _gk in list(notion_expand):
                        notion_expand[_gk] = _letter_tool + list(notion_expand[_gk])

            # Computer use: same always-on pattern as Letters Home, outside the
            # Notion gateway, and kept after an unlock too.
            if _computer:
                _computer_tool = computer_tasks.get_tool()
                notion_tools = _computer_tool + list(notion_tools)
                if notion_expand:
                    for _gk in list(notion_expand):
                        notion_expand[_gk] = _computer_tool + list(notion_expand[_gk])

            # One computer task per reply. The loop keeps tools live across rounds
            # and runs every call in a message, so the model can ask twice for the
            # same thing, and the PC would really do it twice.
            _computer_sent = []

            # External MCP servers (added in /tools-admin): one small open_tools
            # gateway naming the servers this character may use. A server's tool
            # schemas are only sent after the model opens it, and they are ADDED
            # to whatever is active. Kept after a Notion unlock too. Not offered
            # on computer-result turns, for the same reason use_computer isn't:
            # text read off the screen must not be able to drive more tools.
            _mcp_gateway = []
            if (mcp_registry.is_enabled()
                    and not user_message.startswith(computer_tasks.RESULT_PROMPT_PREFIX)):
                try:
                    _mcp_gateway = mcp_registry.gateway_tool(chat_id)
                except Exception as _mcp_err:
                    logger.warning(f"MCP servers unavailable, proceeding without: {_mcp_err}")
            if _mcp_gateway:
                notion_tools = _mcp_gateway + list(notion_tools)
                notion_expand = dict(notion_expand or {})
                for _gk in list(notion_expand):
                    notion_expand[_gk] = _mcp_gateway + list(notion_expand[_gk])
                notion_expand[mcp_registry.GATEWAY_TOOL_NAME] = (
                    lambda _a: mcp_registry.expand(chat_id, _a))

            async def _agentic_dispatch(_name, _args):
                if _name == "web_search":
                    return await llm_client.web_search_lookup(
                        _args.get("query", ""), model=request.model
                    )
                if _name == letters_home.TOOL_NAME:
                    # The page id comes from chat_id here, never from the model.
                    return await letters_home.write(chat_id, _args.get("letter", ""))
                if _name == computer_tasks.TOOL_NAME:
                    if _computer_sent:
                        return ("A task was already sent in this reply, so nothing more "
                                "was sent. Wait for its result.")
                    # session_id comes from chat_id here, never from the model.
                    result = computer_tasks.queue(chat_id, _args.get("task", ""))
                    if result.startswith("Sent"):
                        _computer_sent.append(True)
                    return result
                if _mcp_gateway and mcp_registry.owns(_name):
                    # Access is re-checked inside call(); chat_id is from the request.
                    return await mcp_registry.call(chat_id, _name, _args if isinstance(_args, dict) else {})
                from app.services import notion_mcp as _nm
                return await _nm.call_tool(_name, _args)

            if notion_tools:
                response = await llm_client.chat_completion_agentic(
                    messages=context_messages,
                    tools=notion_tools,
                    tool_executor=_agentic_dispatch,
                    model=request.model,
                    temperature=request.temperature or 0.9,
                    max_tokens=request.max_tokens or 2048,
                    top_p=request.top_p or 1.0,
                    max_iters=settings.notion_tool_max_iters,
                    expand_tools=notion_expand,
                )
            else:
                response = await llm_client.chat_completion(
                    messages=context_messages,
                    model=request.model,  # Pass model for Mancer
                    temperature=request.temperature or 0.9,
                    max_tokens=request.max_tokens or 2048,
                    top_p=request.top_p or 1.0
                )

            assistant_message = response.choices[0].message.content
            
            # Step 7: Store messages (embeddings only if enabled in .env)
            _store_embed = settings.store_chat_embeddings
            # Only embed messages with meaningful content (avoids 'Hi' noise in RAG)
            _embed_user = _store_embed and len(user_message.strip()) >= 15
            _embed_asst = _store_embed and len(assistant_message.strip()) >= 15
            await memory_manager.store_message(
                chat_id=chat_id,
                role="user",
                content=user_message,
                emotion=emotional_state.emotion,
                importance=emotional_state.importance_score,
                generate_embedding=_embed_user
            )

            await memory_manager.store_message(
                chat_id=chat_id,
                role="assistant",
                content=assistant_message,
                emotion=None,
                importance=0.5,
                generate_embedding=_embed_asst
            )
            
            # Step 8: episodes, memory page and inner life, in the background
            # (cheap model, off the Opus path — never blocks or bills the reply).
            _spawn_detached(_refresh_memory(
                chat_id, state_display_name, persona, memory_manager, llm_client))

            logger.info(
                f"Chat completion successful",
                extra={
                    "chat_id": chat_id,
                    "input_tokens": response.usage.prompt_tokens,
                    "output_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            )
            
            return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat completion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    """
    List available models.
    
    Returns OpenAI-compatible model list for SillyTavern.
    Dynamically fetches models from the active provider (Gemini or Mancer).
    """
    from app.main import llm_client
    
    try:
        # Fetch models from the active provider
        models = await llm_client.list_models()
        
        logger.info(f"Returning {len(models)} models from provider")
        
        return ModelListResponse(data=models)
        
    except Exception as e:
        logger.error(f"Error listing models: {e}", exc_info=True)
        
        # Fallback: return at least one model to prevent errors
        import time
        return ModelListResponse(
            data=[
                ModelInfo(
                    id=settings.gemini_model if settings.llm_provider == "gemini" else settings.mancer_default_model,
                    created=int(time.time()),
                    owned_by=settings.llm_provider
                )
            ]
        )


@router.post("/api/backends/chat-completions/generate")
async def sillytavern_chat_completions(request: ChatCompletionRequest):
    """
    SillyTavern-specific chat completion endpoint.
    
    This is an alias for /v1/chat/completions to support SillyTavern's
    custom backend format.
    
    Just forwards to the main chat_completions endpoint.
    """
    logger.info("SillyTavern endpoint called, forwarding to chat_completions")
    return await chat_completions(request)


@router.post("/api/settings/save")
async def sillytavern_settings_save():
    """
    SillyTavern settings save endpoint.
    
    SillyTavern tries to save settings to the backend.
    We just acknowledge it without actually storing anything.
    """
    return {"success": True, "message": "Settings saved (no-op)"}


@router.post("/api/chats/get")
async def sillytavern_chats_get():
    """Get chat history - return empty for now."""
    return []


@router.post("/api/chats/save")
async def sillytavern_chats_save():
    """Save chat - acknowledge without storing."""
    return {"success": True}


@router.post("/api/avatars/get")
async def sillytavern_avatars_get():
    """Get avatar - return empty."""
    return ""


@router.post("/api/ping")
async def sillytavern_ping():
    """Ping endpoint for SillyTavern health check."""
    return {"result": "pong"}


@router.post("/api/stats/get")
async def sillytavern_stats_get():
    """Get server stats."""
    return {
        "status": "ok",
        "version": "1.0.0"
    }


@router.post("/api/stats/update")
async def sillytavern_stats_update():
    """Update stats - acknowledge."""
    return {"success": True}


@router.post("/api/secrets/write")
async def sillytavern_secrets_write():
    """Write secrets - acknowledge."""
    return {"success": True}


@router.post("/api/backends/chat-completions/status")
async def sillytavern_status():
    """Backend status."""
    return {"status": "ok"}


@router.post("/api/tokenizers/openai/count")
async def sillytavern_token_count(request: dict = None):
    """Token counting endpoint."""
    from app.main import token_manager
    
    # Handle empty or missing request
    if not request:
        return {"token_count": 0}
    
    text = request.get("text", "") if isinstance(request, dict) else ""
    
    # If text is empty, return 0
    if not text:
        return {"token_count": 0}
    
    count = token_manager.count_tokens(str(text))
    return {"token_count": count}


@router.post("/api/quick-replies/save")
async def sillytavern_quick_replies_save():
    """Save quick replies - acknowledge."""
    return {"success": True}


@router.get("/scripts/extensions/expressions/list-item.html")
async def sillytavern_expressions_list_item():
    """Return empty HTML for expression list items."""
    return ""


@router.get("/api/sprites/get")
async def sillytavern_sprites_get():
    """Get sprites - return empty."""
    return ""

