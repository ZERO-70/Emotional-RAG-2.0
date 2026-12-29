"""Application configuration using Pydantic settings."""

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # LLM Provider Selection
    llm_provider: str = "openrouter"  # Options: "gemini", "mancer", or "openrouter"
    
    # Gemini API Configuration
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-1.5-pro"
    
    # Mancer API Configuration
    mancer_api_key: Optional[str] = None
    mancer_base_url: str = "https://neuro.mancer.tech/oai/v1"
    mancer_default_model: str = "mytholite"
    
    # OpenRouter API Configuration
    openrouter_api_key: Optional[str] = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_default_model: str = "google/gemma-2-9b-it:free"
    openrouter_site_url: Optional[str] = None
    openrouter_site_name: Optional[str] = None
    # Enable OpenRouter's built-in web search plugin so characters can research
    # live info. Runs a web search on relevant queries (adds cost/latency per
    # message). Set OPENROUTER_WEB_SEARCH=false in .env to disable.
    # Default OFF for cost control: live web search is no longer attached to
    # every reply. Characters invoke it ON DEMAND via the `web_search` tool.
    openrouter_web_search: bool = False
    # Offer the on-demand web_search tool so characters can research live
    # info only when they choose to (replaces the always-on web plugin).
    enable_web_search_tool: bool = True

    # OpenAI API Configuration (used for embeddings)
    openai_api_key: Optional[str] = None
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    
    # Memory Configuration
    max_working_memory_size: int = 20
    summarize_after_messages: int = 20
    db_path: str = "./data/sessions"
    
    # RAG Configuration
    embedding_provider: str = "openai"  # "openai" or "local"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    rag_top_k: int = 3
    
    # Phase 2: Feature Flags
    enable_chromadb: bool = True
    store_chat_embeddings: bool = True  # Set False to stop writing new embeddings (saves space)
    ingest_knowledge_base: bool = True  # Set False to disable knowledge_base ingestion on startup
    reset_ingestion_on_start: bool = False  # Set True to delete manifest and force full re-ingest on every startup
    enable_reranking: bool = False
    enable_transformer_emotions: bool = False
    enable_redis: bool = False
    enable_postgresql: bool = False
    enable_metrics: bool = False
    enable_notion_tools: bool = False  # Let characters call Notion MCP tools (search/read/create)
    notion_tool_max_iters: int = 3     # Max tool-call rounds/response (capped for cost control; round 1 often spent on the lazy 'open_notion' gateway)
    notion_default_parent_id: str = ""  # Notion data_source/database id new pages are created under

    # --- Letters Home (per-character append-only Notion page) ---
    # Each character has its own page under The Sanctuary > Letters Home. The
    # page id is resolved on the backend from data/letters_home_pages.json, so a
    # character can only ever append to its own. Needs enable_notion_tools too.
    enable_letters_home: bool = False  # master switch (enable via .env)

    # --- Computer use (tasks run by a worker on her Windows PC) ---
    # See app/services/computer_tasks.py. Telegram turns only (not calls).
    enable_computer_tool: bool = False  # master switch / kill switch
    computer_token: str = ""            # bearer token shared with the worker and the bot
    computer_worker_offline_after_s: int = 60   # no poll for this long = PC offline
    computer_task_stale_after_s: int = 900      # claimed but unanswered -> failed
    computer_max_pending: int = 3               # queued + running, across all characters

    # --- External MCP servers (added in the /tools-admin page) ---
    # See app/services/mcp_registry.py. Characters get one small open_tools
    # gateway listing the servers they may use; a server's tools are only sent
    # after the model opens it.
    enable_external_mcp: bool = False   # master switch / kill switch
    mcp_admin_password: str = ""        # /tools-admin login; page is off while empty
    mcp_secret_key: str = ""            # Fernet key for stored secrets; empty = data/mcp_secret.key
    mcp_public_base_url: str = ""       # public https base the admin page is served on (OAuth callback base)
    mcp_characters_file: str = "../telegram-messenger/persona_mapping.json"  # names + session ids for the access picker
    mcp_stdio_sandbox: str = "bwrap"    # bwrap | none (none = unsandboxed, local testing only)
    mcp_stdio_network: str = "isolated" # isolated (pasta: internet only, no host ports) | host
    mcp_stdio_idle_minutes: int = 20    # stop an unused stdio server after this long
    mcp_tool_timeout_s: int = 60        # one tool call

    # --- Character relational-state memory (backend-driven, cost-neutral) ---
    # Each character keeps ONE Notion page (a "relational memory") shared across
    # all of its chats (keyed by the session_id in request.user). The LLM never
    # writes it — the backend reads it into context (offsetting RAG so tokens stay
    # flat) and a CHEAP model refreshes it in a background task off the Opus path.
    enable_character_state: bool = False           # master switch (enable via .env)
    character_state_parent_id: str = ""            # Notion data_source id state pages live under; falls back to notion_default_parent_id
    character_state_model: str = "anthropic/claude-haiku-4-5"  # cheap model used ONLY to compact the memory (never Opus)
    character_state_compact_cooldown_min: int = 15  # min minutes between compactions per character
    character_state_compact_min_new_msgs: int = 6   # min new messages since last compaction before we bother
    character_state_recent_msgs: int = 30           # how many recent messages feed a compaction
    character_state_max_inject_chars: int = 4000    # hard cap on the memory block injected into context (~1,000 tokens); Bird's full memory is ~4,100
    character_state_rag_offset: bool = True         # trim RAG top_k when a memory block is present (keeps total tokens flat)
    character_state_rag_top_k_when_present: int = 1  # rag_top_k to use when a memory block is injected
    character_state_read_ttl_sec: int = 45          # in-process cache TTL for the memory read (avoids a Notion call every turn)
    character_state_read_timeout_sec: float = 6.0   # hot-path Notion read timeout; on timeout we proceed without the block

    # --- Shared "pile" memory (cross-character continuity) ---
    # One shared Notion page every character reads + contributes to, so something
    # logged from one character's channel is known to the others. Injected next to
    # the character's own memory; RAG is trimmed further to keep tokens flat.
    enable_pile_memory: bool = False                # master switch (enable via .env)
    pile_page_title: str = "The Pile — Shared Memory"
    pile_max_inject_chars: int = 1800               # cap on the pile block injected into context

    # --- Episodic memory ("remember when") ---
    # Every summarize_after_messages messages become one dated episode (cheap
    # model, background), embedded and stored in the chat's own SQLite db. The
    # episodes closest to the current message are injected into each reply.
    enable_episodic_memory: bool = False            # master switch (enable via .env)
    episodic_top_k: int = 2                         # episodes injected per reply
    episodic_min_similarity: float = 0.30           # cosine floor; small talk scores ~0.2, real matches 0.3+
    memory_user_name: str = ""                      # her name, used for her lines in episode prompts ("THEM" if empty)

    # Session ids whose stored card is NOT replaced when a Telegram turn brings a
    # different one (comma separated). See Step 2 in app/routes/chat.py.
    persona_refresh_skip: str = ""

    # --- Inner life (per-character private state, auto-updated) ---
    # One Notion page per character ("<Name> — Inner Life"): mood, what's on their
    # mind about her, what to bring up next, what they've been up to. Rewritten by
    # the cheap model after each memory compaction and at least once a day even
    # when she hasn't talked to them. See app/services/inner_life.py.
    enable_inner_life: bool = False                 # master switch (enable via .env)
    inner_life_max_inject_chars: int = 1600         # cap on the block injected into context
    inner_life_daily_hours: float = 24.0            # refresh a quiet character after this long
    inner_life_check_minutes: float = 30.0          # how often the daily refresher looks
    inner_life_group_chats: str = ""                # session ids of group threads (Bird's), comma separated
    inner_life_group_cooldown_hours: float = 3.0    # min gap between group-triggered updates per character

    # Phase 2: ChromaDB Configuration
    chromadb_path: str = "./data/chromadb"
    chromadb_host: Optional[str] = None
    chromadb_port: Optional[int] = None
    
    # Phase 2: Reranking Configuration
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranking_candidates: int = 50
    reranking_top_k: int = 10
    
    # Phase 2: Advanced Emotion Detection
    emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"
    emotion_confidence_threshold: float = 0.5
    
    # Phase 2: Redis Configuration
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl: int = 1800  # 30 minutes
    redis_max_connections: int = 10
    
    # Phase 2: PostgreSQL Configuration
    postgres_url: Optional[str] = None
    postgres_pool_size: int = 10
    postgres_max_overflow: int = 20
    
    # Token Budget (percentage allocation)
    system_token_percent: int = 20
    rag_token_percent: int = 25
    history_token_percent: int = 35
    response_token_percent: int = 20

    # Conversation history is controlled SOLELY by message count, not token budget.
    # We send the last N messages verbatim. Keeping this small keeps every request
    # tiny and cheap (the previous token-budget approach let history grow to ~60k
    # tokens/call, which dominated cost). history_token_percent above no longer
    # governs history length — it is retained only for legacy budget accounting.
    history_message_limit: int = 6

    # Prompt Caching (Anthropic/Claude via OpenRouter)
    # Adds cache_control breakpoints to the stable prompt prefix (character card +
    # conversation history). No-op for non-Claude models. TTL options: "5m" or "1h".
    prompt_cache_enabled: bool = True
    prompt_cache_ttl: str = "1h"

    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "json"
    
    # Computed Properties
    @property
    def max_context_tokens(self) -> int:
        """Maximum tokens for entire context (provider-dependent)."""
        if self.llm_provider == "mancer":
            # Most Mancer models have 4k-8k context
            return 8000
        elif self.llm_provider == "openrouter":
            # Claude Opus 4.x via OpenRouter has a 1M context window. We cap well
            # below that: enough to keep conversation history append-only (stable,
            # cacheable prefix) and give characters long memory, without sending
            # the entire 1M every turn. History/RAG split is tuned via *_token_percent.
            return 150000
        else:
            # Gemini 1.5 Pro has 128k context window
            return 128000
    
    @property
    def max_response_tokens(self) -> int:
        """Maximum tokens for model response (provider-dependent)."""
        if self.llm_provider == "mancer":
            # Most Mancer models have 2k-4k max output
            return 2048
        elif self.llm_provider == "openrouter":
            # OpenRouter free tier models typically 2k max output
            return 4096
        else:
            # Gemini 1.5 Pro max output
            return 8192
    
    @property
    def system_token_budget(self) -> int:
        """Token budget for system/persona content."""
        return int(self.max_context_tokens * self.system_token_percent / 100)
    
    @property
    def rag_token_budget(self) -> int:
        """Token budget for RAG retrieved context."""
        return int(self.max_context_tokens * self.rag_token_percent / 100)
    
    @property
    def history_token_budget(self) -> int:
        """Token budget for conversation history."""
        return int(self.max_context_tokens * self.history_token_percent / 100)
    
    @property
    def response_token_budget(self) -> int:
        """Token budget for model response."""
        return int(self.max_context_tokens * self.response_token_percent / 100)
    
    def ensure_data_directories(self) -> None:
        """Create data directories if they don't exist."""
        Path(self.db_path).mkdir(parents=True, exist_ok=True)
        Path("./data/embeddings").mkdir(parents=True, exist_ok=True)
        Path("./logs").mkdir(parents=True, exist_ok=True)
        
        # Phase 2 directories
        if self.enable_chromadb:
            Path(self.chromadb_path).mkdir(parents=True, exist_ok=True)
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


# Global settings instance
settings = Settings()
settings.ensure_data_directories()
