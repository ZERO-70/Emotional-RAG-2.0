"""OpenAI-compatible chat models used by the API routes and LLM provider clients.

These schemas mirror the OpenAI Chat Completions API so SillyTavern (and any
OpenAI-compatible client) can talk to this backend unchanged.
"""

import time
import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    """A single chat message."""

    role: str
    content: str = ""
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    """Incoming OpenAI-compatible chat completion request.

    Extra fields are allowed because SillyTavern sends many optional sampler
    parameters (frequency_penalty, presence_penalty, stop, etc.) that we do not
    need to model explicitly but must not reject.
    """

    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: List[Message] = Field(default_factory=list)
    user: Optional[str] = None
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    # Set by the voice-call service. The knowledge base is an archive of old
    # chat exports; searching and reranking it costs ~0.6s and rarely changes
    # what a character says out loud, so a live call asks to skip it. Text
    # chats leave this false and behave exactly as before.
    fast: bool = False


class UsageInfo(BaseModel):
    """Token usage accounting for a completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """A single completion choice in a non-streaming response."""

    index: int = 0
    message: Message
    finish_reason: Optional[str] = "stop"


class ChatCompletionResponse(BaseModel):
    """Non-streaming OpenAI-compatible chat completion response."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


class ChatCompletionChunk(BaseModel):
    """A single streaming chunk (SSE `data:` payload) for a completion.

    `choices` holds raw delta dicts (e.g. {"index": 0, "delta": {"content": ...},
    "finish_reason": None}) exactly as the provider clients build them.
    """

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[Dict[str, Any]]


class ModelInfo(BaseModel):
    """Metadata for a single available model."""

    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "openrouter"


class ModelListResponse(BaseModel):
    """OpenAI-compatible model list response."""

    object: str = "list"
    data: List[ModelInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check payload returned by GET /health."""

    status: str
    database: bool = False
    memory_sessions: int = 0
    llm_provider: Optional[str] = None
    gemini_api: bool = False
    mancer_api: bool = False
    openrouter_api: bool = False
