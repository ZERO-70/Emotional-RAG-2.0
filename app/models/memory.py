"""Internal data models for memory, emotion, and retrieval."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class EmotionalState(BaseModel):
    """Detected emotional state of a message."""

    emotion: str = "neutral"
    confidence: float = 0.5
    importance_score: float = 0.5


class RAGResult(BaseModel):
    """A single semantic-retrieval result."""

    text: str
    source: str = "unknown"
    relevance_score: float = 0.0
    emotional_boost: Optional[float] = None


class ContextBuildResult(BaseModel):
    """Result of assembling the token-budgeted prompt context."""

    system_prompt: str = ""
    rag_context: str = ""
    conversation_history: List[Dict[str, Any]] = Field(default_factory=list)
    total_tokens: int = 0
    token_breakdown: Dict[str, int] = Field(default_factory=dict)


class StoredMessage(BaseModel):
    """A message persisted in the per-session SQLite store."""

    model_config = ConfigDict(extra="allow")

    id: Optional[int] = None
    chat_id: str
    role: str
    content: str
    emotional_state: Optional[str] = None
    importance_score: float = 0.5
    timestamp: Optional[datetime] = None


class PersonaData(BaseModel):
    """Persona/character card associated with a chat session."""

    model_config = ConfigDict(extra="allow")

    chat_id: str
    persona_text: str
    updated_at: Optional[datetime] = None


class ConversationSummary(BaseModel):
    """A rolling summary of a range of conversation messages."""

    model_config = ConfigDict(extra="allow")

    id: Optional[int] = None
    chat_id: str
    summary_text: str
    message_range: Optional[str] = None
    created_at: Optional[datetime] = None
