from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class Chunk:
    """Represents a document chunk produced by any chunking strategy."""

    content: str
    start_pos: int
    end_pos: int
    chunk_id: str
    source_file: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def token_count(self) -> int:
        """Approximate token count stored in metadata (or 0)."""
        return self.metadata.get("token_count", 0)

    @property
    def enriched_content(self) -> str:
        """Context-enriched embedding text, falls back to raw content."""
        return self.metadata.get("enriched_content", self.content)

    @property
    def level(self) -> str:
        """Hierarchy level: 'parent', 'child', or '' for flat strategies."""
        return self.metadata.get("level", "")

    @property
    def parent_chunk_id(self) -> str:
        """Parent chunk ID for hierarchical child chunks (empty string if none)."""
        return self.metadata.get("parent_chunk_id", "")


from .strategies import (
    # Original (fixed)
    FixedSizeChunking,
    SentenceChunking,
    ParagraphChunking,
    MarkdownChunking,
    SemanticChunking,
    RecursiveChunking,
    AdaptiveChunking,
    AgenticChunking,
    CodeChunking,
    # New
    PropositionChunking,
    HierarchicalChunking,
    ContextEnrichedChunking,
    # Helpers (useful for custom strategies)
    ChunkingStrategy,
    _split_sentences,
    _split_paragraphs,
    _line_offsets,
    _make_chunk,
    _approx_tokens,
)
from .manager import ChunkingManager

__all__ = [
    "Chunk",
    # strategies
    "FixedSizeChunking",
    "SentenceChunking",
    "ParagraphChunking",
    "MarkdownChunking",
    "SemanticChunking",
    "RecursiveChunking",
    "AdaptiveChunking",
    "AgenticChunking",
    "CodeChunking",
    "PropositionChunking",
    "HierarchicalChunking",
    "ContextEnrichedChunking",
    # base + helpers
    "ChunkingStrategy",
    "_split_sentences",
    "_split_paragraphs",
    "_line_offsets",
    "_make_chunk",
    "_approx_tokens",
    # manager
    "ChunkingManager",
]
