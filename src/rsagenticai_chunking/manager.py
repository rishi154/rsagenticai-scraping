"""
ChunkingManager — coordinates strategies and provides convenience helpers.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from .strategies import (
    AdaptiveChunking,
    AgenticChunking,
    ChunkingStrategy,
    CodeChunking,
    ContextEnrichedChunking,
    FixedSizeChunking,
    HierarchicalChunking,
    MarkdownChunking,
    ParagraphChunking,
    PropositionChunking,
    RecursiveChunking,
    SemanticChunking,
    SentenceChunking,
)

try:
    from . import Chunk
except ImportError:
    from __init__ import Chunk  # type: ignore


class ChunkingManager:
    """
    Registry + factory for chunking strategies.

    Quick start
    -----------
    >>> mgr = ChunkingManager()
    >>> chunks = mgr.chunk_text(my_text, {"method": "semantic"})
    >>> print(mgr.analyze(chunks))

    Recommend a strategy automatically
    ------------------------------------
    >>> strategy_name = mgr.recommend_strategy(my_text)
    >>> chunks = mgr.chunk_text(my_text, {"method": strategy_name})
    """

    def __init__(self) -> None:
        self._strategies: Dict[str, ChunkingStrategy] = {}
        self._register_defaults()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def _register_defaults(self) -> None:
        defaults = {
            "fixed_size": FixedSizeChunking(),
            "sentence": SentenceChunking(),
            "paragraph": ParagraphChunking(),
            "markdown": MarkdownChunking(),
            "semantic": SemanticChunking(),
            "recursive": RecursiveChunking(),
            "adaptive": AdaptiveChunking(),
            "agentic": AgenticChunking(),
            "code": CodeChunking(),
            "proposition": PropositionChunking(),
            "hierarchical": HierarchicalChunking(),
            "context_enriched": ContextEnrichedChunking(),
        }
        for name, strategy in defaults.items():
            self._strategies[name] = strategy

    def register_strategy(self, name: str, strategy: ChunkingStrategy) -> None:
        """Register a custom or override strategy."""
        self._strategies[name] = strategy

    def get_strategy(self, name: str) -> Optional[ChunkingStrategy]:
        return self._strategies.get(name)

    def available_strategies(self) -> List[str]:
        return list(self._strategies.keys())

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    def chunk_text(
        self,
        text: str,
        strategy_config: Dict[str, Any],
        source_file: str = "",
    ) -> List[Chunk]:
        """
        Chunk text using the strategy specified in strategy_config["method"].
        All other keys in strategy_config are forwarded as constructor kwargs.
        """
        name = strategy_config.get("method", "fixed_size")
        if name not in self._strategies:
            raise ValueError(
                f"Unknown strategy {name!r}. Available: {self.available_strategies()}"
            )
        strategy = self._instantiate(name, strategy_config)
        return strategy.chunk_text(text, source_file)

    def _instantiate(self, name: str, cfg: Dict[str, Any]) -> ChunkingStrategy:
        """Create a fresh strategy instance from a config dict."""
        if name == "fixed_size":
            return FixedSizeChunking(
                chunk_size=cfg.get("chunk_size", 1000),
                overlap=cfg.get("overlap", 100),
                unit=cfg.get("unit", "chars"),
            )
        if name == "sentence":
            return SentenceChunking(
                max_sentences=cfg.get("max_sentences", 5),
                overlap_sentences=cfg.get("overlap_sentences", 1),
            )
        if name == "paragraph":
            return ParagraphChunking(
                max_paragraphs=cfg.get("max_paragraphs", 3),
                overlap_paragraphs=cfg.get("overlap_paragraphs", 0),
            )
        if name == "markdown":
            return MarkdownChunking(
                max_size=cfg.get("max_size", 2000),
                header_levels=cfg.get("header_levels", [1, 2, 3]),
            )
        if name == "semantic":
            return SemanticChunking(
                max_chunk_size=cfg.get("max_chunk_size", 2000),
                model_name=cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                breakpoint_percentile=cfg.get("breakpoint_percentile", 95),
            )
        if name == "recursive":
            return RecursiveChunking(
                strategies=cfg.get("strategies"),
                max_chunk_size=cfg.get("max_chunk_size", 2000),
            )
        if name == "adaptive":
            return AdaptiveChunking(
                base_chunk_size=cfg.get("base_chunk_size", 1000),
                density_factor=cfg.get("density_factor", 0.4),
            )
        if name == "agentic":
            return AgenticChunking(
                llm=cfg.get("llm"),
                max_chunk_size=cfg.get("max_chunk_size", 2000),
                analysis_prompt=cfg.get("analysis_prompt"),
            )
        if name == "code":
            return CodeChunking(
                language=cfg.get("language", "python"),
                max_chunk_size=cfg.get("max_chunk_size", 2000),
            )
        if name == "proposition":
            return PropositionChunking(
                llm=cfg.get("llm"),
                window_size=cfg.get("window_size", 2000),
            )
        if name == "hierarchical":
            return HierarchicalChunking(
                parent_chunk_size=cfg.get("parent_chunk_size", 2000),
                child_chunk_size=cfg.get("child_chunk_size", 400),
                child_overlap=cfg.get("child_overlap", 40),
            )
        if name == "context_enriched":
            inner_cfg = cfg.get("inner", {"method": "markdown"})
            inner = self._instantiate(inner_cfg.get("method", "markdown"), inner_cfg)
            return ContextEnrichedChunking(
                inner_strategy=inner,
                document_title=cfg.get("document_title", ""),
            )
        # Custom registered strategy — return singleton (no config forwarding)
        return self._strategies[name]

    # ------------------------------------------------------------------
    # Strategy recommendation
    # ------------------------------------------------------------------

    def recommend_strategy(self, text: str) -> str:
        """
        Heuristically recommend the best strategy for a given text.

        Rules (in priority order):
        1. Markdown headers present       → "markdown"
        2. Python/JS top-level def/class  → "code"
        3. Well-paragraphed prose         → "paragraph"
        4. Long text (> 5 000 chars)      → "recursive"
        5. Default                        → "sentence"
        """
        import re as _re

        if not text.strip():
            return "fixed_size"

        if _re.search(r"^#{1,6}\s+\S", text, _re.MULTILINE):
            return "markdown"

        has_python = bool(_re.search(r"^(?:def|class|async\s+def)\s+\w+", text, _re.MULTILINE))
        has_js = bool(_re.search(
            r"^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s+)?\()",
            text, _re.MULTILINE,
        ))
        if has_python or has_js:
            return "code"

        blank_line_ratio = text.count("\n\n") / max(text.count("\n"), 1)
        if blank_line_ratio > 0.15:
            return "paragraph"

        if len(text) > 5000:
            return "recursive"

        return "sentence"

    # ------------------------------------------------------------------
    # Post-processing helpers
    # ------------------------------------------------------------------

    def deduplicate(self, chunks: List[Chunk], threshold: float = 1.0) -> List[Chunk]:
        """
        Remove duplicate or near-duplicate chunks.

        threshold=1.0 (default) removes exact duplicates only.
        threshold<1.0 requires numpy + scikit-learn for cosine deduplication.

        Returns a new list; original list is not mutated.
        """
        if threshold == 1.0:
            seen: set = set()
            unique: List[Chunk] = []
            for c in chunks:
                h = hashlib.md5(c.content.encode()).hexdigest()
                if h not in seen:
                    seen.add(h)
                    unique.append(c)
            return unique

        # Approximate deduplication via TF-IDF cosine similarity
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            return self.deduplicate(chunks, threshold=1.0)

        texts = [c.content for c in chunks]
        tfidf = TfidfVectorizer().fit_transform(texts)
        keep = [True] * len(chunks)
        matrix = (tfidf * tfidf.T).toarray()
        for i in range(len(chunks)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(chunks)):
                if keep[j] and matrix[i, j] >= threshold:
                    keep[j] = False
        return [c for c, k in zip(chunks, keep) if k]

    def analyze(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """Return statistics about a list of chunks."""
        if not chunks:
            return {}
        sizes = [len(c.content) for c in chunks]
        tokens = [c.metadata.get("token_count", 0) for c in chunks]
        strategies = list({c.metadata.get("strategy", "unknown") for c in chunks})
        return {
            "total_chunks": len(chunks),
            "avg_chars": round(sum(sizes) / len(sizes)),
            "min_chars": min(sizes),
            "max_chars": max(sizes),
            "avg_tokens": round(sum(tokens) / len(tokens)) if any(tokens) else None,
            "total_chars": sum(sizes),
            "strategies_used": strategies,
        }
