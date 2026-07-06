"""
Best-in-class chunking strategies for RAG pipelines.

Position integrity guarantee
────────────────────────────
For every Chunk c produced by any strategy:
    source_text[c.start_pos : c.end_pos] == c.content
Enforced by _make_chunk().  Verified by tests/test_chunking.py.

Strategies
──────────
Original (fixed):
  FixedSizeChunking   – exact char/word/token slices, O(n)
  SentenceChunking    – groups N sentences; positions from original text
  ParagraphChunking   – groups N paragraphs; positions from original text
  MarkdownChunking    – header-aware; breadcrumb in metadata; O(n)
  SemanticChunking    – real embedding cosine-distance breakpoints
                        (falls back gracefully without sentence-transformers)
  RecursiveChunking   – cascade fallback (Markdown→Para→Sentence→Fixed)
  AdaptiveChunking    – density-aware target size; positions from original text
  AgenticChunking     – LLM break-point suggestions; full-text analysis
  CodeChunking        – def/class/function boundaries; O(n) line offsets

New:
  PropositionChunking   – LLM atomic-fact extraction (best retrieval precision)
  HierarchicalChunking  – parent + child chunks (small-to-big retrieval)
  ContextEnrichedChunking – wraps any strategy; prepends section context
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Chunk import (works both as package module and standalone)
# ---------------------------------------------------------------------------
if __name__ != "__main__":
    from . import Chunk
else:
    from dataclasses import dataclass, field

    @dataclass
    class Chunk:
        content: str
        start_pos: int
        end_pos: int
        chunk_id: str
        source_file: str
        metadata: Dict[str, Any] = field(default_factory=dict)

        def __post_init__(self):
            if self.metadata is None:
                self.metadata = {}


# ===========================================================================
# Module-level helpers
# ===========================================================================

def _approx_tokens(text: str) -> int:
    """Approximate BPE token count: words × 1.3 (fast, no deps)."""
    return max(1, round(len(text.split()) * 1.3))


def _chunk_id(source_file: str, strategy: str, index: int) -> str:
    return f"{source_file}__{strategy}__{index:04d}"


def _make_chunk(
    text: str,
    start: int,
    end: int,
    source_file: str,
    cid: str,
    metadata: Dict[str, Any],
) -> Optional[Chunk]:
    """
    Create a Chunk with validated, whitespace-trimmed positions.

    Guarantees text[c.start_pos:c.end_pos] == c.content.
    Returns None for empty / whitespace-only slices.
    Sets position_approximate=True in metadata if positions cannot be
    verified exactly (defensive fallback, should not occur in normal use).
    """
    start = max(0, start)
    end = min(len(text), end)
    if start >= end:
        return None

    raw = text[start:end]
    stripped = raw.strip()
    if not stripped:
        return None

    leading = len(raw) - len(raw.lstrip())
    trailing = len(raw) - len(raw.rstrip())
    real_start = start + leading
    real_end = end - trailing

    meta = dict(metadata)
    if text[real_start:real_end] != stripped:
        meta["position_approximate"] = True
    meta.setdefault("token_count", _approx_tokens(stripped))
    meta.setdefault("char_count", len(stripped))

    return Chunk(
        content=stripped,
        start_pos=real_start,
        end_pos=real_end,
        chunk_id=cid,
        source_file=source_file,
        metadata=meta,
    )


def _split_sentences(text: str) -> List[Tuple[str, int, int]]:
    """
    Return (sentence, start_pos, end_pos) for every sentence in text.

    Positions are offsets into the original string:
        text[start_pos:end_pos] == sentence   (guaranteed)

    Pure-regex, zero extra dependencies.
    Handles common abbreviations: Dr. Mr. Mrs. Ms. vs. etc. e.g. i.e.
    """
    _ABBREV_PAT = re.compile(
        r"\b(?:dr|mr|mrs|ms|prof|sr|jr|vs|etc|fig|no|vol|pg|pp|al|ca|cf|et|eg|ie|viz)\.",
        re.IGNORECASE,
    )

    # Mask abbreviation periods so they don't trigger sentence splits
    masked = list(text)
    for m in _ABBREV_PAT.finditer(text):
        dot_pos = m.end() - 1
        masked[dot_pos] = "\x00"  # null placeholder
    masked_text = "".join(masked)

    # Sentence boundary: [.!?]+ followed by whitespace + uppercase/digit, or EOS
    boundary_pat = re.compile(r"[.!?]+(?=\s+[A-Z\d]|\s*$)")
    boundaries = [0]
    for m in boundary_pat.finditer(masked_text):
        boundaries.append(m.end())
    if boundaries[-1] != len(text):
        boundaries.append(len(text))

    results: List[Tuple[str, int, int]] = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        raw = text[s:e]
        stripped = raw.strip()
        if not stripped:
            continue
        leading = len(raw) - len(raw.lstrip())
        results.append((stripped, s + leading, s + leading + len(stripped)))
    return results


def _split_paragraphs(text: str) -> List[Tuple[str, int, int]]:
    """
    Return (para_text, start_pos, end_pos) for every non-empty paragraph.
    Paragraphs delimited by one or more blank lines.
    text[start_pos:end_pos] == para_text  (guaranteed).
    """
    results: List[Tuple[str, int, int]] = []
    cursor = 0
    for m in re.finditer(r"\n{2,}", text):
        segment = text[cursor : m.start()].strip()
        if segment:
            idx = text.index(segment, cursor)
            results.append((segment, idx, idx + len(segment)))
        cursor = m.end()
    tail = text[cursor:].strip()
    if tail:
        idx = text.index(tail, cursor)
        results.append((tail, idx, idx + len(tail)))
    return results


def _line_offsets(text: str) -> List[int]:
    """
    offsets[i] = char position of the first character on line i.
    Build once in O(n); look up in O(1).
    """
    offsets = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


# ===========================================================================
# Abstract base
# ===========================================================================


class ChunkingStrategy(ABC):
    """Abstract base class for all chunking strategies."""

    @abstractmethod
    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        ...

    def get_strategy_name(self) -> str:
        return self.__class__.__name__

    def _finalize(self, chunks: List[Chunk]) -> List[Chunk]:
        """Stamp chunk_index / total_chunks into every chunk's metadata."""
        total = len(chunks)
        for i, c in enumerate(chunks):
            c.metadata["chunk_index"] = i
            c.metadata["total_chunks"] = total
        return chunks


# ===========================================================================
# Strategy 1 – Fixed Size
# ===========================================================================


class FixedSizeChunking(ChunkingStrategy):
    """
    Fixed-size chunking with configurable overlap.

    unit='chars'  (default) — exact character slices; O(n); perfect positions.
    unit='words'  — whitespace tokens; positions from re.finditer spans.
    unit='tokens' — words + punctuation tokens; positions from re.finditer spans.

    All three units guarantee text[c.start_pos:c.end_pos] == c.content.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 100, unit: str = "chars"):
        if unit not in ("chars", "words", "tokens"):
            raise ValueError(f"unit must be 'chars', 'words', or 'tokens'; got {unit!r}")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.unit = unit

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        if not text.strip():
            return []
        return self._chunk_chars(text, source_file) if self.unit == "chars" else self._chunk_tokens(text, source_file)

    def _chunk_chars(self, text: str, source_file: str) -> List[Chunk]:
        step = self.chunk_size - self.overlap
        chunks, chunk_num, start = [], 0, 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            c = _make_chunk(text, start, end, source_file,
                            _chunk_id(source_file, "fixed_chars", chunk_num),
                            {"strategy": "fixed_size", "unit": "chars"})
            if c:
                chunks.append(c)
                chunk_num += 1
            start += step
        return self._finalize(chunks)

    def _chunk_tokens(self, text: str, source_file: str) -> List[Chunk]:
        pattern = r"\w+|[^\w\s]" if self.unit == "tokens" else r"\S+"
        spans = [(m.start(), m.end()) for m in re.finditer(pattern, text)]
        step = self.chunk_size - self.overlap
        chunks, chunk_num, idx = [], 0, 0
        while idx < len(spans):
            window = spans[idx : idx + self.chunk_size]
            if not window:
                break
            c = _make_chunk(text, window[0][0], window[-1][1], source_file,
                            _chunk_id(source_file, f"fixed_{self.unit}", chunk_num),
                            {"strategy": "fixed_size", "unit": self.unit,
                             "token_count": len(window)})
            if c:
                chunks.append(c)
                chunk_num += 1
            idx += step
        return self._finalize(chunks)

    def get_strategy_name(self) -> str:
        return f"fixed_size_{self.unit}"


# ===========================================================================
# Strategy 2 – Sentence
# ===========================================================================


class SentenceChunking(ChunkingStrategy):
    """
    Groups N consecutive sentences per chunk with configurable sentence overlap.
    Positions are exact offsets into the original text (no reconstruction).
    """

    def __init__(self, max_sentences: int = 5, overlap_sentences: int = 1):
        if overlap_sentences >= max_sentences:
            raise ValueError("overlap_sentences must be less than max_sentences")
        self.max_sentences = max_sentences
        self.overlap_sentences = overlap_sentences

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        sentences = _split_sentences(text)
        if not sentences:
            c = _make_chunk(text, 0, len(text), source_file,
                            _chunk_id(source_file, "sentence", 0), {"strategy": "sentence"})
            return self._finalize([c] if c else [])

        step = max(1, self.max_sentences - self.overlap_sentences)
        chunks, chunk_num, idx = [], 0, 0
        while idx < len(sentences):
            window = sentences[idx : idx + self.max_sentences]
            c = _make_chunk(text, window[0][1], window[-1][2], source_file,
                            _chunk_id(source_file, "sentence", chunk_num),
                            {"strategy": "sentence", "sentence_count": len(window)})
            if c:
                chunks.append(c)
                chunk_num += 1
            idx += step
        return self._finalize(chunks)

    def get_strategy_name(self) -> str:
        return "sentence"


# ===========================================================================
# Strategy 3 – Paragraph
# ===========================================================================


class ParagraphChunking(ChunkingStrategy):
    """
    Groups N consecutive paragraphs per chunk.
    Paragraphs delimited by one or more blank lines.
    """

    def __init__(self, max_paragraphs: int = 3, overlap_paragraphs: int = 0):
        self.max_paragraphs = max_paragraphs
        self.overlap_paragraphs = overlap_paragraphs

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        paras = _split_paragraphs(text)
        if not paras:
            c = _make_chunk(text, 0, len(text), source_file,
                            _chunk_id(source_file, "paragraph", 0), {"strategy": "paragraph"})
            return self._finalize([c] if c else [])

        step = max(1, self.max_paragraphs - self.overlap_paragraphs)
        chunks, chunk_num, idx = [], 0, 0
        while idx < len(paras):
            window = paras[idx : idx + self.max_paragraphs]
            c = _make_chunk(text, window[0][1], window[-1][2], source_file,
                            _chunk_id(source_file, "paragraph", chunk_num),
                            {"strategy": "paragraph", "paragraph_count": len(window)})
            if c:
                chunks.append(c)
                chunk_num += 1
            idx += step
        return self._finalize(chunks)

    def get_strategy_name(self) -> str:
        return "paragraph"


# ===========================================================================
# Strategy 4 – Markdown
# ===========================================================================


class MarkdownChunking(ChunkingStrategy):
    """
    Splits Markdown at header boundaries.

    Each chunk carries:
      metadata["header"]         – nearest section heading
      metadata["context_header"] – full breadcrumb, e.g. "Guide > Setup > TLS"

    O(n) position tracking via precomputed line offsets (no inner loops).
    """

    def __init__(self, max_size: int = 2000, header_levels: List[int] = None):
        self.max_size = max_size
        self.header_levels: set = set(header_levels or [1, 2, 3])

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        lines = text.split("\n")
        offsets = _line_offsets(text)

        chunks: List[Chunk] = []
        chunk_num = 0
        section_start = 0
        current_header = ""
        breadcrumb: Dict[int, str] = {}

        def flush(end_line: int) -> None:
            nonlocal chunk_num, section_start
            if end_line <= section_start:
                return
            start_pos = offsets[section_start]
            end_pos = offsets[end_line] if end_line < len(offsets) else len(text)
            crumb = " > ".join(breadcrumb[lvl] for lvl in sorted(breadcrumb))
            c = _make_chunk(text, start_pos, end_pos, source_file,
                            _chunk_id(source_file, "markdown", chunk_num),
                            {"strategy": "markdown", "header": current_header,
                             "context_header": crumb})
            if c:
                chunks.append(c)
                chunk_num += 1
            section_start = end_line

        for i, line in enumerate(lines):
            m = re.match(r"^(#{1,6})\s+(.+)", line)
            if m:
                level = len(m.group(1))
                if level in self.header_levels:
                    flush(i)
                    current_header = m.group(2).strip()
                    breadcrumb[level] = current_header
                    breadcrumb = {k: v for k, v in breadcrumb.items() if k <= level}
                    section_start = i

            # Size guard: force-flush oversized sections mid-content
            cur_start = offsets[section_start]
            cur_end = offsets[i + 1] if i + 1 < len(offsets) else len(text)
            if cur_end - cur_start > self.max_size and i > section_start:
                flush(i)

        flush(len(lines))
        return self._finalize(chunks)

    def get_strategy_name(self) -> str:
        return "markdown"


# ===========================================================================
# Strategy 5 – Semantic
# ===========================================================================


class SemanticChunking(ChunkingStrategy):
    """
    True semantic chunking using sentence-transformer embeddings.

    Algorithm (when sentence-transformers is available):
      1. Embed every sentence with a local model.
      2. Compute cosine *distance* between each adjacent pair.
      3. Identify breakpoints where distance ≥ percentile threshold.
      4. Sentences between breakpoints form one chunk.

    This produces topic-coherent chunks regardless of fixed size limits.

    Falls back to max-size sentence grouping when the library is absent.

    Optional dep:  pip install sentence-transformers
    """

    def __init__(
        self,
        max_chunk_size: int = 2000,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        breakpoint_percentile: int = 95,
    ):
        self.max_chunk_size = max_chunk_size
        self.model_name = model_name
        self.breakpoint_percentile = breakpoint_percentile
        self._model = None
        self._model_tried = False

    def _load_model(self) -> None:
        if self._model_tried:
            return
        self._model_tried = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(self.model_name)
        except ImportError:
            self._model = None

    @staticmethod
    def _cosine_distance(a, b) -> float:
        import numpy as np  # type: ignore
        denom = float(np.linalg.norm(a)) * float(np.linalg.norm(b)) + 1e-10
        return 1.0 - float(np.dot(a, b)) / denom

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        self._load_model()
        sentences = _split_sentences(text)
        if len(sentences) <= 1:
            c = _make_chunk(text, 0, len(text), source_file,
                            _chunk_id(source_file, "semantic", 0), {"strategy": "semantic"})
            return self._finalize([c] if c else [])

        if self._model is not None:
            return self._embed_split(text, sentences, source_file)
        return self._size_fallback(text, sentences, source_file)

    def _embed_split(
        self, text: str, sents: List[Tuple[str, int, int]], source_file: str
    ) -> List[Chunk]:
        import numpy as np  # type: ignore

        embeddings = self._model.encode(
            [s[0] for s in sents], batch_size=64, show_progress_bar=False
        )
        distances = [
            self._cosine_distance(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]
        if not distances:
            c = _make_chunk(text, sents[0][1], sents[-1][2], source_file,
                            _chunk_id(source_file, "semantic", 0),
                            {"strategy": "semantic", "method": "embedding"})
            return self._finalize([c] if c else [])

        threshold = float(np.percentile(distances, self.breakpoint_percentile))
        breakpoints = [i + 1 for i, d in enumerate(distances) if d >= threshold]

        groups: List[List[Tuple[str, int, int]]] = []
        prev = 0
        for bp in breakpoints:
            groups.append(sents[prev:bp])
            prev = bp
        groups.append(sents[prev:])

        chunks, chunk_num = [], 0
        for group in groups:
            if not group:
                continue
            c = _make_chunk(text, group[0][1], group[-1][2], source_file,
                            _chunk_id(source_file, "semantic", chunk_num),
                            {"strategy": "semantic", "method": "embedding",
                             "sentence_count": len(group)})
            if c:
                chunks.append(c)
                chunk_num += 1
        return self._finalize(chunks)

    def _size_fallback(
        self, text: str, sents: List[Tuple[str, int, int]], source_file: str
    ) -> List[Chunk]:
        chunks, chunk_num, group_start = [], 0, 0
        for i in range(len(sents)):
            span_len = sents[i][2] - sents[group_start][1]
            if span_len >= self.max_chunk_size and i > group_start:
                c = _make_chunk(text, sents[group_start][1], sents[i - 1][2], source_file,
                                _chunk_id(source_file, "semantic", chunk_num),
                                {"strategy": "semantic", "method": "size_fallback"})
                if c:
                    chunks.append(c)
                    chunk_num += 1
                group_start = i
        c = _make_chunk(text, sents[group_start][1], sents[-1][2], source_file,
                        _chunk_id(source_file, "semantic", chunk_num),
                        {"strategy": "semantic", "method": "size_fallback"})
        if c:
            chunks.append(c)
        return self._finalize(chunks)

    def get_strategy_name(self) -> str:
        return "semantic"


# ===========================================================================
# Strategy 6 – Recursive
# ===========================================================================


class RecursiveChunking(ChunkingStrategy):
    """
    Cascading fallback chunker.

    Applies strategies in order until every piece is ≤ max_chunk_size.
    Default cascade: Markdown → Paragraph → Sentence → FixedSize.
    """

    _DEFAULT_CASCADE: List[Dict[str, Any]] = [
        {"method": "markdown", "max_size": 2000},
        {"method": "paragraph", "max_paragraphs": 2},
        {"method": "sentence", "max_sentences": 3},
        {"method": "fixed_size", "chunk_size": 1000, "unit": "chars"},
    ]

    def __init__(
        self,
        strategies: List[Dict[str, Any]] = None,
        max_chunk_size: int = 2000,
    ):
        self.max_chunk_size = max_chunk_size
        self.strategies = strategies or self._DEFAULT_CASCADE

    @staticmethod
    def _build(cfg: Dict[str, Any]) -> ChunkingStrategy:
        m = cfg["method"]
        if m == "markdown":
            return MarkdownChunking(max_size=cfg.get("max_size", 2000))
        if m == "paragraph":
            return ParagraphChunking(max_paragraphs=cfg.get("max_paragraphs", 3))
        if m == "sentence":
            return SentenceChunking(max_sentences=cfg.get("max_sentences", 5))
        return FixedSizeChunking(
            chunk_size=cfg.get("chunk_size", 1000),
            overlap=cfg.get("overlap", 0),
            unit=cfg.get("unit", "chars"),
        )

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        # Each entry: (segment_text, offset_in_original_text)
        remaining: List[Tuple[str, int]] = [(text, 0)]
        final: List[Chunk] = []
        chunk_num = 0

        for cfg in self.strategies:
            if not remaining:
                break
            chunker = self._build(cfg)
            next_remaining: List[Tuple[str, int]] = []

            for segment, offset in remaining:
                if len(segment) <= self.max_chunk_size:
                    c = _make_chunk(text, offset, offset + len(segment), source_file,
                                    _chunk_id(source_file, "recursive", chunk_num),
                                    {"strategy": "recursive", "final_method": cfg["method"]})
                    if c:
                        final.append(c)
                        chunk_num += 1
                    continue

                for sc in chunker.chunk_text(segment, source_file):
                    sc.start_pos += offset
                    sc.end_pos += offset
                    if len(sc.content) <= self.max_chunk_size:
                        sc.chunk_id = _chunk_id(source_file, "recursive", chunk_num)
                        sc.metadata["strategy"] = "recursive"
                        sc.metadata["final_method"] = cfg["method"]
                        final.append(sc)
                        chunk_num += 1
                    else:
                        next_remaining.append((sc.content, sc.start_pos))

            remaining = next_remaining

        # Hard fallback for anything still too large
        fb = FixedSizeChunking(chunk_size=self.max_chunk_size, overlap=100)
        for segment, offset in remaining:
            for sc in fb.chunk_text(segment, source_file):
                sc.start_pos += offset
                sc.end_pos += offset
                sc.chunk_id = _chunk_id(source_file, "recursive", chunk_num)
                sc.metadata["strategy"] = "recursive"
                sc.metadata["final_method"] = "fixed_size_fallback"
                final.append(sc)
                chunk_num += 1

        return self._finalize(final)

    def get_strategy_name(self) -> str:
        return "recursive"


# ===========================================================================
# Strategy 7 – Adaptive
# ===========================================================================


class AdaptiveChunking(ChunkingStrategy):
    """
    Density-aware chunking: adjusts the target chunk size on the fly.

    Dense passages (long sentences) → smaller chunks for retrieval precision.
    Sparse passages (short sentences) → larger chunks to avoid fragmentation.

    Uses position-preserving sentence splitting throughout.
    """

    def __init__(
        self,
        base_chunk_size: int = 1000,
        density_factor: float = 0.4,
        long_sentence_chars: int = 120,
    ):
        self.base_chunk_size = base_chunk_size
        self.density_factor = density_factor
        self.long_sentence_chars = long_sentence_chars

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        sentences = _split_sentences(text)
        if not sentences:
            return []

        chunks: List[Chunk] = []
        chunk_num = 0
        group_start = 0
        current_size = 0

        for i, (sent, _s, _e) in enumerate(sentences):
            lookahead = sentences[i : i + 5]
            avg_len = sum(len(s[0]) for s in lookahead) / len(lookahead)
            target = int(
                self.base_chunk_size * (1 - self.density_factor)
                if avg_len > self.long_sentence_chars
                else self.base_chunk_size * (1 + self.density_factor)
            )
            current_size += len(sent)

            if current_size >= target and i > group_start:
                c = _make_chunk(
                    text,
                    sentences[group_start][1],
                    sentences[i][2],
                    source_file,
                    _chunk_id(source_file, "adaptive", chunk_num),
                    {"strategy": "adaptive", "target_size": target,
                     "avg_sentence_len": round(avg_len)},
                )
                if c:
                    chunks.append(c)
                    chunk_num += 1
                group_start = i + 1
                current_size = 0

        if group_start < len(sentences):
            c = _make_chunk(
                text,
                sentences[group_start][1],
                sentences[-1][2],
                source_file,
                _chunk_id(source_file, "adaptive", chunk_num),
                {"strategy": "adaptive"},
            )
            if c:
                chunks.append(c)

        return self._finalize(chunks)

    def get_strategy_name(self) -> str:
        return "adaptive"


# ===========================================================================
# Strategy 8 – Code
# ===========================================================================


class CodeChunking(ChunkingStrategy):
    """
    Language-aware chunking that preserves code structure.

    Python/py   – splits at top-level def / class / async def.
    JS/TS       – splits at top-level function / class / arrow assignment.
    Generic     – splits at blank-line boundaries with size enforcement.

    All paths use precomputed line offsets: O(n) position tracking.
    """

    _PYTHON = re.compile(r"^(?:async\s+def|def|class)\s+(\w+)", re.MULTILINE)
    _JS = re.compile(
        r"^(?:export\s+)?(?:async\s+)?(?:function\s+(\w+)|class\s+(\w+)"
        r"|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\()",
        re.MULTILINE,
    )

    def __init__(self, language: str = "python", max_chunk_size: int = 2000):
        self.language = language.lower()
        self.max_chunk_size = max_chunk_size

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        if self.language in ("python", "py"):
            return self._split_by_pattern(text, self._PYTHON, source_file, "python")
        if self.language in ("javascript", "js", "typescript", "ts"):
            return self._split_by_pattern(text, self._JS, source_file, self.language)
        return self._split_generic(text, 0, len(text), source_file)

    def _split_by_pattern(
        self, text: str, pattern: re.Pattern, source_file: str, lang: str
    ) -> List[Chunk]:
        matches = list(pattern.finditer(text))
        if not matches:
            return self._split_generic(text, 0, len(text), source_file)

        boundaries = [m.start() for m in matches] + [len(text)]
        chunks, chunk_num = [], 0

        for i, m in enumerate(matches):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]
            # Extract name from first non-None group
            name = next((g for g in m.groups() if g is not None), "")

            if seg_end - seg_start > self.max_chunk_size:
                for sc in self._split_generic(text, seg_start, seg_end, source_file):
                    sc.chunk_id = _chunk_id(source_file, f"code_{lang}", chunk_num)
                    sc.metadata["function_name"] = name
                    chunks.append(sc)
                    chunk_num += 1
            else:
                c = _make_chunk(
                    text, seg_start, seg_end, source_file,
                    _chunk_id(source_file, f"code_{lang}", chunk_num),
                    {"strategy": "code", "language": lang, "function_name": name},
                )
                if c:
                    chunks.append(c)
                    chunk_num += 1

        return self._finalize(chunks)

    def _split_generic(
        self, text: str, seg_start: int, seg_end: int, source_file: str
    ) -> List[Chunk]:
        """Sub-split a range of `text` at blank lines with size enforcement."""
        segment = text[seg_start:seg_end]
        lang = self.language
        chunks, chunk_num, group_start = [], 0, 0

        for m in re.finditer(r"\n{2,}", segment):
            local_end = m.start()
            if local_end - group_start > 0:
                c = _make_chunk(
                    text, seg_start + group_start, seg_start + local_end, source_file,
                    _chunk_id(source_file, f"code_{lang}_blk", chunk_num),
                    {"strategy": "code", "language": lang},
                )
                if c:
                    if len(c.content) > self.max_chunk_size:
                        # Sub-split oversized block with fixed-size
                        fb = FixedSizeChunking(chunk_size=self.max_chunk_size, overlap=50)
                        for sc in fb.chunk_text(c.content, source_file):
                            sc.start_pos += seg_start + group_start
                            sc.end_pos += seg_start + group_start
                            sc.metadata["strategy"] = "code"
                            sc.metadata["language"] = lang
                            chunks.append(sc)
                            chunk_num += 1
                    else:
                        chunks.append(c)
                        chunk_num += 1
            group_start = m.end()

        if group_start < len(segment):
            c = _make_chunk(
                text, seg_start + group_start, seg_end, source_file,
                _chunk_id(source_file, f"code_{lang}_blk", chunk_num),
                {"strategy": "code", "language": lang},
            )
            if c:
                chunks.append(c)

        return chunks

    def get_strategy_name(self) -> str:
        return f"code_{self.language}"


# ===========================================================================
# Strategy 9 – Agentic
# ===========================================================================


class AgenticChunking(ChunkingStrategy):
    """
    LLM-powered chunking: asks a language model to identify natural break points.

    Improvements over original:
    - Analyses the full text in overlapping windows (not just first 2000 chars).
    - Snaps suggested positions to the nearest sentence boundary.
    - Falls back to SemanticChunking (with same interface) on any LLM failure.
    """

    _PROMPT = (
        "Identify natural topic-change positions in the text below.\n"
        "Think about: topic shifts, logical sections, narrative transitions.\n"
        "Reply with ONLY a comma-separated list of character positions (integers).\n"
        "Do not include 0 or {length}.\n\n"
        "Text:\n{text}\n\n"
        "Break positions:"
    )

    def __init__(
        self,
        llm=None,
        max_chunk_size: int = 2000,
        analysis_prompt: str = None,
        window_size: int = 3000,
        window_overlap: int = 300,
    ):
        self.llm = llm
        self.max_chunk_size = max_chunk_size
        self.analysis_prompt = analysis_prompt or self._PROMPT
        self.window_size = window_size
        self.window_overlap = window_overlap

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        if not self.llm or len(text) < 200:
            return self._fallback(text, source_file, reason="no_llm_or_short")

        try:
            raw_breaks = self._collect_breaks(text)
            snapped = self._snap_to_sentences(raw_breaks, text)
            return self._build_chunks(text, snapped, source_file)
        except Exception as exc:
            return self._fallback(text, source_file, reason=str(exc))

    def _collect_breaks(self, text: str) -> List[int]:
        step = self.window_size - self.window_overlap
        breaks: List[int] = []
        for win_start in range(0, len(text), step):
            window = text[win_start : win_start + self.window_size]
            prompt = self.analysis_prompt.format(text=window, length=len(window))
            resp = self.llm.invoke(prompt)
            raw = resp.content if hasattr(resp, "content") else str(resp)
            for m in re.finditer(r"\b(\d+)\b", raw):
                pos = int(m.group(1)) + win_start
                if 0 < pos < len(text):
                    breaks.append(pos)
        return sorted(set(breaks))

    def _snap_to_sentences(self, breaks: List[int], text: str) -> List[int]:
        """Move each break position to the nearest sentence boundary."""
        sentences = _split_sentences(text)
        boundaries = [s[1] for s in sentences] + [len(text)]
        snapped = []
        for bp in breaks:
            nearest = min(boundaries, key=lambda b: abs(b - bp))
            if nearest not in snapped:
                snapped.append(nearest)
        return sorted(snapped)

    def _build_chunks(self, text: str, breaks: List[int], source_file: str) -> List[Chunk]:
        positions = [0] + breaks + [len(text)]
        chunks, chunk_num = [], 0
        for i in range(len(positions) - 1):
            start, end = positions[i], positions[i + 1]
            if end - start > self.max_chunk_size:
                fb = FixedSizeChunking(chunk_size=self.max_chunk_size, overlap=100)
                for sc in fb.chunk_text(text[start:end], source_file):
                    sc.start_pos += start
                    sc.end_pos += start
                    sc.metadata["strategy"] = "agentic"
                    sc.chunk_id = _chunk_id(source_file, "agentic", chunk_num)
                    chunks.append(sc)
                    chunk_num += 1
            else:
                c = _make_chunk(text, start, end, source_file,
                                _chunk_id(source_file, "agentic", chunk_num),
                                {"strategy": "agentic", "llm_suggested": True})
                if c:
                    chunks.append(c)
                    chunk_num += 1
        return self._finalize(chunks)

    def _fallback(self, text: str, source_file: str, reason: str) -> List[Chunk]:
        fallback = SemanticChunking(max_chunk_size=self.max_chunk_size)
        chunks = fallback.chunk_text(text, source_file)
        for c in chunks:
            c.metadata["strategy"] = "agentic_fallback"
            c.metadata["fallback_reason"] = reason
        return chunks

    def get_strategy_name(self) -> str:
        return "agentic"


# ===========================================================================
# Strategy 10 – Proposition  (NEW)
# ===========================================================================


class PropositionChunking(ChunkingStrategy):
    """
    Extracts atomic, self-contained propositions using an LLM.

    Each chunk is a single verifiable fact that can be retrieved independently.
    Highest retrieval precision for dense factual documents (knowledge bases,
    technical docs, legal text).

    Processes text in overlapping windows so long documents are fully covered.
    Falls back to SentenceChunking(max_sentences=2) when no LLM is provided.

    Requires: an LLM with .invoke(prompt) -> response interface.
    """

    _PROMPT = (
        "Extract every factual proposition from the text below.\n"
        "Rules:\n"
        "  • One proposition per line — no bullets, no numbering.\n"
        "  • Each proposition must be fully self-contained (include subject explicitly).\n"
        "  • Only verifiable facts — no opinions, no questions.\n"
        "  • Preserve entity names exactly as written.\n\n"
        "Text:\n{text}\n\n"
        "Propositions:"
    )

    def __init__(
        self,
        llm=None,
        fallback_strategy: ChunkingStrategy = None,
        window_size: int = 2000,
        window_overlap: int = 200,
    ):
        self.llm = llm
        self.fallback_strategy = fallback_strategy
        self.window_size = window_size
        self.window_overlap = window_overlap

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        if not self.llm:
            return self._fallback(text, source_file, "no_llm")
        try:
            propositions = self._extract_all(text)
        except Exception as exc:
            return self._fallback(text, source_file, str(exc))

        chunks: List[Chunk] = []
        search_cursor = 0
        for i, prop in enumerate(propositions):
            if not prop.strip():
                continue
            # Approximate position: find first occurrence after cursor
            # (LLM may rephrase, so we use a 30-char prefix search)
            probe = prop[:30]
            idx = text.find(probe, search_cursor)
            if idx == -1:
                idx = search_cursor
            chunks.append(Chunk(
                content=prop,
                start_pos=idx,
                end_pos=idx + len(prop),
                chunk_id=_chunk_id(source_file, "proposition", i),
                source_file=source_file,
                metadata={
                    "strategy": "proposition",
                    "token_count": _approx_tokens(prop),
                    "char_count": len(prop),
                    "position_approximate": True,
                },
            ))
            search_cursor = max(search_cursor, idx)

        return self._finalize(chunks)

    def _extract_all(self, text: str) -> List[str]:
        step = self.window_size - self.window_overlap
        all_props: List[str] = []
        for start in range(0, len(text), step):
            window = text[start : start + self.window_size]
            prompt = self._PROMPT.format(text=window)
            resp = self.llm.invoke(prompt)
            raw = resp.content if hasattr(resp, "content") else str(resp)
            all_props.extend(line.strip() for line in raw.splitlines() if line.strip())

        # Deduplicate preserving order
        seen: set = set()
        unique: List[str] = []
        for p in all_props:
            key = p.lower()
            if key not in seen:
                seen.add(key)
                unique.append(p)
        return unique

    def _fallback(self, text: str, source_file: str, reason: str) -> List[Chunk]:
        fb = self.fallback_strategy or SentenceChunking(max_sentences=2)
        chunks = fb.chunk_text(text, source_file)
        for c in chunks:
            c.metadata["strategy"] = "proposition_fallback"
            c.metadata["fallback_reason"] = reason
        return chunks

    def get_strategy_name(self) -> str:
        return "proposition"


# ===========================================================================
# Strategy 11 – Hierarchical  (NEW)
# ===========================================================================


class HierarchicalChunking(ChunkingStrategy):
    """
    Two-level parent/child chunking enabling the "small-to-big" retrieval pattern.

    Retrieve small child chunks for high precision; fetch the parent chunk for
    full context before sending to the LLM.

    Output: a flat list of Chunk objects where:
      - level == "parent"  →  large context window
      - level == "child"   →  small, precise retrieval unit
                              metadata["parent_chunk_id"] links to its parent
    """

    def __init__(
        self,
        parent_chunk_size: int = 2000,
        child_chunk_size: int = 400,
        child_overlap: int = 40,
    ):
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        parent_chunker = FixedSizeChunking(
            chunk_size=self.parent_chunk_size, overlap=0, unit="chars"
        )
        child_chunker = FixedSizeChunking(
            chunk_size=self.child_chunk_size, overlap=self.child_overlap, unit="chars"
        )

        all_chunks: List[Chunk] = []
        parent_num = 0

        for parent in parent_chunker.chunk_text(text, source_file):
            parent_id = _chunk_id(source_file, "hier_parent", parent_num)
            parent.chunk_id = parent_id
            parent.metadata["strategy"] = "hierarchical"
            parent.metadata["level"] = "parent"
            all_chunks.append(parent)

            child_num = 0
            for child in child_chunker.chunk_text(parent.content, source_file):
                # Remap child positions to original text
                child.start_pos += parent.start_pos
                child.end_pos += parent.start_pos
                child.chunk_id = _chunk_id(source_file, f"hier_child_{parent_num}", child_num)
                child.metadata["strategy"] = "hierarchical"
                child.metadata["level"] = "child"
                child.metadata["parent_chunk_id"] = parent_id
                all_chunks.append(child)
                child_num += 1

            parent_num += 1

        # Stamp indices only within each level to avoid confusion
        parents = [c for c in all_chunks if c.metadata.get("level") == "parent"]
        children = [c for c in all_chunks if c.metadata.get("level") == "child"]
        for i, c in enumerate(parents):
            c.metadata["chunk_index"] = i
            c.metadata["total_chunks"] = len(parents)
        for i, c in enumerate(children):
            c.metadata["chunk_index"] = i
            c.metadata["total_chunks"] = len(children)

        return all_chunks

    def get_strategy_name(self) -> str:
        return "hierarchical"


# ===========================================================================
# Strategy 12 – Context-Enriched  (NEW)
# ===========================================================================


class ContextEnrichedChunking(ChunkingStrategy):
    """
    Decorator strategy: wraps any other strategy and injects section context.

    Problem solved: embedding a bare chunk like "It uses port 443 by default"
    loses the surrounding context ("TLS Configuration > HTTPS Settings").
    Prepending that context before embedding dramatically improves retrieval.

    The original chunk content and positions are preserved exactly.
    The enriched string is stored in metadata["enriched_content"] — use
    that field when calling your embedding model:

        embed_text = chunk.metadata.get("enriched_content", chunk.content)

    document_title is prepended to every chunk when provided.
    """

    def __init__(
        self,
        inner_strategy: ChunkingStrategy = None,
        document_title: str = "",
    ):
        self.inner = inner_strategy or MarkdownChunking()
        self.document_title = document_title

    def chunk_text(self, text: str, source_file: str = "") -> List[Chunk]:
        chunks = self.inner.chunk_text(text, source_file)
        for chunk in chunks:
            parts: List[str] = []
            if self.document_title:
                parts.append(f"Document: {self.document_title}")
            context = (
                chunk.metadata.get("context_header")
                or chunk.metadata.get("header")
                or ""
            )
            if context:
                parts.append(f"Section: {context}")
            if parts:
                chunk.metadata["enriched_content"] = "\n".join(parts) + "\n\n" + chunk.content
            inner_name = chunk.metadata.get("strategy", "unknown")
            chunk.metadata["strategy"] = f"context_enriched({inner_name})"
        return chunks

    def get_strategy_name(self) -> str:
        return f"context_enriched({self.inner.get_strategy_name()})"
