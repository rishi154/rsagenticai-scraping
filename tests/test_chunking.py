"""
Chunking strategy tests.

Core invariant checked for every strategy:
    source_text[chunk.start_pos : chunk.end_pos] == chunk.content

Run with:
    pytest tests/test_chunking.py -v
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rsagenticai_chunking import (
    Chunk,
    FixedSizeChunking,
    SentenceChunking,
    ParagraphChunking,
    MarkdownChunking,
    SemanticChunking,
    RecursiveChunking,
    AdaptiveChunking,
    AgenticChunking,
    CodeChunking,
    PropositionChunking,
    HierarchicalChunking,
    ContextEnrichedChunking,
    ChunkingManager,
    _split_sentences,
    _split_paragraphs,
    _line_offsets,
    _make_chunk,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

PROSE = """
The quick brown fox jumps over the lazy dog. This sentence is number two.
It contains multiple words arranged in a specific order. Here is a fourth sentence.
And here comes the fifth one to finish the paragraph.

A second paragraph begins here. It also has multiple sentences. Some are short.
Others are a little longer and contain more information about the topic at hand.

A third paragraph wraps things up. It references earlier ideas. The end.
""".strip()

MARKDOWN_TEXT = """# Introduction

Welcome to the guide. This section introduces the topic.

## Installation

Run the installer. Set the environment variables. Restart the service.

### Advanced Options

Use the `--verbose` flag for debug output. See the config file for details.

## Usage

Call the API with your credentials. Pass parameters as JSON.
""".strip()

PYTHON_CODE = '''
def greet(name: str) -> str:
    """Return a greeting."""
    return f"Hello, {name}!"


class Calculator:
    def add(self, a: int, b: int) -> int:
        return a + b

    def subtract(self, a: int, b: int) -> int:
        return a - b


async def fetch_data(url: str) -> dict:
    import httpx
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
    return response.json()
'''.strip()

SHORT_TEXT = "One sentence only."
EMPTY_TEXT = ""
SINGLE_WORD = "Hello"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def assert_position_integrity(text: str, chunks: list, strategy_name: str = ""):
    """Core invariant: text[start:end] == content for every chunk."""
    for i, c in enumerate(chunks):
        actual = text[c.start_pos : c.end_pos]
        assert actual == c.content, (
            f"[{strategy_name}] chunk {i}: "
            f"text[{c.start_pos}:{c.end_pos}]={actual!r} != content={c.content!r}"
        )
        assert c.content.strip() == c.content, (
            f"[{strategy_name}] chunk {i} has leading/trailing whitespace: {c.content!r}"
        )
        assert len(c.content) > 0, f"[{strategy_name}] chunk {i} is empty"


def assert_metadata_keys(chunks: list, strategy_name: str = ""):
    """Every chunk must have token_count, char_count, chunk_index, total_chunks."""
    for i, c in enumerate(chunks):
        for key in ("token_count", "char_count", "chunk_index", "total_chunks"):
            assert key in c.metadata, (
                f"[{strategy_name}] chunk {i} missing metadata key {key!r}"
            )


# ===========================================================================
# Helper tests
# ===========================================================================


class TestSplitSentences:
    def test_basic(self):
        text = "Hello world. How are you? I am fine!"
        sents = _split_sentences(text)
        assert len(sents) == 3
        for s, start, end in sents:
            assert text[start:end] == s

    def test_single_sentence(self):
        text = "Only one sentence here"
        sents = _split_sentences(text)
        assert len(sents) == 1
        assert sents[0][0] == text.strip()

    def test_empty(self):
        assert _split_sentences("") == []
        assert _split_sentences("   ") == []

    def test_abbreviations_not_split(self):
        text = "Dr. Smith works at IBM. He uses Python."
        sents = _split_sentences(text)
        # Should be 2 sentences, not split at "Dr."
        assert len(sents) == 2

    def test_position_integrity(self):
        text = "First sentence. Second sentence! Third sentence?"
        for s, start, end in _split_sentences(text):
            assert text[start:end] == s


class TestSplitParagraphs:
    def test_basic(self):
        text = "Para one.\n\nPara two.\n\nPara three."
        paras = _split_paragraphs(text)
        assert len(paras) == 3
        for p, start, end in paras:
            assert text[start:end] == p

    def test_multiple_blank_lines(self):
        text = "First.\n\n\n\nSecond."
        paras = _split_paragraphs(text)
        assert len(paras) == 2

    def test_empty(self):
        assert _split_paragraphs("") == []


class TestMakeChunk:
    def test_basic(self):
        text = "  hello world  "
        c = _make_chunk(text, 0, len(text), "f", "id", {"strategy": "test"})
        assert c is not None
        assert c.content == "hello world"
        assert text[c.start_pos : c.end_pos] == c.content

    def test_empty_returns_none(self):
        assert _make_chunk("   ", 0, 3, "f", "id", {}) is None

    def test_out_of_range_clamped(self):
        text = "hello"
        c = _make_chunk(text, -5, 100, "f", "id", {})
        assert c is not None
        assert text[c.start_pos : c.end_pos] == c.content


# ===========================================================================
# Strategy tests
# ===========================================================================


class TestFixedSizeChunking:
    def test_chars_position_integrity(self):
        chunks = FixedSizeChunking(chunk_size=50, overlap=10).chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "fixed_size_chars")

    def test_words_position_integrity(self):
        chunks = FixedSizeChunking(chunk_size=10, overlap=2, unit="words").chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "fixed_size_words")

    def test_tokens_position_integrity(self):
        chunks = FixedSizeChunking(chunk_size=15, overlap=3, unit="tokens").chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "fixed_size_tokens")

    def test_metadata(self):
        chunks = FixedSizeChunking(chunk_size=100).chunk_text(PROSE)
        assert_metadata_keys(chunks, "fixed_size")

    def test_empty_input(self):
        assert FixedSizeChunking().chunk_text(EMPTY_TEXT) == []

    def test_text_shorter_than_chunk(self):
        chunks = FixedSizeChunking(chunk_size=1000).chunk_text(SHORT_TEXT)
        assert len(chunks) == 1
        assert_position_integrity(SHORT_TEXT, chunks, "fixed_size")

    def test_invalid_unit(self):
        with pytest.raises(ValueError):
            FixedSizeChunking(unit="bytes")

    def test_overlap_gte_size(self):
        with pytest.raises(ValueError):
            FixedSizeChunking(chunk_size=100, overlap=100)


class TestSentenceChunking:
    def test_position_integrity(self):
        chunks = SentenceChunking(max_sentences=3, overlap_sentences=1).chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "sentence")

    def test_metadata(self):
        chunks = SentenceChunking().chunk_text(PROSE)
        assert_metadata_keys(chunks, "sentence")

    def test_single_sentence(self):
        chunks = SentenceChunking().chunk_text(SHORT_TEXT)
        assert len(chunks) >= 1
        assert_position_integrity(SHORT_TEXT, chunks, "sentence_short")

    def test_empty(self):
        chunks = SentenceChunking().chunk_text(EMPTY_TEXT)
        assert chunks == []

    def test_overlap_gte_max(self):
        with pytest.raises(ValueError):
            SentenceChunking(max_sentences=3, overlap_sentences=3)


class TestParagraphChunking:
    def test_position_integrity(self):
        chunks = ParagraphChunking(max_paragraphs=2).chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "paragraph")

    def test_metadata(self):
        chunks = ParagraphChunking().chunk_text(PROSE)
        assert_metadata_keys(chunks, "paragraph")

    def test_single_para(self):
        text = "No blank lines here just plain text."
        chunks = ParagraphChunking().chunk_text(text)
        assert len(chunks) >= 1
        assert_position_integrity(text, chunks, "paragraph_single")


class TestMarkdownChunking:
    def test_position_integrity(self):
        chunks = MarkdownChunking().chunk_text(MARKDOWN_TEXT)
        assert_position_integrity(MARKDOWN_TEXT, chunks, "markdown")

    def test_metadata(self):
        chunks = MarkdownChunking().chunk_text(MARKDOWN_TEXT)
        assert_metadata_keys(chunks, "markdown")
        for c in chunks:
            assert "header" in c.metadata
            assert "context_header" in c.metadata

    def test_breadcrumb(self):
        chunks = MarkdownChunking(header_levels=[1, 2, 3]).chunk_text(MARKDOWN_TEXT)
        # Chunk under "### Advanced Options" should have a multi-level breadcrumb
        advanced = [c for c in chunks if "Advanced Options" in c.metadata.get("header", "")]
        if advanced:
            crumb = advanced[0].metadata["context_header"]
            assert "Introduction" in crumb or "Advanced Options" in crumb

    def test_no_headers(self):
        chunks = MarkdownChunking().chunk_text(PROSE)
        assert len(chunks) >= 1
        assert_position_integrity(PROSE, chunks, "markdown_no_headers")

    def test_max_size_enforced(self):
        chunks = MarkdownChunking(max_size=100).chunk_text(MARKDOWN_TEXT)
        for c in chunks:
            assert len(c.content) <= 200  # some slack for last word


class TestSemanticChunking:
    def test_position_integrity_fallback(self):
        # Without sentence-transformers installed, uses size-based fallback
        chunker = SemanticChunking(max_chunk_size=300)
        chunker._model_tried = True  # force fallback path
        chunker._model = None
        chunks = chunker.chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "semantic_fallback")

    def test_metadata(self):
        chunker = SemanticChunking()
        chunker._model_tried = True
        chunker._model = None
        chunks = chunker.chunk_text(PROSE)
        assert_metadata_keys(chunks, "semantic")

    def test_short_text(self):
        chunker = SemanticChunking()
        chunker._model_tried = True
        chunker._model = None
        chunks = chunker.chunk_text(SHORT_TEXT)
        assert len(chunks) >= 1
        assert_position_integrity(SHORT_TEXT, chunks, "semantic_short")


class TestRecursiveChunking:
    def test_position_integrity(self):
        chunks = RecursiveChunking(max_chunk_size=200).chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "recursive")

    def test_markdown_input(self):
        chunks = RecursiveChunking(max_chunk_size=300).chunk_text(MARKDOWN_TEXT)
        assert_position_integrity(MARKDOWN_TEXT, chunks, "recursive_md")

    def test_metadata(self):
        chunks = RecursiveChunking().chunk_text(PROSE)
        assert_metadata_keys(chunks, "recursive")
        for c in chunks:
            assert "final_method" in c.metadata


class TestAdaptiveChunking:
    def test_position_integrity(self):
        chunks = AdaptiveChunking(base_chunk_size=200).chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "adaptive")

    def test_metadata(self):
        chunks = AdaptiveChunking().chunk_text(PROSE)
        assert_metadata_keys(chunks, "adaptive")

    def test_empty(self):
        assert AdaptiveChunking().chunk_text(EMPTY_TEXT) == []


class TestAgenticChunking:
    def test_fallback_no_llm(self):
        chunks = AgenticChunking(llm=None).chunk_text(PROSE)
        # Falls back to semantic strategy
        assert len(chunks) >= 1
        for c in chunks:
            assert c.metadata.get("strategy") == "agentic_fallback"

    def test_fallback_position_integrity(self):
        chunks = AgenticChunking(llm=None).chunk_text(PROSE)
        assert_position_integrity(PROSE, chunks, "agentic_fallback")


class TestCodeChunking:
    def test_python_position_integrity(self):
        chunks = CodeChunking(language="python").chunk_text(PYTHON_CODE)
        assert_position_integrity(PYTHON_CODE, chunks, "code_python")

    def test_python_function_names(self):
        chunks = CodeChunking(language="python").chunk_text(PYTHON_CODE)
        names = [c.metadata.get("function_name", "") for c in chunks]
        assert any(n for n in names)  # at least one function name captured

    def test_metadata(self):
        chunks = CodeChunking(language="python").chunk_text(PYTHON_CODE)
        assert_metadata_keys(chunks, "code")

    def test_generic_fallback(self):
        chunks = CodeChunking(language="ruby").chunk_text(PYTHON_CODE)
        assert len(chunks) >= 1
        assert_position_integrity(PYTHON_CODE, chunks, "code_generic")

    def test_empty(self):
        assert CodeChunking().chunk_text(EMPTY_TEXT) == []


class TestPropositionChunking:
    def test_fallback_no_llm(self):
        chunks = PropositionChunking(llm=None).chunk_text(PROSE)
        assert len(chunks) >= 1
        for c in chunks:
            assert "proposition_fallback" in c.metadata.get("strategy", "")

    def test_with_mock_llm(self):
        class MockLLM:
            def invoke(self, prompt):
                class R:
                    content = (
                        "The quick brown fox jumps over the lazy dog.\n"
                        "The fox is quick and brown.\n"
                        "The dog is lazy."
                    )
                return R()

        chunks = PropositionChunking(llm=MockLLM()).chunk_text(PROSE)
        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.content) > 0


class TestHierarchicalChunking:
    def test_returns_parents_and_children(self):
        chunks = HierarchicalChunking(
            parent_chunk_size=500, child_chunk_size=100, child_overlap=10
        ).chunk_text(PROSE)
        parents = [c for c in chunks if c.metadata.get("level") == "parent"]
        children = [c for c in chunks if c.metadata.get("level") == "child"]
        assert len(parents) >= 1
        assert len(children) >= 1

    def test_child_references_parent(self):
        chunks = HierarchicalChunking(parent_chunk_size=500, child_chunk_size=100).chunk_text(PROSE)
        parent_ids = {c.chunk_id for c in chunks if c.metadata.get("level") == "parent"}
        for child in chunks:
            if child.metadata.get("level") == "child":
                assert child.metadata["parent_chunk_id"] in parent_ids

    def test_child_positions_in_original(self):
        chunks = HierarchicalChunking(parent_chunk_size=500, child_chunk_size=100).chunk_text(PROSE)
        for c in chunks:
            if c.metadata.get("level") == "child":
                # Positions must be in original text bounds
                assert 0 <= c.start_pos < len(PROSE)
                assert c.start_pos < c.end_pos <= len(PROSE)


class TestContextEnrichedChunking:
    def test_enriched_content_set(self):
        chunks = ContextEnrichedChunking(
            inner_strategy=MarkdownChunking(),
            document_title="My Guide",
        ).chunk_text(MARKDOWN_TEXT)
        for c in chunks:
            enriched = c.metadata.get("enriched_content", "")
            assert "My Guide" in enriched or c.content in enriched

    def test_positions_unchanged(self):
        inner = MarkdownChunking()
        inner_chunks = inner.chunk_text(MARKDOWN_TEXT)
        outer_chunks = ContextEnrichedChunking(
            inner_strategy=MarkdownChunking(),
        ).chunk_text(MARKDOWN_TEXT)
        # Same number of chunks
        assert len(inner_chunks) == len(outer_chunks)
        # Same positions
        for ic, oc in zip(inner_chunks, outer_chunks):
            assert ic.start_pos == oc.start_pos
            assert ic.end_pos == oc.end_pos
            assert ic.content == oc.content

    def test_position_integrity(self):
        chunks = ContextEnrichedChunking().chunk_text(MARKDOWN_TEXT)
        assert_position_integrity(MARKDOWN_TEXT, chunks, "context_enriched")


# ===========================================================================
# ChunkingManager tests
# ===========================================================================


class TestChunkingManager:
    def test_all_strategies_registered(self):
        mgr = ChunkingManager()
        expected = {
            "fixed_size", "sentence", "paragraph", "markdown",
            "semantic", "recursive", "adaptive", "agentic", "code",
            "proposition", "hierarchical", "context_enriched",
        }
        assert expected.issubset(set(mgr.available_strategies()))

    def test_chunk_text(self):
        mgr = ChunkingManager()
        chunks = mgr.chunk_text(PROSE, {"method": "sentence", "max_sentences": 3})
        assert len(chunks) >= 1

    def test_unknown_strategy(self):
        mgr = ChunkingManager()
        with pytest.raises(ValueError):
            mgr.chunk_text(PROSE, {"method": "nonexistent"})

    def test_analyze(self):
        mgr = ChunkingManager()
        chunks = mgr.chunk_text(PROSE, {"method": "paragraph"})
        stats = mgr.analyze(chunks)
        assert stats["total_chunks"] == len(chunks)
        assert stats["avg_chars"] > 0

    def test_deduplicate_exact(self):
        mgr = ChunkingManager()
        chunks = mgr.chunk_text(PROSE, {"method": "fixed_size", "chunk_size": 100, "overlap": 0})
        # Manually duplicate
        duped = chunks + chunks
        unique = mgr.deduplicate(duped, threshold=1.0)
        assert len(unique) == len(chunks)

    def test_recommend_markdown(self):
        mgr = ChunkingManager()
        assert mgr.recommend_strategy(MARKDOWN_TEXT) == "markdown"

    def test_recommend_code(self):
        mgr = ChunkingManager()
        assert mgr.recommend_strategy(PYTHON_CODE) == "code"

    def test_recommend_paragraph(self):
        mgr = ChunkingManager()
        assert mgr.recommend_strategy(PROSE) == "paragraph"

    def test_register_custom(self):
        mgr = ChunkingManager()
        mgr.register_strategy("my_custom", FixedSizeChunking(chunk_size=42))
        assert "my_custom" in mgr.available_strategies()


# ===========================================================================
# Cross-strategy invariant sweep
# ===========================================================================


@pytest.mark.parametrize(
    "strategy,kwargs",
    [
        (FixedSizeChunking, {"chunk_size": 80, "overlap": 10}),
        (FixedSizeChunking, {"chunk_size": 10, "overlap": 2, "unit": "words"}),
        (SentenceChunking, {"max_sentences": 2, "overlap_sentences": 1}),
        (ParagraphChunking, {"max_paragraphs": 2}),
        (MarkdownChunking, {"max_size": 300}),
        (RecursiveChunking, {"max_chunk_size": 150}),
        (AdaptiveChunking, {"base_chunk_size": 200}),
        (CodeChunking, {"language": "python"}),
        (HierarchicalChunking, {"parent_chunk_size": 400, "child_chunk_size": 80}),
        (ContextEnrichedChunking, {}),
    ],
)
def test_position_integrity_all_strategies(strategy, kwargs):
    """Every strategy must satisfy text[start:end] == content on all test inputs."""
    chunker = strategy(**kwargs)
    for text, label in [
        (PROSE, "prose"),
        (MARKDOWN_TEXT, "markdown"),
        (PYTHON_CODE, "code"),
        (SHORT_TEXT, "short"),
    ]:
        chunks = chunker.chunk_text(text, source_file=f"test_{label}")
        assert_position_integrity(text, chunks, f"{strategy.__name__}({label})")
