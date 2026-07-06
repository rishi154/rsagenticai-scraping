"""
Integration utilities for rsagenticai framework.

Provides seamless integration between the AI scraping agent
and rsagenticai's KnowledgeAgent.
"""

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional

from ..agent.scraping_agent import ScrapingAgent, ScrapingAgentConfig
from ..store.content_store import ContentStore
from ..models.page_result import PageResult
from ..models.scraping_plan import ChunkingStrategy as ScrapingChunkingStrategy

try:
    from rsagenticai_chunking import ChunkingManager
    _CHUNKING_AVAILABLE = True
except ImportError:
    _CHUNKING_AVAILABLE = False

# Maps ScrapingPlan.ChunkingStrategy enum values → ChunkingManager strategy names
_STRATEGY_MAP: Dict[str, str] = {
    "fixed_size": "fixed_size",
    "semantic": "semantic",
    "heading_based": "markdown",
    "code_aware": "code",
    "paragraph": "paragraph",
    "hybrid": "recursive",
}

logger = logging.getLogger(__name__)


def _get_chunking_manager() -> Any:
    """Return a ChunkingManager instance, or None if library not installed."""
    if not _CHUNKING_AVAILABLE:
        return None
    return ChunkingManager()


def _chunk_document(
    content: str,
    source: str,
    strategy: str = "recursive",
    chunk_size: int = 1000,
    document_title: str = "",
    manager: Any = None,
) -> List[str]:
    """
    Chunk a document using ChunkingManager when available.

    Returns a list of strings ready for embedding.  When context_enriched
    content is present in chunk metadata it is used instead of raw content,
    so section/title context travels into the vector index.
    """
    if manager is None:
        return _simple_chunk(content, chunk_size)

    # Auto-detect best strategy if caller passes "auto"
    if strategy == "auto":
        strategy = manager.recommend_strategy(content)

    # Wrap with context enrichment so section headers ride along into embeddings
    cfg: Dict[str, Any] = {
        "method": "context_enriched",
        "inner": {"method": strategy, "chunk_size": chunk_size, "max_size": chunk_size},
        "document_title": document_title,
    }
    try:
        chunks = manager.chunk_text(content, cfg, source_file=source)
        return [c.enriched_content for c in chunks]
    except Exception:
        # Fallback: try strategy directly without context enrichment
        try:
            chunks = manager.chunk_text(
                content, {"method": strategy, "chunk_size": chunk_size}, source_file=source
            )
            return [c.content for c in chunks]
        except Exception:
            return _simple_chunk(content, chunk_size)


class ScrapingIntegration:
    """
    Integration layer for rsagenticai framework.

    Provides utilities to:
    - Create scraping agents compatible with rsagenticai
    - Feed scraped content to KnowledgeAgent
    - Manage the scraping lifecycle

    Example:
        ```python
        from rsagenticai_scraping.integration import ScrapingIntegration

        # Check if available
        if ScrapingIntegration.is_available():
            integration = ScrapingIntegration(llm=your_llm)

            # Scrape and get documents
            docs = await integration.scrape_to_documents(
                ["https://docs.example.com"]
            )

            # Use with KnowledgeAgent
            for doc in docs:
                knowledge_agent.add_documents([doc["content"]], [doc["metadata"]])
        ```
    """

    def __init__(
        self,
        llm: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize integration.

        Args:
            llm: LLM instance for AI-powered decisions
            config: Scraping configuration
        """
        self.llm = llm
        self.config = config or {}
        self.agent: Optional[ScrapingAgent] = None
        self.store = ContentStore()

    @staticmethod
    def is_available() -> bool:
        """Check if scraping integration is available."""
        return True

    @staticmethod
    def get_installation_message() -> str:
        """Get installation instructions."""
        return (
            "AI-powered scraping is available.\n"
            "Install LLM support with: pip install rsagenticai-scraping[llm]"
        )

    async def scrape_urls(
        self,
        urls: List[str],
        auto_approve: bool = True,
        on_progress: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """
        Scrape URLs and return results.

        Args:
            urls: URLs to scrape
            auto_approve: Auto-approve the scraping plan
            on_progress: Progress callback

        Returns:
            Scraping results dictionary
        """
        # Create agent
        agent_config = ScrapingAgentConfig(
            require_approval=not auto_approve,
            auto_approve_confidence=0.0 if auto_approve else 0.85,
            **self.config,
        )
        self.agent = ScrapingAgent(llm=self.llm, config=agent_config)

        if on_progress:
            self.agent.on_progress = on_progress

        # Create plan
        plan = await self.agent.create_plan(urls)

        if auto_approve:
            plan.approve("integration")

        if not plan.approved:
            return {
                "status": "not_approved",
                "plan": plan.to_dict(),
                "message": "Plan requires manual approval",
            }

        # Execute
        results = await self.agent.execute_plan(plan)

        # Store results
        for page_result in results.get("results", []):
            self.store.add_from_page_result(
                page_result,
                plan_id=plan.id,
            )

        return results

    async def scrape_to_documents(
        self,
        urls: List[str],
        min_quality_score: float = 0.4,
        auto_approve: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Scrape URLs and return as documents for vector indexing.

        Args:
            urls: URLs to scrape
            min_quality_score: Minimum quality score to include
            auto_approve: Auto-approve the scraping plan

        Returns:
            List of document dictionaries ready for indexing
        """
        await self.scrape_urls(urls, auto_approve=auto_approve)
        return self.store.to_documents(min_quality_score=min_quality_score)

    def get_store(self) -> ContentStore:
        """Get the content store."""
        return self.store

    def get_agent(self) -> Optional[ScrapingAgent]:
        """Get the scraping agent."""
        return self.agent

    def clear(self) -> None:
        """Clear stored content."""
        self.store.clear()
        self.agent = None


def create_knowledge_agent_with_scraping(
    agent_name: str,
    config: Dict[str, Any],
    llm: Any,
    urls: Optional[List[str]] = None,
    auto_scrape: bool = False,
) -> Any:
    """
    Create a KnowledgeAgent with integrated AI-powered scraping.

    This is a convenience function that:
    1. Creates a scraping agent
    2. Scrapes provided URLs (if any)
    3. Creates a KnowledgeAgent with the scraped content

    Args:
        agent_name: Name for the agent
        config: KnowledgeAgent configuration
        llm: LLM instance
        urls: URLs to scrape (optional)
        auto_scrape: Automatically scrape URLs on creation

    Returns:
        Configured KnowledgeAgent

    Raises:
        ImportError: If rsagenticai is not installed
    """
    try:
        from rsagenticai_agents import KnowledgeAgent
    except ImportError:
        raise ImportError(
            "rsagenticai is required for this function. "
            "Install with: pip install rsagenticai"
        )

    # Create knowledge agent
    knowledge_agent = KnowledgeAgent(
        agent_name=agent_name,
        config=config,
        llm=llm,
    )

    # Scrape URLs if provided and auto_scrape is enabled
    if urls and auto_scrape:
        integration = ScrapingIntegration(llm=llm)
        documents = asyncio.run(
            integration.scrape_to_documents(urls, auto_approve=True)
        )

        if documents:
            manager = _get_chunking_manager()
            chunk_strategy = config.get("rag", {}).get("chunking", {}).get("method", "auto")
            chunk_size = config.get("rag", {}).get("chunking", {}).get("chunk_size", 1000)

            all_contents: List[str] = []
            all_metadata: List[Dict] = []
            for doc in documents:
                title = doc.get("metadata", {}).get("title", "")
                source = doc.get("metadata", {}).get("url", doc.get("id", ""))
                text_chunks = _chunk_document(
                    doc["content"], source, chunk_strategy, chunk_size,
                    document_title=title, manager=manager,
                )
                for i, chunk_text in enumerate(text_chunks):
                    all_contents.append(chunk_text)
                    all_metadata.append({
                        **doc.get("metadata", {}),
                        "chunk_index": i,
                        "chunk_total": len(text_chunks),
                    })

            knowledge_agent.add_documents(all_contents, all_metadata)
            logger.info(
                f"Added {len(all_contents)} chunks from {len(documents)} documents to {agent_name}"
            )

    return knowledge_agent


async def scrape_and_index(
    urls: List[str],
    vector_store: Any,
    embedding_model: Any,
    llm: Optional[Any] = None,
    min_quality_score: float = 0.4,
    chunk_size: int = 1000,
    chunk_strategy: str = "auto",
) -> Dict[str, Any]:
    """
    Scrape URLs and index directly into a vector store.

    Args:
        urls: URLs to scrape
        vector_store: Vector store instance (must have add_documents method)
        embedding_model: Embedding model (must have embed_text method)
        llm: LLM for AI-powered decisions (optional)
        min_quality_score: Minimum quality score to index
        chunk_size: Target chunk size in characters
        chunk_strategy: ChunkingManager strategy name, or "auto" to detect per-document.
            Options: auto, fixed_size, sentence, paragraph, markdown, semantic,
                     recursive, adaptive, code, hierarchical, context_enriched.

    Returns:
        Summary of scraping and indexing operation
    """
    import hashlib
    integration = ScrapingIntegration(llm=llm)
    manager = _get_chunking_manager()

    # Scrape
    results = await integration.scrape_urls(urls, auto_approve=True)
    if results.get("status") != "completed":
        return {"status": "scraping_failed", "error": results.get("message")}

    documents = integration.store.to_documents(min_quality_score=min_quality_score)

    indexed_count = 0
    for doc in documents:
        content = doc["content"]
        metadata = doc.get("metadata", {})
        title = metadata.get("title", "")
        source = metadata.get("url", doc.get("id", ""))

        text_chunks = _chunk_document(
            content, source, chunk_strategy, chunk_size,
            document_title=title, manager=manager,
        )

        for i, chunk_text in enumerate(text_chunks):
            if len(chunk_text.strip()) < 50:
                continue
            try:
                embedding = embedding_model.embed_text(chunk_text)
                chunk_metadata = {**metadata, "chunk_index": i, "chunk_total": len(text_chunks)}

                if hasattr(vector_store, "add_documents"):
                    from rsagenticai_core.interfaces.vector_interface import VectorDocument
                    doc_id = hashlib.md5(f"{doc.get('id', source)}_{i}".encode()).hexdigest()
                    vector_store.add_documents([VectorDocument(
                        content=chunk_text, embedding=embedding,
                        metadata=chunk_metadata, doc_id=doc_id,
                    )])
                else:
                    vector_store.add(chunk_text, embedding, chunk_metadata)

                indexed_count += 1
            except Exception as e:
                logger.warning(f"Failed to index chunk {i} of {source}: {e}")

    return {
        "status": "completed",
        "urls_scraped": results.get("pages_scraped", 0),
        "documents_created": len(documents),
        "chunks_indexed": indexed_count,
        "chunking_library": "rsagenticai_chunking" if manager else "built-in",
        "quality_stats": integration.store.get_stats(),
    }


def _simple_chunk(text: str, chunk_size: int = 1000) -> List[str]:
    """Fallback chunker used only when rsagenticai_chunking is not installed."""
    if len(text) <= chunk_size:
        return [text]
    import re
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if len(current) + len(sentence) <= chunk_size:
            current += sentence + " "
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + " "
    if current:
        chunks.append(current.strip())
    return chunks
