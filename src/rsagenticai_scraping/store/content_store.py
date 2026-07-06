"""
Content store for managing scraped content before indexing.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class StoredContent:
    """
    A piece of stored content from scraping.
    """
    id: str
    url: str
    content: str
    title: str = ""

    # Metadata
    scraped_at: datetime = field(default_factory=datetime.now)
    content_hash: str = ""
    word_count: int = 0

    # Quality info
    quality: str = "medium"
    quality_score: float = 0.5

    # Source info
    plan_id: str = ""
    task_id: str = ""

    # Chunked content (if processed)
    chunks: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        """Calculate derived fields."""
        if not self.content_hash:
            self.content_hash = hashlib.md5(self.content.encode()).hexdigest()
        if not self.word_count:
            self.word_count = len(self.content.split())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "url": self.url,
            "content": self.content,
            "title": self.title,
            "scraped_at": self.scraped_at.isoformat(),
            "content_hash": self.content_hash,
            "word_count": self.word_count,
            "quality": self.quality,
            "quality_score": self.quality_score,
            "plan_id": self.plan_id,
            "task_id": self.task_id,
            "chunks": self.chunks,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StoredContent":
        """Create from dictionary."""
        if "scraped_at" in data and isinstance(data["scraped_at"], str):
            data["scraped_at"] = datetime.fromisoformat(data["scraped_at"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class ContentStore:
    """
    Store for managing scraped content.

    Provides:
    - In-memory storage with optional persistence
    - Deduplication by content hash
    - Filtering by quality, URL patterns, etc.
    - Export to vector store formats

    Example:
        ```python
        store = ContentStore(persist_dir="./scraped_content")

        # Add content from scraping results
        for result in scraping_results:
            store.add_from_page_result(result)

        # Get high-quality content
        high_quality = store.filter(min_quality_score=0.7)

        # Export for vector indexing
        documents = store.to_documents()
        ```
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        auto_persist: bool = True,
        dedupe: bool = True,
    ):
        """
        Initialize content store.

        Args:
            persist_dir: Directory for persistence (None = in-memory only)
            auto_persist: Automatically persist after changes
            dedupe: Enable content deduplication
        """
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.auto_persist = auto_persist
        self.dedupe = dedupe

        self._content: Dict[str, StoredContent] = {}
        self._hashes: Dict[str, str] = {}  # hash -> id mapping

        # Load existing content
        if self.persist_dir and self.persist_dir.exists():
            self._load()

    def add(self, content: StoredContent) -> Optional[str]:
        """
        Add content to store.

        Args:
            content: Content to add

        Returns:
            Content ID or None if duplicate
        """
        # Check for duplicate
        if self.dedupe and content.content_hash in self._hashes:
            existing_id = self._hashes[content.content_hash]
            logger.debug(f"Duplicate content: {content.url} matches {existing_id}")
            return None

        # Store
        self._content[content.id] = content
        self._hashes[content.content_hash] = content.id

        # Persist
        if self.auto_persist and self.persist_dir:
            self._persist_single(content)

        logger.debug(f"Added content {content.id}: {content.url}")
        return content.id

    def add_from_page_result(
        self,
        page_result: Any,
        plan_id: str = "",
        task_id: str = "",
    ) -> Optional[str]:
        """
        Add content from a PageResult.

        Args:
            page_result: PageResult from scraping
            plan_id: Associated plan ID
            task_id: Associated task ID

        Returns:
            Content ID or None if duplicate/skipped
        """
        # Skip failed or low-quality results
        if not page_result.success:
            return None

        quality = page_result.quality.value if hasattr(page_result.quality, 'value') else str(page_result.quality)
        if quality in ("skip", "duplicate", "boilerplate"):
            return None

        content = StoredContent(
            id=page_result.content_hash[:12] if page_result.content_hash else hashlib.md5(page_result.url.encode()).hexdigest()[:12],
            url=page_result.url,
            content=page_result.content,
            title=page_result.title,
            content_hash=page_result.content_hash,
            word_count=page_result.word_count,
            quality=quality,
            quality_score=page_result.quality_score,
            plan_id=plan_id,
            task_id=task_id,
        )

        return self.add(content)

    def get(self, content_id: str) -> Optional[StoredContent]:
        """Get content by ID."""
        return self._content.get(content_id)

    def get_by_url(self, url: str) -> Optional[StoredContent]:
        """Get content by URL."""
        for content in self._content.values():
            if content.url == url:
                return content
        return None

    def remove(self, content_id: str) -> bool:
        """Remove content by ID."""
        content = self._content.pop(content_id, None)
        if content:
            self._hashes.pop(content.content_hash, None)
            if self.persist_dir:
                self._remove_persisted(content_id)
            return True
        return False

    def filter(
        self,
        min_quality_score: Optional[float] = None,
        max_quality_score: Optional[float] = None,
        quality: Optional[List[str]] = None,
        url_pattern: Optional[str] = None,
        plan_id: Optional[str] = None,
        min_word_count: Optional[int] = None,
    ) -> List[StoredContent]:
        """
        Filter stored content.

        Args:
            min_quality_score: Minimum quality score
            max_quality_score: Maximum quality score
            quality: List of quality levels to include
            url_pattern: URL must contain this pattern
            plan_id: Filter by plan ID
            min_word_count: Minimum word count

        Returns:
            List of matching content
        """
        import re

        results = []
        for content in self._content.values():
            # Quality score filter
            if min_quality_score is not None and content.quality_score < min_quality_score:
                continue
            if max_quality_score is not None and content.quality_score > max_quality_score:
                continue

            # Quality level filter
            if quality is not None and content.quality not in quality:
                continue

            # URL pattern filter
            if url_pattern is not None and not re.search(url_pattern, content.url, re.IGNORECASE):
                continue

            # Plan ID filter
            if plan_id is not None and content.plan_id != plan_id:
                continue

            # Word count filter
            if min_word_count is not None and content.word_count < min_word_count:
                continue

            results.append(content)

        return results

    def to_documents(
        self,
        include_metadata: bool = True,
        min_quality_score: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Export content as documents for vector indexing.

        Args:
            include_metadata: Include metadata in documents
            min_quality_score: Minimum quality score to include

        Returns:
            List of document dictionaries
        """
        documents = []
        for content in self._content.values():
            if content.quality_score < min_quality_score:
                continue

            doc = {
                "content": content.content,
                "id": content.id,
            }

            if include_metadata:
                doc["metadata"] = {
                    "url": content.url,
                    "title": content.title,
                    "quality": content.quality,
                    "quality_score": content.quality_score,
                    "word_count": content.word_count,
                    "scraped_at": content.scraped_at.isoformat(),
                }

            documents.append(doc)

        return documents

    def get_stats(self) -> Dict[str, Any]:
        """Get store statistics."""
        quality_counts: Dict[str, int] = {}
        total_words = 0

        for content in self._content.values():
            quality_counts[content.quality] = quality_counts.get(content.quality, 0) + 1
            total_words += content.word_count

        return {
            "total_documents": len(self._content),
            "total_words": total_words,
            "avg_words_per_doc": total_words / max(len(self._content), 1),
            "quality_distribution": quality_counts,
            "unique_urls": len(set(c.url for c in self._content.values())),
        }

    def clear(self) -> None:
        """Clear all content."""
        self._content.clear()
        self._hashes.clear()

        if self.persist_dir:
            for f in self.persist_dir.glob("*.json"):
                f.unlink()

    def __len__(self) -> int:
        """Get number of stored documents."""
        return len(self._content)

    def __iter__(self) -> Iterator[StoredContent]:
        """Iterate over stored content."""
        return iter(self._content.values())

    def __contains__(self, url_or_hash: str) -> bool:
        """Check if URL or hash is in store."""
        if url_or_hash in self._hashes:
            return True
        return any(c.url == url_or_hash for c in self._content.values())

    # Persistence methods

    def _persist_single(self, content: StoredContent) -> None:
        """Persist a single content item."""
        if not self.persist_dir:
            return

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.persist_dir / f"{content.id}.json"

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(content.to_dict(), f, indent=2)

    def _remove_persisted(self, content_id: str) -> None:
        """Remove persisted content file."""
        if not self.persist_dir:
            return

        filepath = self.persist_dir / f"{content_id}.json"
        if filepath.exists():
            filepath.unlink()

    def _load(self) -> None:
        """Load content from persistence directory."""
        if not self.persist_dir or not self.persist_dir.exists():
            return

        for filepath in self.persist_dir.glob("*.json"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    content = StoredContent.from_dict(data)
                    self._content[content.id] = content
                    self._hashes[content.content_hash] = content.id
            except Exception as e:
                logger.warning(f"Failed to load {filepath}: {e}")

        logger.info(f"Loaded {len(self._content)} documents from {self.persist_dir}")

    def persist_all(self) -> None:
        """Persist all content to disk."""
        if not self.persist_dir:
            return

        self.persist_dir.mkdir(parents=True, exist_ok=True)

        for content in self._content.values():
            self._persist_single(content)

        logger.info(f"Persisted {len(self._content)} documents to {self.persist_dir}")
