"""
Data models for page scraping results.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from datetime import datetime
import hashlib


class ContentQuality(Enum):
    """Content quality levels determined by AI evaluation."""
    HIGH = "high"           # Valuable, unique content - keep as-is
    MEDIUM = "medium"       # Useful content - keep
    LOW = "low"             # Limited value - consider summarizing
    DUPLICATE = "duplicate" # Duplicate of existing content - skip
    BOILERPLATE = "boilerplate"  # Navigation, footer, etc. - skip
    SKIP = "skip"           # Should not be indexed


@dataclass
class PageResult:
    """
    Result of scraping a single page.

    Contains the scraped content, metadata, quality assessment,
    and any errors encountered during scraping.
    """
    url: str
    status_code: int = 0

    # Content
    content: str = ""
    raw_html: str = ""
    title: str = ""
    description: str = ""

    # Timing
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None

    # Quality assessment (filled by AI)
    quality: ContentQuality = ContentQuality.MEDIUM
    quality_score: float = 0.5  # 0.0 to 1.0
    quality_reasoning: str = ""

    # Content metrics
    content_hash: str = ""
    word_count: int = 0
    char_count: int = 0
    link_count: int = 0
    image_count: int = 0

    # Extracted data
    links: List[str] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    headers: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Structured content (if extracted)
    chunks: List[Dict[str, Any]] = field(default_factory=list)

    # Error handling
    error: Optional[str] = None
    error_type: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3

    # Rate limiting info
    rate_limited: bool = False
    retry_after: Optional[int] = None

    def __post_init__(self):
        """Calculate derived fields after initialization."""
        if self.content and not self.content_hash:
            self.content_hash = hashlib.md5(self.content.encode()).hexdigest()
        if self.content and not self.word_count:
            self.word_count = len(self.content.split())
        if self.content and not self.char_count:
            self.char_count = len(self.content)

    @property
    def success(self) -> bool:
        """Check if the page was successfully scraped."""
        return 200 <= self.status_code < 300 and self.error is None

    @property
    def duration_seconds(self) -> Optional[float]:
        """Calculate scraping duration in seconds."""
        if self.completed_at and self.started_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    @property
    def can_retry(self) -> bool:
        """Check if the page can be retried."""
        return self.retry_count < self.max_retries

    @property
    def should_index(self) -> bool:
        """Check if content should be indexed based on quality."""
        return self.quality in (ContentQuality.HIGH, ContentQuality.MEDIUM)

    def mark_complete(self, content: str = "", error: str = None) -> None:
        """Mark the page as completely processed."""
        self.completed_at = datetime.now()
        if content:
            self.content = content
            self.content_hash = hashlib.md5(content.encode()).hexdigest()
            self.word_count = len(content.split())
            self.char_count = len(content)
        if error:
            self.error = error

    def increment_retry(self) -> bool:
        """Increment retry count and return whether retry is allowed."""
        self.retry_count += 1
        return self.can_retry

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "url": self.url,
            "status_code": self.status_code,
            "content": self.content,
            "title": self.title,
            "description": self.description,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "quality": self.quality.value,
            "quality_score": self.quality_score,
            "quality_reasoning": self.quality_reasoning,
            "content_hash": self.content_hash,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "link_count": self.link_count,
            "error": self.error,
            "retry_count": self.retry_count,
            "success": self.success,
            "duration_seconds": self.duration_seconds,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PageResult":
        """Create from dictionary."""
        result = cls(url=data.get("url", ""), status_code=data.get("status_code", 0))
        for key, value in data.items():
            if key == "quality":
                result.quality = ContentQuality(value)
            elif key in ("started_at", "completed_at"):
                if value:
                    setattr(result, key, datetime.fromisoformat(value))
            elif key not in ("success", "duration_seconds") and hasattr(result, key):
                setattr(result, key, value)
        return result


@dataclass
class ScrapingProgress:
    """Progress update for long-running scraping operations."""
    plan_id: str
    current_url: str = ""
    pages_scraped: int = 0
    pages_total: int = 0
    pages_successful: int = 0
    pages_failed: int = 0
    pages_skipped: int = 0

    # Timing
    started_at: Optional[datetime] = None
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: float = 0.0

    # Current status
    status: str = "running"  # running, paused, completed, failed
    current_action: str = ""  # "scraping", "analyzing", "indexing"

    # Rate info
    current_delay: float = 1.0
    rate_limited_count: int = 0

    # Quality stats
    high_quality_count: int = 0
    medium_quality_count: int = 0
    low_quality_count: int = 0

    @property
    def percentage(self) -> float:
        """Calculate completion percentage."""
        if self.pages_total <= 0:
            return 0.0
        return (self.pages_scraped / self.pages_total) * 100

    @property
    def success_rate(self) -> float:
        """Calculate success rate."""
        if self.pages_scraped <= 0:
            return 0.0
        return (self.pages_successful / self.pages_scraped) * 100

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "plan_id": self.plan_id,
            "current_url": self.current_url,
            "pages_scraped": self.pages_scraped,
            "pages_total": self.pages_total,
            "pages_successful": self.pages_successful,
            "pages_failed": self.pages_failed,
            "percentage": self.percentage,
            "success_rate": self.success_rate,
            "status": self.status,
            "current_action": self.current_action,
            "elapsed_seconds": self.elapsed_seconds,
            "estimated_remaining_seconds": self.estimated_remaining_seconds,
        }
