"""
Data models for scraping plans and page analysis.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from datetime import datetime
import uuid


class ScrapingStrategy(Enum):
    """Scraping strategies the AI can choose."""
    STATIC_HTML = "static_html"           # Simple requests-based scraping
    JAVASCRIPT_RENDER = "js_render"       # Playwright/Selenium for SPAs
    API_DISCOVERY = "api_discovery"       # Find and use underlying APIs
    SITEMAP_BASED = "sitemap_based"       # Use sitemap.xml for discovery
    HYBRID = "hybrid"                     # Mix of strategies based on page type


class ChunkingStrategy(Enum):
    """Content chunking strategies for RAG systems."""
    FIXED_SIZE = "fixed_size"             # Fixed character/token chunks
    SEMANTIC = "semantic"                 # Sentence/paragraph boundaries
    HEADING_BASED = "heading_based"       # Split on headers (h1, h2, etc.)
    CODE_AWARE = "code_aware"             # Preserve code blocks intact
    PARAGRAPH = "paragraph"               # One chunk per paragraph
    HYBRID = "hybrid"                     # Combination based on content type


@dataclass
class PageAnalysis:
    """Analysis of a single page's structure and content."""
    url: str
    title: str = ""
    content_type: str = "html"

    # Structure analysis
    has_dynamic_content: bool = False
    has_code_blocks: bool = False
    has_structured_data: bool = False
    has_tables: bool = False
    has_forms: bool = False

    # Content metrics
    estimated_content_length: int = 0
    word_count: int = 0
    link_count: int = 0
    image_count: int = 0

    # Selectors discovered
    navigation_elements: List[str] = field(default_factory=list)
    content_selectors: List[str] = field(default_factory=list)
    exclude_selectors: List[str] = field(default_factory=list)

    # Metadata
    language: str = "en"
    last_modified: Optional[datetime] = None
    etag: Optional[str] = None

    # AI-generated insights
    content_type_guess: str = ""  # "documentation", "blog", "product", "api_reference"
    structure_complexity: str = "simple"  # "simple", "moderate", "complex"
    recommended_strategy: Optional[ScrapingStrategy] = None
    confidence: float = 0.0


@dataclass
class ScrapingPlan:
    """
    Complete scraping plan created by the AI agent.

    This represents the AI's decision about how to scrape a set of URLs,
    including strategy choices, scope limits, and risk assessments.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    created_at: datetime = field(default_factory=datetime.now)

    # Target URLs
    seed_urls: List[str] = field(default_factory=list)
    discovered_urls: List[str] = field(default_factory=list)
    excluded_patterns: List[str] = field(default_factory=list)
    priority_patterns: List[str] = field(default_factory=list)

    # Strategy decisions
    scraping_strategy: ScrapingStrategy = ScrapingStrategy.STATIC_HTML
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC

    # Scope and limits
    max_pages: int = 100
    max_depth: int = 3
    max_concurrent: int = 5
    rate_limit_delay: float = 1.0  # seconds between requests
    timeout: int = 30  # seconds per request

    # Content filtering
    min_content_length: int = 100
    max_content_length: int = 100000
    allowed_content_types: List[str] = field(default_factory=lambda: ["text/html"])

    # Deduplication settings
    common_elements_to_skip: List[str] = field(default_factory=list)  # CSS selectors
    template_patterns: List[str] = field(default_factory=list)
    dedupe_by_content_hash: bool = True
    similarity_threshold: float = 0.95  # For near-duplicate detection

    # AI reasoning
    reasoning: str = ""
    confidence: float = 0.0
    alternative_strategies: List[Dict[str, Any]] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    mitigations: List[str] = field(default_factory=list)

    # Estimates
    estimated_pages: int = 0
    estimated_time_seconds: int = 0
    estimated_content_size_kb: int = 0

    # Approval workflow
    approved: bool = False
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    approval_notes: str = ""

    # Execution tracking
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    status: str = "draft"  # draft, approved, running, completed, failed, cancelled

    def approve(self, approved_by: str = "auto", notes: str = "") -> None:
        """Mark the plan as approved."""
        self.approved = True
        self.approved_by = approved_by
        self.approved_at = datetime.now()
        self.approval_notes = notes
        self.status = "approved"

    def start_execution(self) -> None:
        """Mark the plan as started."""
        self.started_at = datetime.now()
        self.status = "running"

    def complete_execution(self, success: bool = True) -> None:
        """Mark the plan as completed."""
        self.completed_at = datetime.now()
        self.status = "completed" if success else "failed"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "seed_urls": self.seed_urls,
            "discovered_urls": self.discovered_urls,
            "excluded_patterns": self.excluded_patterns,
            "scraping_strategy": self.scraping_strategy.value,
            "chunking_strategy": self.chunking_strategy.value,
            "max_pages": self.max_pages,
            "max_depth": self.max_depth,
            "rate_limit_delay": self.rate_limit_delay,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "risks": self.risks,
            "estimated_pages": self.estimated_pages,
            "estimated_time_seconds": self.estimated_time_seconds,
            "approved": self.approved,
            "approved_by": self.approved_by,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScrapingPlan":
        """Create from dictionary."""
        plan = cls()
        for key, value in data.items():
            if key == "scraping_strategy":
                plan.scraping_strategy = ScrapingStrategy(value)
            elif key == "chunking_strategy":
                plan.chunking_strategy = ChunkingStrategy(value)
            elif key in ("created_at", "approved_at", "started_at", "completed_at"):
                if value:
                    setattr(plan, key, datetime.fromisoformat(value))
            elif hasattr(plan, key):
                setattr(plan, key, value)
        return plan
