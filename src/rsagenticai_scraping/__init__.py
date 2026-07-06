"""
RSAgenticAI Scraping - AI-Powered Web Scraping Framework

A production-grade scraping system with:
- AI-powered planning and decision making
- Adaptive rate limiting and error handling
- Content quality evaluation
- Background task execution
- Integration with rsagenticai framework
"""

__version__ = "0.3.0"

# =============================================================================
# AI-Powered Scraping Agent (New)
# =============================================================================

# Core agent
from .agent.scraping_agent import ScrapingAgent, ScrapingAgentConfig

# Models
from .models.scraping_plan import (
    ScrapingPlan,
    ScrapingStrategy,
    ChunkingStrategy,
    PageAnalysis,
)
from .models.page_result import PageResult, ContentQuality, ScrapingProgress
from .models.decisions import (
    AdaptationDecision,
    AdaptationAction,
    QualityDecision,
    QualityAction,
    DecisionLog,
)

# Executor
from .executor.async_executor import AsyncScrapingExecutor
from .executor.task_queue import TaskQueue, ScrapingTask, TaskStatus, TaskPriority

# Store
from .store.content_store import ContentStore, StoredContent

# Tools
from .agent.tools import (
    PageAnalyzerTool,
    QualityScorerTool,
    RateDetectorTool,
    LinkDiscovererTool,
)

# Integration
from .integration import ScrapingIntegration

# =============================================================================
# Legacy Components (Existing)
# =============================================================================

# Core scraping components
from .core_scraper import WebScraper, PDFScraper, ScraperFactory, ScrapingError
from .production_scraper import ProductionScraper
from .site_crawler import SiteCrawler

# Scraping strategies
from .strategies import BaseScraper, StaticWebScraper, DynamicWebScraper  # StaticWebScraper, DynamicWebScraper are deprecated

# Content analysis
from .content_validator import ContentValidator
from .strategy_advisor import StrategyAdvisor

# Monitoring and robustness
from .robustness_manager import RobustnessManager
from .monitoring_system import MonitoringSystem

# Advanced features
from .relationship_tracker import RelationshipTracker
from .js_renderer import JSRenderer

__all__ = [
    # Version
    "__version__",

    # ==========================================================================
    # AI-Powered Agent (New)
    # ==========================================================================

    # Core Agent
    "ScrapingAgent",
    "ScrapingAgentConfig",

    # Models
    "ScrapingPlan",
    "ScrapingStrategy",
    "ChunkingStrategy",
    "PageAnalysis",
    "PageResult",
    "ContentQuality",
    "ScrapingProgress",
    "AdaptationDecision",
    "AdaptationAction",
    "QualityDecision",
    "QualityAction",
    "DecisionLog",

    # Executor
    "AsyncScrapingExecutor",
    "TaskQueue",
    "ScrapingTask",
    "TaskStatus",
    "TaskPriority",

    # Store
    "ContentStore",
    "StoredContent",

    # Tools
    "PageAnalyzerTool",
    "QualityScorerTool",
    "RateDetectorTool",
    "LinkDiscovererTool",

    # Integration
    "ScrapingIntegration",

    # ==========================================================================
    # Legacy Components
    # ==========================================================================

    # Core
    "WebScraper",
    "PDFScraper",
    "ScraperFactory",
    "ScrapingError",
    "ProductionScraper",
    "SiteCrawler",

    # Strategies
    "BaseScraper",
    "StaticWebScraper",  # Deprecated: use ScrapingAgent
    "DynamicWebScraper",  # Deprecated: use ScrapingAgent

    # Analysis
    "ContentValidator",
    "StrategyAdvisor",

    # Production
    "RobustnessManager",
    "MonitoringSystem",
    "RelationshipTracker",
    "JSRenderer",
]