"""
Data models for the AI-powered scraping agent.
"""

from .scraping_plan import (
    ScrapingPlan,
    ScrapingStrategy,
    ChunkingStrategy,
    PageAnalysis,
)
from .page_result import PageResult, ContentQuality
from .decisions import AdaptationDecision, QualityDecision

__all__ = [
    "ScrapingPlan",
    "ScrapingStrategy",
    "ChunkingStrategy",
    "PageAnalysis",
    "PageResult",
    "ContentQuality",
    "AdaptationDecision",
    "QualityDecision",
]
