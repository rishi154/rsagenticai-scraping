"""
Integration with rsagenticai framework.
"""

from .rsagenticai_integration import (
    ScrapingIntegration,
    create_knowledge_agent_with_scraping,
    scrape_and_index,
)

__all__ = [
    "ScrapingIntegration",
    "create_knowledge_agent_with_scraping",
    "scrape_and_index",
]
