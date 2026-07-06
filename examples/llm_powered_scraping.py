#!/usr/bin/env python3
"""
LLM-Powered Scraping Example

Demonstrates using an LLM for intelligent scraping decisions.
"""

import asyncio
import os
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rsagenticai_scraping import ScrapingAgent, ScrapingAgentConfig, ScrapingStrategy


async def main():
    """Scraping with LLM-powered decisions."""
    print("=" * 60)
    print("AI-Powered Scraping Agent - LLM Example")
    print("=" * 60)

    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\nNote: Set OPENAI_API_KEY environment variable for LLM support.")
        print("Running without LLM (rule-based mode)...")
        llm = None
    else:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            print("\nUsing OpenAI GPT-4o-mini for intelligent decisions")
        except ImportError:
            print("\nInstall langchain-openai: pip install langchain-openai")
            llm = None

    # Configuration - optimized for speed
    config = ScrapingAgentConfig(
        max_pages=20,
        max_depth=2,
        default_delay=0.5,  # Reduced from 1.5s - be respectful but faster
        timeout=15,  # Reduced timeout for faster failure detection
        require_approval=False,
        use_llm_for_planning=True,
        use_llm_for_quality=True,
        use_llm_for_adaptation=True,
        prefer_hybrid_strategy=True,  # Try static first, fall back to JS rendering
    )

    # Create agent
    agent = ScrapingAgent(llm=llm, config=config)

    # Set up callbacks
    def on_progress(progress):
        status = f"[{progress.percentage:.0f}%]"
        # Show more of the URL (up to 70 chars) for better visibility
        url_display = progress.current_url[:70] + "..." if len(progress.current_url) > 70 else progress.current_url
        print(f"   {status} Scraped {progress.pages_scraped} pages, current: {url_display}")

    def on_decision(decision):
        print(f"   AI Decision: {decision['type']} - {decision.get('reasoning', '')[:60]}...")

    agent.on_progress = on_progress
    agent.on_decision = on_decision

    # Target URLs
    urls = [
        "https://developer.globalpayments.com/",
    ]

    print(f"\nTarget: {urls[0]}")

    # Create plan
    print("\n1. Creating AI-powered scraping plan...")
    plan = await agent.create_plan(urls)

    # Force JavaScript rendering for GlobalPayments (known dynamic site)
    plan.scraping_strategy = ScrapingStrategy.JAVASCRIPT_RENDER

    print(f"\n   Plan Details:")
    print(f"   - Strategy: {plan.scraping_strategy.value}")
    print(f"   - Chunking: {plan.chunking_strategy.value}")
    print(f"   - Max pages: {plan.max_pages}")
    print(f"   - Max depth: {plan.max_depth}")
    print(f"   - Delay: {plan.rate_limit_delay}s")
    print(f"   - Confidence: {plan.confidence:.0%}")

    if plan.reasoning:
        print(f"   - Reasoning: {plan.reasoning[:200]}...")

    if plan.risks:
        print(f"   - Risks: {', '.join(plan.risks[:3])}")

    # Execute
    print("\n2. Executing plan...")
    results = await agent.execute_plan()

    # Results
    print(f"\n3. Results Summary:")
    print(f"   - Status: {results['status']}")
    print(f"   - Pages scraped: {results['pages_scraped']}")
    print(f"   - Successful: {results['pages_successful']}")
    print(f"   - High quality: {results['high_quality']}")
    print(f"   - Medium quality: {results['medium_quality']}")
    print(f"   - Low quality: {results['low_quality']}")
    print(f"   - Duration: {results['duration_seconds']:.1f}s")

    # Show scraped content details
    if results.get('results'):
        print(f"\n4. Scraped Content Details:")
        for i, page in enumerate(results['results'][:3]):
            print(f"\n   Page {i+1}: {page.url}")
            print(f"   - Title: {page.title[:60] if page.title else 'N/A'}...")
            print(f"   - Quality: {page.quality.value if page.quality else 'N/A'} (score: {page.quality_score:.2f})")
            print(f"   - Words: {page.word_count}")
            print(f"   - Content preview: {page.content[:150] if page.content else 'EMPTY'}...")

    # Decision log
    decision_log = agent.get_decision_log()
    if decision_log:
        summary = decision_log.get("summary", {})
        print(f"\n5. AI Decisions Made:")
        print(f"   - Planning: {summary.get('planning_decisions', 0)}")
        print(f"   - Adaptations: {summary.get('adaptation_decisions', 0)}")
        print(f"   - Quality evaluations: {summary.get('quality_decisions', 0)}")

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
