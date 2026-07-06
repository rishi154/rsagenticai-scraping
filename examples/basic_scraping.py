#!/usr/bin/env python3
"""
Basic Scraping Example

Demonstrates the core functionality of the AI-powered scraping agent.
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rsagenticai_scraping import ScrapingAgent


async def main():
    """Basic scraping example without LLM (rule-based)."""
    print("=" * 60)
    print("AI-Powered Scraping Agent - Basic Example")
    print("=" * 60)

    # Create agent without LLM (uses rule-based decisions)
    # Using hybrid strategy for sites with mixed static/dynamic content
    agent = ScrapingAgent(config={"prefer_hybrid_strategy": True})

    # Target URLs
    urls = [
        "https://developer.globalpayments.com/",
    ]

    print(f"\nTarget URLs: {urls}")

    # Create scraping plan
    print("\n1. Creating scraping plan...")
    plan = await agent.create_plan(urls)

    print(f"   Plan ID: {plan.id}")
    print(f"   Strategy: {plan.scraping_strategy.value}")
    print(f"   Chunking: {plan.chunking_strategy.value}")
    print(f"   Confidence: {plan.confidence:.0%}")
    print(f"   Reasoning: {plan.reasoning}")
    print(f"   Estimated pages: {plan.estimated_pages}")
    print(f"   Approved: {plan.approved}")

    # Execute plan
    if plan.approved:
        print("\n2. Executing scraping plan...")

        # Set up progress callback
        def on_progress(progress):
            print(f"   Progress: {progress.pages_scraped}/{progress.pages_total} "
                  f"({progress.percentage:.0f}%) - {progress.current_url[:50]}...")

        agent.on_progress = on_progress

        results = await agent.execute_plan()

        print(f"\n3. Results:")
        print(f"   Pages scraped: {results['pages_scraped']}")
        print(f"   Successful: {results['pages_successful']}")
        print(f"   Failed: {results['pages_failed']}")
        print(f"   High quality: {results['high_quality']}")
        print(f"   Medium quality: {results['medium_quality']}")
        print(f"   Duration: {results['duration_seconds']:.1f}s")

        # Show sample content
        if results['results']:
            print("\n4. Sample scraped content:")
            for result in results['results'][:2]:
                print(f"\n   URL: {result.url}")
                print(f"   Title: {result.title}")
                print(f"   Quality: {result.quality.value} ({result.quality_score:.2f})")
                print(f"   Words: {result.word_count}")
                print(f"   Preview: {result.content[:200]}...")
    else:
        print("\n   Plan not approved. Set require_approval=False to auto-approve.")

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
