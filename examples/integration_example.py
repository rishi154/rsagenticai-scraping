#!/usr/bin/env python3
"""
RSAgenticAI Integration Example

Demonstrates integration with the rsagenticai framework.
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rsagenticai_scraping import ScrapingAgent, ContentStore
from rsagenticai_scraping.integration import ScrapingIntegration


async def main():
    """Integration with rsagenticai framework."""
    print("=" * 60)
    print("RSAgenticAI Integration Example")
    print("=" * 60)

    # Method 1: Using ScrapingIntegration directly
    print("\n1. Using ScrapingIntegration...")

    integration = ScrapingIntegration(llm=None)  # Rule-based

    # Scrape and get documents for indexing
    print("   Scraping URLs...")
    documents = await integration.scrape_to_documents(
        urls=["https://developer.globalpayments.com/"],
        min_quality_score=0.3,
        auto_approve=True,
    )

    print(f"   Retrieved {len(documents)} documents")

    for doc in documents[:2]:
        print(f"\n   Document: {doc['metadata']['url']}")
        print(f"   Title: {doc['metadata'].get('title', 'N/A')}")
        print(f"   Quality: {doc['metadata'].get('quality', 'N/A')}")
        print(f"   Words: {doc['metadata'].get('word_count', 0)}")
        print(f"   Preview: {doc['content'][:150]}...")

    # Method 2: Using ContentStore for persistence
    print("\n" + "-" * 40)
    print("\n2. Using ContentStore for persistence...")

    store = ContentStore(persist_dir="./scraped_data")

    # Add documents from scraping
    agent = ScrapingAgent(config={"max_pages": 3, "max_depth": 1})
    plan = await agent.create_plan(["https://developer.globalpayments.com/api"])
    plan.approve("example")

    results = await agent.execute_plan()

    for page_result in results.get("results", []):
        store.add_from_page_result(page_result, plan_id=plan.id)

    print(f"   Stored {len(store)} documents")
    print(f"   Stats: {store.get_stats()}")

    # Filter by quality
    high_quality = store.filter(min_quality_score=0.6)
    print(f"   High quality (>0.6): {len(high_quality)} documents")

    # Export for vector indexing
    export_docs = store.to_documents(min_quality_score=0.4)
    print(f"   Exportable documents: {len(export_docs)}")

    # Method 3: Direct integration with KnowledgeAgent (if rsagenticai installed)
    print("\n" + "-" * 40)
    print("\n3. Integration with KnowledgeAgent...")

    try:
        from rsagenticai_scraping.integration import create_knowledge_agent_with_scraping

        print("   rsagenticai is available!")
        print("   You can use create_knowledge_agent_with_scraping() for seamless integration.")

        # Example (commented out as it requires full rsagenticai setup):
        # agent = create_knowledge_agent_with_scraping(
        #     agent_name="docs_expert",
        #     config={...},
        #     llm=your_llm,
        #     urls=["https://docs.example.com"],
        #     auto_scrape=True,
        # )

    except ImportError:
        print("   rsagenticai not installed. Install with: pip install rsagenticai")
        print("   Integration functions will work once rsagenticai is available.")

    print("\n" + "=" * 60)
    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
