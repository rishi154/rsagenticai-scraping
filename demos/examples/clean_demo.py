"""
Clean scraping demo using the reliable core framework
"""
import asyncio
import sys
sys.path.insert(0, 'c:/work/my-github-repos/rsagenticai-scraping/src')

from rsagenticai_scraping import WebScraper, ProductionScraper, StrategyAdvisor
from rsagenticai_scraping.site_crawler import SiteCrawler
from rsagenticai_chunking import ChunkingManager


async def main():
    print("=" * 80)
    print("Clean GlobalPay Scraping Demo")
    print("=" * 80)
    
    # Option 1: Manual URLs
    manual_urls = [
        'https://developer.globalpay.com',
        'https://developer.globalpay.com/api'
    ]
    
    # Option 2: Discover URLs by crawling
    print("\nChoose scraping mode:")
    print("1. Manual URLs (2 pages)")
    print("2. Crawl entire site (configurable limits)")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "2":
        # Configuration options:
        # Option A: Interactive (current)
        # print("\nCrawl Configuration:")
        # max_pages = int(input("Max pages to crawl (default 20): ") or "20")
        # max_depth = int(input("Max depth to crawl (default 2): ") or "2")
        
        # Option B: Hardcoded
        max_pages = 50  # Change this value
        max_depth = 3   # Change this value
        print(f"\nUsing configured limits: {max_pages} pages, depth {max_depth}")
        
        print(f"\n[1/4] Discovering URLs by crawling...")
        crawler = SiteCrawler(max_pages=max_pages, max_depth=max_depth)
        urls = await crawler.discover_urls('https://developer.globalpay.com')
        print(f"✓ Discovered {len(urls)} URLs:")
        for i, url in enumerate(urls[:10], 1):
            print(f"  {i}. {url}")
        if len(urls) > 10:
            print(f"  ... and {len(urls) - 10} more")
    else:
        urls = manual_urls
        print(f"\n[1/3] Using manual URLs: {len(urls)} pages")
    
    # Scrape discovered/manual URLs
    print(f"\n[2/{4 if choice == '2' else 3}] Scraping {len(urls)} pages...")
    scraper = ProductionScraper()
    results = await scraper.scrape_urls(urls)
    
    print(f"✓ Scraped {len(results)} pages")
    for r in results:
        print(f"  - {r['url']}: {r['length']} chars")
    
    if not results:
        print("✗ No content scraped")
        return
    
    # Analyze content
    print(f"\n[{3 if choice == '2' else 2}/{4 if choice == '2' else 3}] Analyzing content...")
    advisor = StrategyAdvisor()
    sample = results[0]['content'][:5000]
    analysis = advisor.analyze_and_recommend(sample, results[0]['url'])
    
    strategy = analysis['recommended_strategy']
    print(f"✓ Strategy: {strategy} (confidence: {analysis['confidence']:.0%})")
    print(f"✓ Reasoning: {analysis['reasoning']}")
    
    # Chunk content
    print(f"\n[{4 if choice == '2' else 3}/{4 if choice == '2' else 3}] Chunking...")
    chunker = ChunkingManager()
    
    all_chunks = []
    for page in results:
        chunks = chunker.chunk_text(
            page['content'],
            {'method': strategy, 'chunk_size': 1000},
            page['url']
        )
        all_chunks.extend(chunks)
    
    avg_size = sum(len(c.content) for c in all_chunks) / len(all_chunks) if all_chunks else 0
    print(f"✓ Created {len(all_chunks)} chunks")
    print(f"✓ Avg chunk size: {avg_size:.0f} chars")
    
    # Summary
    print("\n" + "=" * 80)
    print(f"SUCCESS: {len(results)} pages → {len(all_chunks)} chunks using {strategy}")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())