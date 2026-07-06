"""
Environment-based configuration demo
"""
import os
import asyncio
import sys
sys.path.insert(0, 'c:/work/my-github-repos/rsagenticai-scraping/src')

from rsagenticai_scraping import ProductionScraper
from rsagenticai_scraping.site_crawler import SiteCrawler


async def main():
    # Configuration from environment variables
    max_pages = int(os.getenv('CRAWL_MAX_PAGES', '20'))
    max_depth = int(os.getenv('CRAWL_MAX_DEPTH', '2'))
    start_url = os.getenv('CRAWL_START_URL', 'https://developer.globalpay.com')
    
    print(f"Configuration from environment:")
    print(f"  Max pages: {max_pages}")
    print(f"  Max depth: {max_depth}")
    print(f"  Start URL: {start_url}")
    
    # Crawl with env config
    crawler = SiteCrawler(max_pages=max_pages, max_depth=max_depth)
    urls = await crawler.discover_urls(start_url)
    
    print(f"Discovered {len(urls)} URLs")
    
    # Scrape
    scraper = ProductionScraper()
    results = await scraper.scrape_urls(urls[:10])  # Limit for demo
    
    print(f"Scraped {len(results)} pages")


if __name__ == "__main__":
    # Usage: 
    # set CRAWL_MAX_PAGES=50
    # set CRAWL_MAX_DEPTH=3
    # python env_config_demo.py
    asyncio.run(main())