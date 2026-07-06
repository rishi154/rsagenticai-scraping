"""
Simple site crawler for discovering URLs
"""
import asyncio
from typing import Set, List
from urllib.parse import urljoin, urlparse
from .core_scraper import WebScraper


class SiteCrawler:
    """Simple crawler to discover URLs on a site"""
    
    def __init__(self, max_pages: int = 50, max_depth: int = 3):
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.scraper = WebScraper()
        
    async def discover_urls(self, start_url: str) -> List[str]:
        """Discover URLs by crawling from start_url"""
        domain = urlparse(start_url).netloc
        discovered = set([start_url])
        to_crawl = [(start_url, 0)]  # (url, depth)
        
        while to_crawl and len(discovered) < self.max_pages:
            url, depth = to_crawl.pop(0)
            
            if depth >= self.max_depth:
                continue
                
            try:
                # Get page content
                result = await self.scraper.scrape(url)
                
                # Extract links from content
                links = self._extract_links(result['content'], url, domain)
                
                for link in links:
                    if link not in discovered and len(discovered) < self.max_pages:
                        discovered.add(link)
                        to_crawl.append((link, depth + 1))
                        
                print(f"Discovered: {url} (depth {depth}) -> {len(links)} links")
                if links:
                    for link in list(links)[:5]:
                        print(f"  -> {link}")
                else:
                    print(f"  No links found in content")
                
            except Exception as e:
                print(f"Failed to crawl {url}: {e}")
                continue
        
        return list(discovered)
    
    def _extract_links(self, content: str, base_url: str, domain: str) -> Set[str]:
        """Extract same-domain links from content"""
        from bs4 import BeautifulSoup
        import re
        
        links = set()
        
        # Try to parse as HTML first
        try:
            soup = BeautifulSoup(content, 'html.parser')
            
            # Extract from <a> tags
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if href and not href.startswith(('#', 'javascript:', 'mailto:')):
                    full_url = urljoin(base_url, href)
                    if urlparse(full_url).netloc == domain:
                        clean_url = full_url.split('#')[0].split('?')[0]
                        if clean_url and clean_url != base_url:
                            links.add(clean_url)
        except:
            pass
        
        # Also try regex for URLs in text (for SPAs)
        url_patterns = [
            rf'https?://{re.escape(domain)}/[^\s"\'>]+',
            r'/[a-zA-Z0-9/_-]+'
        ]
        
        for pattern in url_patterns:
            matches = re.findall(pattern, content)
            for match in matches[:10]:
                if not match.startswith(('#', 'javascript:', 'mailto:')):
                    full_url = urljoin(base_url, match)
                    if urlparse(full_url).netloc == domain:
                        clean_url = full_url.split('#')[0].split('?')[0]
                        if clean_url and clean_url != base_url and len(clean_url) > len(base_url):
                            links.add(clean_url)
        
        # Fallback: Add common documentation paths if no links found
        if not links and 'developer.' in domain:
            print(f"  Using fallback paths for developer site")
            common_paths = [
                '/api', '/docs', '/getting-started', '/guides', '/reference',
                '/authentication', '/webhooks', '/sdks', '/examples'
            ]
            for path in common_paths:
                test_url = urljoin(base_url, path)
                if test_url != base_url:
                    links.add(test_url)
            print(f"  Added {len(links)} fallback URLs")
        
        return links