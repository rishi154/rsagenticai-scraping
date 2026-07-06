"""
Configurable depth-based web crawler
"""
from typing import Dict, List, Set, Any
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup

class DepthCrawler:
    """Crawls websites with configurable depth limits"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.max_depth = self.config.get('max_depth', 2)
        self.max_pages = self.config.get('max_pages', 50)
        self.same_domain_only = self.config.get('same_domain_only', True)
        self.exclude_patterns = self.config.get('exclude_patterns', [
            '/search', '/login', '/register', '/cart', '/checkout',
            '.pdf', '.jpg', '.png', '.gif', '.css', '.js'
        ])
        
    def discover_urls(self, start_urls: List[str]) -> Dict[str, Any]:
        """Discover URLs up to specified depth"""
        discovered = {}
        visited = set()
        
        for start_url in start_urls:
            domain = urlparse(start_url).netloc
            urls_by_depth = self._crawl_depth(start_url, domain, visited)
            discovered[start_url] = urls_by_depth
            
        return {
            'discovered_urls': discovered,
            'crawl_plan': self._create_crawl_plan(discovered),
            'total_urls': sum(len(urls) for depth_urls in discovered.values() for urls in depth_urls.values())
        }
    
    def _crawl_depth(self, start_url: str, domain: str, visited: Set[str]) -> Dict[int, List[str]]:
        """Crawl URLs by depth level"""
        urls_by_depth = {0: [start_url]}
        current_level = [start_url]
        visited.add(start_url)
        
        for depth in range(1, self.max_depth + 1):
            next_level = []
            
            for url in current_level:
                if len(visited) >= self.max_pages:
                    break
                    
                try:
                    links = self._extract_links(url, domain)
                    for link in links:
                        if link not in visited and len(visited) < self.max_pages:
                            visited.add(link)
                            next_level.append(link)
                except:
                    continue
            
            if next_level:
                urls_by_depth[depth] = next_level
                current_level = next_level
            else:
                break
                
        return urls_by_depth
    
    def _extract_links(self, url: str, domain: str) -> List[str]:
        """Extract valid links from a page"""
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            links = []
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                full_url = urljoin(url, href)
                
                if self._is_valid_url(full_url, domain):
                    links.append(full_url)
                    
            return links[:20]  # Limit links per page
            
        except:
            return []
    
    def _is_valid_url(self, url: str, domain: str) -> bool:
        """Check if URL should be crawled"""
        parsed = urlparse(url)
        
        # Same domain check
        if self.same_domain_only and parsed.netloc != domain:
            return False
            
        # Exclude patterns
        for pattern in self.exclude_patterns:
            if pattern in url:
                return False
                
        # Valid schemes
        if parsed.scheme not in ['http', 'https']:
            return False
            
        return True
    
    def _create_crawl_plan(self, discovered: Dict[str, Dict[int, List[str]]]) -> Dict[str, Any]:
        """Create execution plan showing what will be crawled"""
        plan = {
            'depth_breakdown': {},
            'total_by_depth': {},
            'estimated_time': 0
        }
        
        all_depths = set()
        for site_urls in discovered.values():
            all_depths.update(site_urls.keys())
        
        for depth in sorted(all_depths):
            urls_at_depth = []
            for site_urls in discovered.values():
                urls_at_depth.extend(site_urls.get(depth, []))
            
            plan['depth_breakdown'][depth] = {
                'count': len(urls_at_depth),
                'examples': urls_at_depth[:3],
                'description': self._get_depth_description(depth)
            }
            plan['total_by_depth'][depth] = len(urls_at_depth)
        
        # Estimate time (2 seconds per page)
        total_urls = sum(plan['total_by_depth'].values())
        plan['estimated_time'] = f"{total_urls * 2} seconds ({total_urls * 2 / 60:.1f} minutes)"
        
        return plan
    
    def _get_depth_description(self, depth: int) -> str:
        """Get description for depth level"""
        descriptions = {
            0: "Starting pages (provided URLs)",
            1: "Direct links from starting pages",
            2: "Links found 2 levels deep",
            3: "Links found 3 levels deep",
            4: "Links found 4 levels deep"
        }
        return descriptions.get(depth, f"Links found {depth} levels deep")