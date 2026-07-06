"""
Performance optimization for scraping operations
"""
import asyncio
import aiohttp
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Optional
import time
import hashlib
from dataclasses import dataclass

@dataclass
class CacheEntry:
    content: str
    timestamp: float
    etag: Optional[str] = None
    last_modified: Optional[str] = None

class PerformanceOptimizer:
    """Optimizes scraping performance through caching, async, and batching"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.cache = {}
        self.cache_ttl = self.config.get('cache_ttl', 3600)  # 1 hour
        self.max_concurrent = self.config.get('max_concurrent', 10)
        self.batch_size = self.config.get('batch_size', 20)
        
    async def scrape_urls_async(self, urls: List[str]) -> List[Dict[str, Any]]:
        """Async scraping with connection pooling"""
        connector = aiohttp.TCPConnector(limit=self.max_concurrent)
        timeout = aiohttp.ClientTimeout(total=30)
        
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            tasks = [self._scrape_single_async(session, url) for url in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
        return [r for r in results if not isinstance(r, Exception)]
    
    async def _scrape_single_async(self, session: aiohttp.ClientSession, url: str) -> Dict[str, Any]:
        """Scrape single URL with caching"""
        # Check cache first
        cache_key = hashlib.md5(url.encode()).hexdigest()
        if self._is_cached(cache_key):
            return {'url': url, 'content': self.cache[cache_key].content, 'cached': True}
        
        try:
            headers = {}
            if cache_key in self.cache:
                entry = self.cache[cache_key]
                if entry.etag:
                    headers['If-None-Match'] = entry.etag
                if entry.last_modified:
                    headers['If-Modified-Since'] = entry.last_modified
            
            async with session.get(url, headers=headers) as response:
                if response.status == 304:  # Not modified
                    return {'url': url, 'content': self.cache[cache_key].content, 'cached': True}
                
                content = await response.text()
                
                # Cache with metadata
                self.cache[cache_key] = CacheEntry(
                    content=content,
                    timestamp=time.time(),
                    etag=response.headers.get('ETag'),
                    last_modified=response.headers.get('Last-Modified')
                )
                
                return {'url': url, 'content': content, 'cached': False}
                
        except Exception as e:
            return {'url': url, 'error': str(e)}
    
    def scrape_urls_parallel(self, urls: List[str]) -> List[Dict[str, Any]]:
        """Thread-based parallel scraping for CPU-bound tasks"""
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            # Submit in batches to avoid overwhelming
            for i in range(0, len(urls), self.batch_size):
                batch = urls[i:i + self.batch_size]
                futures = [executor.submit(self._scrape_single_sync, url) for url in batch]
                
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=30)
                        results.append(result)
                    except Exception as e:
                        results.append({'error': str(e)})
        
        return results
    
    def _scrape_single_sync(self, url: str) -> Dict[str, Any]:
        """Synchronous scraping with caching"""
        import requests
        
        cache_key = hashlib.md5(url.encode()).hexdigest()
        if self._is_cached(cache_key):
            return {'url': url, 'content': self.cache[cache_key].content, 'cached': True}
        
        try:
            response = requests.get(url, timeout=10)
            content = response.text
            
            self.cache[cache_key] = CacheEntry(
                content=content,
                timestamp=time.time()
            )
            
            return {'url': url, 'content': content, 'cached': False}
            
        except Exception as e:
            return {'url': url, 'error': str(e)}
    
    def _is_cached(self, cache_key: str) -> bool:
        """Check if content is cached and valid"""
        if cache_key not in self.cache:
            return False
        
        entry = self.cache[cache_key]
        return (time.time() - entry.timestamp) < self.cache_ttl
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get caching and performance statistics"""
        total_entries = len(self.cache)
        valid_entries = sum(1 for entry in self.cache.values() 
                          if (time.time() - entry.timestamp) < self.cache_ttl)
        
        return {
            'cache_entries': total_entries,
            'valid_cache_entries': valid_entries,
            'cache_hit_rate': valid_entries / total_entries if total_entries > 0 else 0,
            'max_concurrent': self.max_concurrent,
            'batch_size': self.batch_size
        }