"""
Core scraper with reliable async/await handling and proper error management
"""
import asyncio
import logging
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod


class ScrapingError(Exception):
    """Custom exception for scraping errors"""
    pass


class BaseScraper(ABC):
    """Base scraper interface"""
    
    @abstractmethod
    async def scrape(self, url: str) -> Dict[str, Any]:
        """Scrape a single URL"""
        pass


class WebScraper(BaseScraper):
    """Reliable web scraper with proper async handling"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
    async def scrape(self, url: str) -> Dict[str, Any]:
        """Scrape a single URL with proper error handling"""
        try:
            # Try Playwright first
            return await self._scrape_with_playwright(url)
        except ImportError:
            self.logger.warning("Playwright not available, falling back to requests")
            return await self._scrape_with_requests(url)
        except Exception as e:
            self.logger.error(f"Failed to scrape {url}: {e}")
            raise ScrapingError(f"Scraping failed for {url}: {e}")
    
    async def scrape_multiple(self, urls: List[str]) -> List[Dict[str, Any]]:
        """Scrape multiple URLs with duplicate detection"""
        results = []
        seen_content = set()
        
        for url in urls:
            try:
                result = await self.scrape(url)
                
                # Simple duplicate detection by content hash
                import hashlib
                content_hash = hashlib.md5(result['content'].encode()).hexdigest()
                
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    results.append(result)
                    self.logger.info(f"Scraped {url}: {len(result['content'])} chars")
                else:
                    self.logger.info(f"Skipped duplicate content: {url}")
                    
            except ScrapingError as e:
                self.logger.error(str(e))
                continue
                
        return results
    
    async def _scrape_with_playwright(self, url: str) -> Dict[str, Any]:
        """Scrape using Playwright with proper async handling"""
        from playwright.async_api import async_playwright
        from bs4 import BeautifulSoup
        
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until='domcontentloaded', timeout=30000)
                await page.wait_for_timeout(2000)
                
                html = await page.content()
                content = self._extract_content(html)
                
                return {
                    'url': url,
                    'content': content,
                    'length': len(content),
                    'method': 'playwright'
                }
            finally:
                await browser.close()
    
    async def _scrape_with_requests(self, url: str) -> Dict[str, Any]:
        """Fallback scraping with requests"""
        import aiohttp
        from bs4 import BeautifulSoup
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=30) as response:
                html = await response.text()
                content = self._extract_content(html)
                
                return {
                    'url': url,
                    'content': content,
                    'length': len(content),
                    'method': 'requests'
                }
    
    def _extract_content(self, html: str) -> str:
        """Extract clean text content from HTML"""
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove noise elements
        noise_tags = ['script', 'style', 'nav', 'footer', 'header']
        for tag in soup(noise_tags):
            tag.decompose()
        
        # Remove navigation elements by common patterns
        nav_selectors = [
            '[class*="nav"]',
            '[class*="menu"]', 
            '[class*="sidebar"]',
            '[id*="nav"]',
            '[id*="menu"]'
        ]
        
        for selector in nav_selectors:
            try:
                for elem in soup.select(selector):
                    elem.decompose()
            except:
                continue
        
        # Extract clean text
        text = soup.get_text(separator='\n', strip=True)
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        return '\n'.join(lines)


class PDFScraper(BaseScraper):
    """Simple PDF scraper"""
    
    async def scrape(self, file_path: str) -> Dict[str, Any]:
        """Extract text from PDF"""
        try:
            import PyPDF2
            
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ''
                for page in reader.pages:
                    text += page.extract_text() + '\n'
                
                return {
                    'url': file_path,
                    'content': text.strip(),
                    'length': len(text),
                    'method': 'pdf'
                }
        except ImportError:
            raise ScrapingError("PyPDF2 not installed for PDF scraping")
        except Exception as e:
            raise ScrapingError(f"PDF scraping failed: {e}")


class ScraperFactory:
    """Factory for creating appropriate scrapers"""
    
    @staticmethod
    def create_scraper(url_or_path: str, config: Optional[Dict[str, Any]] = None) -> BaseScraper:
        """Create appropriate scraper based on input"""
        if url_or_path.lower().endswith('.pdf'):
            return PDFScraper()
        elif url_or_path.startswith(('http://', 'https://')):
            return WebScraper(config)
        else:
            raise ValueError(f"Unsupported input type: {url_or_path}")