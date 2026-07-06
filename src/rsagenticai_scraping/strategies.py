"""
Adaptive scraping strategies for different content types

Note: StaticWebScraper and DynamicWebScraper are deprecated.
Use ScrapingAgent from rsagenticai_scraping instead, which provides
AI-powered planning and adaptive execution.
"""
import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import requests
from bs4 import BeautifulSoup


class BaseScraper(ABC):
    """Abstract base class for scraping strategies."""
    @abstractmethod
    def scrape(self, source: str, config: Dict[str, Any]) -> Dict[str, Any]:
        pass


# Backwards compatibility alias
ScrapingStrategy = BaseScraper


class StaticWebScraper(BaseScraper):
    """For static HTML content.

    .. deprecated::
        Use `ScrapingAgent` instead, which handles both static and dynamic
        content with AI-powered planning.
    """

    def __init__(self):
        warnings.warn(
            "StaticWebScraper is deprecated. Use ScrapingAgent instead, "
            "which handles both static and dynamic content with AI-powered planning.",
            DeprecationWarning,
            stacklevel=2
        )

    def scrape(self, url: str, config: Dict[str, Any]) -> Dict[str, Any]:
        response = requests.get(url, timeout=config.get('timeout', 30))
        soup = BeautifulSoup(response.content, 'html.parser')
        return self._scrape_html_content(str(soup), url)
    
    def _scrape_html_content(self, html: str, url: str) -> Dict[str, Any]:
        """Process HTML content (used by both static and dynamic scrapers)"""
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove only noise elements, keep structural elements for intelligent processing
        for tag in soup(['script', 'style']):
            tag.decompose()
        
        # Extract structured content
        content = {
            'title': soup.title.string if soup.title else '',
            'headings': [h.get_text().strip() for h in soup.find_all(['h1', 'h2', 'h3'])],
            'paragraphs': [p.get_text().strip() for p in soup.find_all('p') if p.get_text().strip()],
            'lists': [self._extract_list(ul) for ul in soup.find_all(['ul', 'ol'])],
            'tables': [self._extract_table(table) for table in soup.find_all('table')],
            'links': [{'text': a.get_text(), 'href': a.get('href')} for a in soup.find_all('a', href=True)]
        }
        
        return {'content': content, 'raw_html': html, 'url': url}
    
    def _extract_list(self, list_elem) -> Dict[str, Any]:
        return {
            'type': list_elem.name,
            'items': [li.get_text().strip() for li in list_elem.find_all('li')]
        }
    
    def _extract_table(self, table) -> Dict[str, Any]:
        rows = []
        for tr in table.find_all('tr'):
            row = [td.get_text().strip() for td in tr.find_all(['td', 'th'])]
            if row:
                rows.append(row)
        return {'headers': rows[0] if rows else [], 'data': rows[1:] if len(rows) > 1 else []}

class DynamicWebScraper(BaseScraper):
    """For JavaScript-heavy dynamic content with enhanced rendering.

    .. deprecated::
        Use `ScrapingAgent` instead, which handles both static and dynamic
        content with AI-powered planning and automatic strategy selection.
    """

    def __init__(self):
        warnings.warn(
            "DynamicWebScraper is deprecated. Use ScrapingAgent instead, "
            "which handles both static and dynamic content with AI-powered planning.",
            DeprecationWarning,
            stacklevel=2
        )
        from .js_renderer import JSRenderer
        self.js_renderer = JSRenderer()
    
    def scrape(self, url: str, config: Dict[str, Any]) -> Dict[str, Any]:
        # First check if JS rendering is needed
        try:
            import requests
            response = requests.get(url, timeout=10)
            spa_detection = self.js_renderer.detect_spa_patterns(response.text)
            
            if spa_detection['needs_js_rendering']:
                return self._scrape_with_js(url, config)
            else:
                # Use static scraper for non-SPA content
                return StaticWebScraper().scrape(url, config)
                
        except Exception:
            # Fallback to JS rendering if detection fails
            return self._scrape_with_js(url, config)
    
    def _scrape_with_js(self, url: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """Scrape using JavaScript rendering"""
        import asyncio
        import nest_asyncio
        
        # Configure renderer
        self.js_renderer.wait_for_selectors = config.get('wait_for_selectors', [])
        self.js_renderer.render_timeout = config.get('render_timeout', 30)
        
        # Handle nested event loops
        try:
            loop = asyncio.get_running_loop()
            # Already in async context - use nest_asyncio
            nest_asyncio.apply()
            rendered = loop.run_until_complete(self.js_renderer.render_page_async(url))
        except RuntimeError:
            # No running loop - create new one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            rendered = loop.run_until_complete(self.js_renderer.render_page_async(url))
        
        if not rendered.get('success'):
            # Fallback to static scraping
            return StaticWebScraper().scrape(url, config)
        
        # Process rendered HTML
        static_scraper = StaticWebScraper()
        result = static_scraper._scrape_html_content(rendered['html'], url)
        result['rendered_with'] = rendered.get('rendered_with', 'unknown')
        result['is_dynamic'] = True
        
        return result

class PDFScraper(BaseScraper):
    """For PDF documents."""
    
    def scrape(self, file_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
        try:
            import PyPDF2
            
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                
                content = {
                    'pages': [],
                    'metadata': reader.metadata,
                    'page_count': len(reader.pages)
                }
                
                for i, page in enumerate(reader.pages):
                    text = page.extract_text()
                    content['pages'].append({
                        'page_num': i + 1,
                        'text': text,
                        'tables': self._extract_pdf_tables(text)
                    })
                
                return {'content': content, 'source': file_path}
                
        except ImportError:
            return {'error': 'PyPDF2 not installed', 'content': None}
    
    def _extract_pdf_tables(self, text: str) -> List[List[str]]:
        # Simple table detection in PDF text
        lines = text.split('\n')
        tables = []
        current_table = []
        
        for line in lines:
            # Detect table-like structure (multiple spaces/tabs)
            if len(line.split()) > 2 and '  ' in line:
                current_table.append(line.split())
            else:
                if current_table:
                    tables.append(current_table)
                    current_table = []
        
        return tables

class WordDocScraper(BaseScraper):
    """For Word documents."""
    
    def scrape(self, file_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
        try:
            from docx import Document
            
            doc = Document(file_path)
            
            content = {
                'paragraphs': [p.text for p in doc.paragraphs if p.text.strip()],
                'tables': [],
                'headers': []
            }
            
            # Extract tables
            for table in doc.tables:
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(row_data)
                content['tables'].append(table_data)
            
            # Extract headers (basic detection)
            for para in doc.paragraphs:
                if para.style.name.startswith('Heading'):
                    content['headers'].append({
                        'level': para.style.name,
                        'text': para.text
                    })
            
            return {'content': content, 'source': file_path}
            
        except ImportError:
            return {'error': 'python-docx not installed', 'content': None}

class APIContentScraper(BaseScraper):
    """For API endpoints and JSON content."""
    
    def scrape(self, url: str, config: Dict[str, Any]) -> Dict[str, Any]:
        headers = config.get('headers', {})
        response = requests.get(url, headers=headers, timeout=config.get('timeout', 30))
        
        if response.headers.get('content-type', '').startswith('application/json'):
            data = response.json()
            return {
                'content': self._flatten_json(data),
                'raw_data': data,
                'url': url
            }
        else:
            return {'content': response.text, 'url': url}
    
    def _flatten_json(self, data: Any, prefix: str = '') -> Dict[str, Any]:
        """Flatten nested JSON for easier processing"""
        result = {}
        
        if isinstance(data, dict):
            for key, value in data.items():
                new_key = f"{prefix}.{key}" if prefix else key
                if isinstance(value, (dict, list)):
                    result.update(self._flatten_json(value, new_key))
                else:
                    result[new_key] = str(value)
        elif isinstance(data, list):
            for i, item in enumerate(data):
                new_key = f"{prefix}[{i}]"
                result.update(self._flatten_json(item, new_key))
        
        return result