"""
Content type detection and structure analysis
"""
import re
from typing import Dict, List, Any
from urllib.parse import urlparse

class ContentDetector:
    """Detects content type and structure for adaptive processing"""
    
    def analyze_url(self, url: str) -> Dict[str, Any]:
        """Analyze URL to determine content type and scraping strategy"""
        parsed = urlparse(url)
        
        # File extension detection
        if url.endswith('.pdf'):
            return {'type': 'pdf', 'strategy': 'pdf_scraper'}
        elif url.endswith(('.doc', '.docx')):
            return {'type': 'document', 'strategy': 'word_scraper'}
        elif '/api/' in url or url.endswith('.json'):
            return {'type': 'api', 'strategy': 'api_scraper'}
        
        # Domain-based detection
        domain_patterns = {
            'github.com': {'type': 'static', 'strategy': 'static_web'},
            'stackoverflow.com': {'type': 'dynamic', 'strategy': 'dynamic_web'},
            'medium.com': {'type': 'dynamic', 'strategy': 'dynamic_web'},
            'docs.': {'type': 'documentation', 'strategy': 'static_web'}
        }
        
        for pattern, config in domain_patterns.items():
            if pattern in parsed.netloc:
                return config
        
        return {'type': 'web', 'strategy': 'static_web'}
    
    def analyze_html_structure(self, html: str) -> Dict[str, Any]:
        """Analyze HTML structure for chunking strategy"""
        # Check for headers in HTML
        has_html_headers = bool(re.search(r'<h[1-6]', html))
        
        structure = {
            'has_headers': has_html_headers,
            'has_tables': bool(re.search(r'<table', html)),
            'has_lists': bool(re.search(r'<[ou]l>', html)),
            'has_code': bool(re.search(r'<pre>|<code>', html)),
            'is_spa': 'ng-app' in html or 'react' in html.lower(),
            'article_content': bool(re.search(r'<article|class=".*content.*"', html))
        }
        
        # Recommend chunking strategy
        if structure['has_headers']:
            structure['chunking_strategy'] = 'markdown'
        elif structure['has_tables']:
            structure['chunking_strategy'] = 'table_aware'
        elif structure['has_code']:
            structure['chunking_strategy'] = 'code'
        else:
            structure['chunking_strategy'] = 'semantic'
            
        return structure
    
    def analyze_text_structure(self, text: str) -> Dict[str, Any]:
        """Analyze plain text structure for chunking strategy"""
        # Check for markdown-style headers
        markdown_headers = bool(re.search(r'^#{1,6}\s+.+$', text, re.MULTILINE))
        
        # Check for section patterns (common in documentation)
        section_patterns = [
            r'^[A-Z][A-Za-z\s]+:$',  # "Section Name:"
            r'^\d+\.\s+[A-Z]',       # "1. Section"
            r'^[A-Z][A-Z\s]+$',      # "ALL CAPS HEADER"
        ]
        has_sections = any(re.search(pattern, text, re.MULTILINE) for pattern in section_patterns)
        
        # Check for code blocks
        has_code = bool(re.search(r'```|    \w+|^\s{4,}\w+', text, re.MULTILINE))
        
        # Check for lists
        has_lists = bool(re.search(r'^[\s]*[-*•]\s+|^\s*\d+\.\s+', text, re.MULTILINE))
        
        structure = {
            'has_headers': markdown_headers or has_sections,
            'has_code': has_code,
            'has_lists': has_lists,
            'avg_line_length': len(text) / max(text.count('\n'), 1),
            'paragraph_count': len([p for p in text.split('\n\n') if p.strip()])
        }
        
        # Recommend chunking strategy based on text analysis
        if markdown_headers:
            structure['chunking_strategy'] = 'markdown'
        elif has_sections:
            structure['chunking_strategy'] = 'paragraph'
        elif has_code:
            structure['chunking_strategy'] = 'code'
        else:
            structure['chunking_strategy'] = 'semantic'
        
        return structure