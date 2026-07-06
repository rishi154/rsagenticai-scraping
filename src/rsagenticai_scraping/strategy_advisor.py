"""
Intelligent chunking strategy advisor with explanations
"""
from typing import Dict, List, Any, Tuple
import re
from bs4 import BeautifulSoup

class StrategyAdvisor:
    """Analyzes content and recommends optimal chunking strategy with reasoning"""
    
    def recommend_strategy(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Recommend strategy from pre-computed analysis (for demo/testing)"""
        recommendation = self._recommend_strategy(analysis, "")
        return {
            'strategy': recommendation['strategy'],
            'confidence': recommendation['confidence'],
            'reasoning': recommendation['reasoning'],
            'chunk_size': recommendation['config'].get('chunk_size') or 
                         recommendation['config'].get('max_size') or 
                         recommendation['config'].get('base_chunk_size') or 1000
        }
    
    def analyze_and_recommend(self, sample_content: str, url: str = "") -> Dict[str, Any]:
        """Analyze content and recommend chunking strategy with explanation"""
        
        analysis = self._analyze_content_structure(sample_content)
        recommendation = self._recommend_strategy(analysis, url)
        
        return {
            'content_analysis': analysis,
            'recommended_strategy': recommendation['strategy'],
            'reasoning': recommendation['reasoning'],
            'confidence': recommendation['confidence'],
            'alternative_strategies': recommendation['alternatives'],
            'configuration': recommendation['config']
        }
    
    def _analyze_content_structure(self, content: str) -> Dict[str, Any]:
        """Analyze content structure and characteristics"""
        # Try to parse as HTML first
        try:
            soup = BeautifulSoup(content, 'html.parser')
            # Check if it's actually HTML (has tags)
            if soup.find():
                text_content = soup.get_text()
                html_headers = soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])
            else:
                # Plain text, not HTML
                text_content = content
                html_headers = []
        except:
            text_content = content
            html_headers = []
        
        # Simple header detection
        markdown_headers = len(re.findall(r'^#{1,6}\s+.+$', text_content, re.MULTILINE))
        has_headers = len(html_headers) > 0 or markdown_headers > 0
        header_count = len(html_headers) + markdown_headers
        
        analysis = {
            # Structure indicators
            'has_headers': has_headers,
            'header_count': header_count,
            'has_code_blocks': bool(re.search(r'```|    \w+|^\s{4,}\w+', text_content, re.MULTILINE)),
            'code_block_count': len(re.findall(r'```|^\s{4,}\w+', text_content, re.MULTILINE)),
            'has_tables': '|' in text_content and '-' in text_content,
            'table_count': text_content.count('|') // 10,  # Rough estimate
            'has_lists': bool(re.search(r'^[\s]*[-*•]\s+|^\s*\d+\.\s+', text_content, re.MULTILINE)),
            'list_count': len(re.findall(r'^[\s]*[-*•]\s+|^\s*\d+\.\s+', text_content, re.MULTILINE)),
            
            # Content characteristics
            'total_length': len(text_content),
            'paragraph_count': len(soup.find_all('p')),
            'avg_paragraph_length': self._calc_avg_paragraph_length(soup),
            'sentence_count': len(re.findall(r'[.!?]+', text_content)),
            'avg_sentence_length': self._calc_avg_sentence_length(text_content),
            
            # Content type indicators
            'is_api_docs': self._detect_api_docs(content),
            'is_tutorial': self._detect_tutorial(content),
            'is_reference': self._detect_reference(content),
            'is_narrative': self._detect_narrative(content),
            'has_markdown_syntax': self._detect_markdown(content)
        }
        
        return analysis
    
    def _recommend_strategy(self, analysis: Dict[str, Any], url: str) -> Dict[str, Any]:
        """Recommend chunking strategy based on analysis"""
        
        # Priority-based decision tree
        if analysis['is_api_docs']:
            return {
                'strategy': 'semantic',
                'confidence': 0.92,
                'reasoning': "API documentation detected. Semantic chunking preserves conceptual relationships between endpoints, parameters, and examples.",
                'config': {'similarity_threshold': 0.7, 'max_chunk_size': 1500},
                'alternatives': []
            }
        
        if analysis['has_code_blocks'] and analysis['code_block_count'] > 3:
            return {
                'strategy': 'code',
                'confidence': 0.9,
                'reasoning': f"High code content ({analysis['code_block_count']} blocks). Code-aware chunking preserves syntax.",
                'config': {'language': 'auto', 'max_chunk_size': 2000},
                'alternatives': []
            }
        
        if analysis['has_headers'] and analysis['header_count'] > 5:
            return {
                'strategy': 'markdown',
                'confidence': 0.85,
                'reasoning': f"Structured content with {analysis['header_count']} headers. Markdown chunking maintains hierarchy.",
                'config': {'max_size': 1500, 'header_levels': [1, 2, 3]},
                'alternatives': []
            }
        
        if analysis['avg_paragraph_length'] > 200:
            return {
                'strategy': 'semantic',
                'confidence': 0.75,
                'reasoning': f"Complex content (avg paragraph: {analysis['avg_paragraph_length']:.0f} chars). Semantic chunking preserves coherence.",
                'config': {'similarity_threshold': 0.7, 'max_chunk_size': 1800},
                'alternatives': []
            }
        
        return {
            'strategy': 'fixed_size',
            'confidence': 0.6,
            'reasoning': "Standard content. Fixed-size chunking for consistent results.",
            'config': {'chunk_size': 1000, 'overlap': 100, 'unit': 'chars'},
            'alternatives': []
        }
    
    def _calc_avg_paragraph_length(self, soup: BeautifulSoup) -> float:
        """Calculate average paragraph length"""
        paragraphs = soup.find_all('p')
        if not paragraphs:
            return 0
        lengths = [len(p.get_text()) for p in paragraphs]
        return sum(lengths) / len(lengths)
    
    def _calc_avg_sentence_length(self, text: str) -> float:
        """Calculate average sentence length in words"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return 0
        word_counts = [len(s.split()) for s in sentences]
        return sum(word_counts) / len(word_counts)
    
    def _detect_api_docs(self, content: str) -> bool:
        """Detect API documentation content"""
        api_indicators = ['endpoint', 'api', 'rest', 'json', 'response', 'request', 'authentication', 'authorization', 'token']
        content_lower = content.lower()
        matches = sum(1 for indicator in api_indicators if indicator in content_lower)
        return matches >= 4
    
    def _detect_tutorial(self, content: str) -> bool:
        """Detect tutorial/guide content"""
        tutorial_indicators = ['step', 'tutorial', 'guide', 'how to', 'getting started', 'example']
        content_lower = content.lower()
        return sum(1 for indicator in tutorial_indicators if indicator in content_lower) >= 2
    
    def _detect_reference(self, content: str) -> bool:
        """Detect reference documentation"""
        ref_indicators = ['reference', 'documentation', 'specification', 'manual']
        content_lower = content.lower()
        return any(indicator in content_lower for indicator in ref_indicators)
    
    def _detect_narrative(self, content: str) -> bool:
        """Detect narrative/article content"""
        narrative_indicators = ['article', 'blog', 'story', 'analysis', 'overview']
        content_lower = content.lower()
        return any(indicator in content_lower for indicator in narrative_indicators)
    
    def _detect_markdown(self, content: str) -> bool:
        """Detect markdown syntax"""
        md_patterns = [r'^#{1,6}\s', r'\*\*.*?\*\*', r'```.*?```', r'\[.*?\]\(.*?\)']
        return any(re.search(pattern, content, re.MULTILINE) for pattern in md_patterns)