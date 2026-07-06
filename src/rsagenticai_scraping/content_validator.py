"""
Content quality validation and filtering
"""
import re
from typing import Dict, List, Any, Set
from bs4 import BeautifulSoup

class ContentValidator:
    """Validates and filters scraped content quality"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.min_content_length = self.config.get('min_content_length', 100)
        self.max_content_length = self.config.get('max_content_length', 50000)
        self.spam_patterns = self.config.get('spam_patterns', [
            r'click here', r'buy now', r'limited time', r'act fast',
            r'free trial', r'sign up now', r'download now'
        ])
        
    def validate_content(self, scraped_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and score content quality"""
        content = scraped_data.get('content', {})
        
        validation = {
            'is_valid': True,
            'quality_score': 0.0,
            'issues': [],
            'filtered_content': content
        }
        
        # Length validation
        text_content = self._extract_text_content(content)
        if len(text_content) < self.min_content_length:
            validation['issues'].append('content_too_short')
            validation['is_valid'] = False
        elif len(text_content) > self.max_content_length:
            validation['issues'].append('content_too_long')
        
        # Content quality checks
        validation['quality_score'] = self._calculate_quality_score(content, text_content)
        
        # Spam detection
        if self._detect_spam(text_content):
            validation['issues'].append('spam_detected')
            validation['quality_score'] *= 0.5
        
        # Filter low-quality content
        if validation['quality_score'] < 0.3:
            validation['is_valid'] = False
            validation['issues'].append('low_quality')
        
        return validation
    
    def _extract_text_content(self, content: Any) -> str:
        """Extract all text content for analysis"""
        if isinstance(content, str):
            return content
            
        text_parts = []
        if isinstance(content, dict):
            text_parts.extend(content.get('paragraphs', []))
            text_parts.extend(content.get('headings', []))
            
            for list_item in content.get('lists', []):
                text_parts.extend(list_item.get('items', []))
                
            for table in content.get('tables', []):
                for row in table.get('data', []):
                    text_parts.extend(row)
        
        return ' '.join(str(part) for part in text_parts)
    
    def _calculate_quality_score(self, content: Any, text: str) -> float:
        """Calculate content quality score (0-1)"""
        score = 0.5  # Base score
        
        # Structure indicators (positive)
        if isinstance(content, dict):
            if content.get('headings'):
                score += 0.1
            if content.get('lists'):
                score += 0.1
            if content.get('tables'):
                score += 0.1
        
        # Text quality indicators
        sentences = len(re.findall(r'[.!?]+', text))
        words = len(text.split())
        
        if words > 0:
            avg_sentence_length = words / max(sentences, 1)
            if 10 <= avg_sentence_length <= 25:  # Good sentence length
                score += 0.1
            
            # Vocabulary diversity
            unique_words = len(set(text.lower().split()))
            diversity = unique_words / words if words > 0 else 0
            if diversity > 0.3:
                score += 0.1
        
        return min(score, 1.0)
    
    def _detect_spam(self, text: str) -> bool:
        """Detect spam patterns in content"""
        text_lower = text.lower()
        spam_count = sum(1 for pattern in self.spam_patterns 
                        if re.search(pattern, text_lower))
        
        # Consider spam if multiple patterns found
        return spam_count >= 2