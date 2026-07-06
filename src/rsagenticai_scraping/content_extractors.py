"""
Generic content extractors for different content types
"""
import re
from typing import Dict, List, Any

class ContentExtractors:
    """Generic extractors that work across different domains"""
    
    @staticmethod
    def extract_api_endpoints(content: str) -> List[Dict[str, str]]:
        """Extract API endpoints from any documentation"""
        endpoints = []
        patterns = [
            r'(GET|POST|PUT|DELETE|PATCH)\s+(/[^\s\n]+)',
            r'(https?://[^\s]+/api/[^\s\n]+)',
            r'(/api/v?\d*/[^\s\n]+)'
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) >= 2:
                    endpoints.append({'method': match.group(1), 'path': match.group(2)})
                else:
                    endpoints.append({'method': 'GET', 'path': match.group(0)})
        
        return endpoints[:5]
    
    @staticmethod
    def extract_code_examples(content: str) -> List[Dict[str, str]]:
        """Extract code blocks from any content"""
        examples = []
        patterns = [
            r'```(\w+)?\n(.*?)\n```',
            r'<code[^>]*>(.*?)</code>',
            r'<pre[^>]*>(.*?)</pre>'
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, content, re.DOTALL)
            for match in matches:
                lang = match.group(1) if len(match.groups()) >= 2 else 'text'
                code = match.group(2) if len(match.groups()) >= 2 else match.group(1)
                
                if len(code.strip()) > 20:
                    examples.append({'language': lang or 'text', 'code': code.strip()[:500]})
        
        return examples[:3]
    
    @staticmethod
    def extract_error_codes(content: str) -> List[Dict[str, str]]:
        """Extract error codes and descriptions"""
        errors = []
        patterns = [
            r'(HTTP\s+)?(\d{3})\s*[-:]\s*([^\n]+)',
            r'Error\s+(\w+)\s*[-:]\s*([^\n]+)',
            r'(\w+Error)\s*[-:]\s*([^\n]+)'
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) >= 3:
                    errors.append({'code': match.group(2), 'description': match.group(3)})
                elif len(match.groups()) >= 2:
                    errors.append({'code': match.group(1), 'description': match.group(2)})
        
        return errors[:5]
    
    @staticmethod
    def extract_procedures(content: str) -> List[Dict[str, Any]]:
        """Extract step-by-step procedures"""
        procedures = []
        
        # Look for numbered steps
        step_pattern = r'(\d+)\.\s*([^\n]+(?:\n(?!\d+\.)[^\n]*)*)'
        matches = re.finditer(step_pattern, content, re.MULTILINE)
        
        current_procedure = []
        for match in matches:
            step_num = int(match.group(1))
            step_text = match.group(2).strip()
            
            if step_num == 1 and current_procedure:
                # New procedure starting
                procedures.append({'steps': current_procedure})
                current_procedure = []
            
            current_procedure.append({'number': step_num, 'text': step_text})
        
        if current_procedure:
            procedures.append({'steps': current_procedure})
        
        return procedures[:3]
    
    @staticmethod
    def apply_extractors(content: str, extractor_names: List[str]) -> Dict[str, Any]:
        """Apply multiple extractors to content"""
        extractors = {
            'api_endpoints': ContentExtractors.extract_api_endpoints,
            'code_examples': ContentExtractors.extract_code_examples,
            'error_codes': ContentExtractors.extract_error_codes,
            'procedures': ContentExtractors.extract_procedures
        }
        
        results = {}
        for name in extractor_names:
            if name in extractors:
                results[name] = extractors[name](content)
        
        return results