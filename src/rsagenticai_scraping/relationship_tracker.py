"""
Cross-page relationship tracking and content linking
"""
from typing import Dict, List, Any, Set, Tuple
import re
from collections import defaultdict
import hashlib

class RelationshipTracker:
    """Tracks relationships between content across multiple pages"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.content_graph = defaultdict(set)  # content_id -> related_content_ids
        self.entity_pages = defaultdict(set)   # entity -> page_urls
        self.cross_references = defaultdict(list)  # page -> references to other pages
        self.content_signatures = {}  # content_hash -> full_content
        
    def analyze_relationships(self, all_scraped_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze relationships across all scraped pages"""
        # Extract entities and cross-references
        for page_data in all_scraped_data:
            url = page_data.get('url', '')
            content = page_data.get('content', {})
            
            # Extract named entities (simple approach)
            entities = self._extract_entities(content)
            for entity in entities:
                self.entity_pages[entity].add(url)
            
            # Find cross-references
            cross_refs = self._find_cross_references(content, url)
            self.cross_references[url].extend(cross_refs)
            
            # Create content signatures for similarity matching
            self._create_content_signatures(content, url)
        
        # Build relationship graph
        relationships = self._build_relationship_graph()
        
        return {
            'entity_distribution': dict(self.entity_pages),
            'cross_references': dict(self.cross_references),
            'content_clusters': relationships['clusters'],
            'related_pages': relationships['related_pages'],
            'scattered_topics': self._find_scattered_topics()
        }
    
    def _extract_entities(self, content: Any) -> Set[str]:
        """Extract named entities and key terms"""
        entities = set()
        
        # Handle string content
        if isinstance(content, str):
            full_text = content
        else:
            text_parts = []
            text_parts.extend(content.get('paragraphs', []))
            text_parts.extend(content.get('headings', []))
            full_text = ' '.join(text_parts)
        
        # Simple entity extraction patterns
        patterns = [
            r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # Person names
            r'\b[A-Z]{2,}\b',                 # Acronyms
            r'\b\d{4}\b',                     # Years
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:API|SDK|Framework|Library|Protocol)\b'  # Tech terms
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, full_text)
            entities.update(matches)
        
        # Extract from headings (likely important topics)
        if isinstance(content, dict):
            for heading in content.get('headings', []):
                if len(heading.split()) <= 4:  # Short headings are likely topics
                    entities.add(heading.strip())
        
        return entities
    
    def _find_cross_references(self, content: Any, current_url: str) -> List[Dict[str, Any]]:
        """Find references to other pages/sections"""
        references = []
        
        # Look for explicit references in text
        if isinstance(content, str):
            text_parts = [content]
        else:
            text_parts = content.get('paragraphs', [])
        
        for text in text_parts:
            # Find "see page X", "refer to chapter Y" patterns
            ref_patterns = [
                r'see\s+(?:page|chapter|section)\s+(\d+)',
                r'refer\s+to\s+(?:page|chapter|section)\s+(\d+)',
                r'(?:page|chapter|section)\s+(\d+)',
                r'as\s+(?:mentioned|discussed)\s+in\s+(?:page|chapter|section)\s+(\d+)'
            ]
            
            for pattern in ref_patterns:
                matches = re.finditer(pattern, text.lower())
                for match in matches:
                    references.append({
                        'type': 'page_reference',
                        'target': match.group(1),
                        'context': text[max(0, match.start()-50):match.end()+50],
                        'source_url': current_url
                    })
        
        # Look for links to other pages
        if isinstance(content, dict):
            for link in content.get('links', []):
                href = link.get('href', '')
                if href and not href.startswith('#') and not href.startswith('http'):
                    references.append({
                        'type': 'internal_link',
                        'target': href,
                        'text': link.get('text', ''),
                        'source_url': current_url
                    })
        
        return references
    
    def _create_content_signatures(self, content: Any, url: str):
        """Create content signatures for similarity matching"""
        if not isinstance(content, dict):
            return
            
        # Heading signature
        headings = ' '.join(content.get('headings', []))
        if headings:
            heading_hash = hashlib.md5(headings.encode()).hexdigest()[:8]
            self.content_signatures[f"heading_{heading_hash}"] = {
                'content': headings,
                'type': 'heading',
                'url': url
            }
        
        # Table signature (if tables contain similar data)
        for i, table in enumerate(content.get('tables', [])):
            if table.get('headers'):
                table_sig = ' '.join(table['headers'])
                table_hash = hashlib.md5(table_sig.encode()).hexdigest()[:8]
                self.content_signatures[f"table_{table_hash}"] = {
                    'content': table,
                    'type': 'table',
                    'url': url,
                    'table_index': i
                }
    
    def _build_relationship_graph(self) -> Dict[str, Any]:
        """Build graph of related content"""
        clusters = defaultdict(list)
        related_pages = defaultdict(set)
        
        # Group pages by shared entities
        for entity, pages in self.entity_pages.items():
            if len(pages) > 1:  # Entity appears on multiple pages
                page_list = list(pages)
                clusters[entity] = page_list
                
                # Mark pages as related
                for i, page1 in enumerate(page_list):
                    for page2 in page_list[i+1:]:
                        related_pages[page1].add(page2)
                        related_pages[page2].add(page1)
        
        return {
            'clusters': dict(clusters),
            'related_pages': {k: list(v) for k, v in related_pages.items()}
        }
    
    def _find_scattered_topics(self) -> List[Dict[str, Any]]:
        """Find topics scattered across many pages"""
        scattered = []
        
        for entity, pages in self.entity_pages.items():
            if len(pages) >= 3:  # Topic appears on 3+ pages
                scattered.append({
                    'topic': entity,
                    'page_count': len(pages),
                    'pages': list(pages),
                    'scatter_score': len(pages) / 10.0  # Normalize score
                })
        
        # Sort by scatter score
        return sorted(scattered, key=lambda x: x['scatter_score'], reverse=True)
    
    def create_linked_chunks(self, chunks: List[Dict[str, Any]], relationships: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create chunks with cross-page relationship metadata"""
        enhanced_chunks = []
        
        for chunk in chunks:
            source_url = chunk.get('source_file', '')
            
            # Add relationship metadata
            chunk_metadata = chunk.get('metadata', {}).copy()
            
            # Add related pages
            related_pages = relationships.get('related_pages', {}).get(source_url, [])
            if related_pages:
                chunk_metadata['related_pages'] = related_pages
            
            # Add scattered topic info
            chunk_content = chunk.get('content', '')
            for topic_info in relationships.get('scattered_topics', []):
                if topic_info['topic'].lower() in chunk_content.lower():
                    chunk_metadata['scattered_topic'] = {
                        'topic': topic_info['topic'],
                        'appears_on_pages': topic_info['page_count'],
                        'other_pages': [p for p in topic_info['pages'] if p != source_url]
                    }
                    break
            
            # Add cross-references
            cross_refs = relationships.get('cross_references', {}).get(source_url, [])
            if cross_refs:
                chunk_metadata['cross_references'] = cross_refs
            
            enhanced_chunk = chunk.copy()
            enhanced_chunk['metadata'] = chunk_metadata
            enhanced_chunks.append(enhanced_chunk)
        
        return enhanced_chunks