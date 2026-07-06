"""
Configurable domain profiles for different site types
"""
from typing import Dict, List, Any

class DomainProfiles:
    """Pre-configured profiles for common site types"""
    
    @staticmethod
    def get_profile(site_type: str) -> Dict[str, Any]:
        """Get configuration profile for site type"""
        
        profiles = {
            'api_documentation': {
                'crawl_config': {
                    'max_depth': 3,
                    'max_pages': 150,
                    'exclude_patterns': ['/blog/', '/news/', '/press/', '/contact/']
                },
                'priority_patterns': ['/api/', '/reference/', '/integration/', '/sdk/'],
                'content_extractors': ['api_endpoints', 'code_examples', 'error_codes'],
                'chunking_strategy': 'code_aware'
            },
            
            'e_commerce': {
                'crawl_config': {
                    'max_depth': 2,
                    'max_pages': 100,
                    'exclude_patterns': ['/cart/', '/checkout/', '/account/']
                },
                'priority_patterns': ['/products/', '/categories/', '/help/'],
                'content_extractors': ['product_info', 'pricing', 'specifications'],
                'chunking_strategy': 'semantic'
            },
            
            'knowledge_base': {
                'crawl_config': {
                    'max_depth': 4,
                    'max_pages': 200,
                    'exclude_patterns': ['/search/', '/login/']
                },
                'priority_patterns': ['/docs/', '/help/', '/guide/', '/tutorial/'],
                'content_extractors': ['procedures', 'troubleshooting', 'faqs'],
                'chunking_strategy': 'markdown'
            },
            
            'news_media': {
                'crawl_config': {
                    'max_depth': 2,
                    'max_pages': 50,
                    'exclude_patterns': ['/ads/', '/subscribe/']
                },
                'priority_patterns': ['/articles/', '/news/', '/analysis/'],
                'content_extractors': ['article_content', 'publish_date', 'author'],
                'chunking_strategy': 'paragraph'
            }
        }
        
        return profiles.get(site_type, profiles['knowledge_base'])  # Default fallback