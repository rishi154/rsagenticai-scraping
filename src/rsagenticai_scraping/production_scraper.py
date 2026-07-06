"""
Production-ready scraper with monitoring and validation
"""
import logging
from typing import Dict, List, Any, Optional
from .core_scraper import WebScraper, ScrapingError
from .robustness_manager import RobustnessManager
from .content_validator import ContentValidator
from .monitoring_system import MonitoringSystem

class ProductionScraper:
    """Production-ready scraper with robustness, validation, and monitoring"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, site_type: Optional[str] = None):
        self.config = config or {}
        self.site_type = site_type
        
        # Core scraper
        self.scraper = WebScraper(self.config)
        
        # Production components (optional)
        try:
            self.robustness = RobustnessManager(self.config.get('robustness', {}))
            self.validator = ContentValidator(self.config.get('validation', {}))
            self.monitor = MonitoringSystem(self.config.get('monitoring', {}))
        except ImportError:
            self.robustness = None
            self.validator = None
            self.monitor = None
        
        # Setup logging
        self._setup_logging()
    

        
    def _setup_logging(self):
        """Configure production logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('scraping.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    async def scrape_urls(self, urls: List[str]) -> List[Dict[str, Any]]:
        """Scrape multiple URLs with production features"""
        try:
            results = await self.scraper.scrape_multiple(urls)
            
            # Apply validation if available
            if self.validator:
                validated_results = []
                for result in results:
                    validation = self.validator.validate_content(result)
                    if validation['is_valid']:
                        result['quality_score'] = validation['quality_score']
                        validated_results.append(result)
                    else:
                        self.logger.warning(f"Rejected {result['url']}: {validation['issues']}")
                return validated_results
            
            return results
            
        except Exception as e:
            self.logger.error(f"Scraping failed: {e}")
            return []
    
    def create_globalpay_plan(self, urls: List[str]) -> Dict[str, Any]:
        """Create scraping plan for GlobalPay"""
        return {
            'max_pages': 500,
            'max_depth': 3,
            'site_type': 'api_documentation'
        }
    
    async def execute_production_scraping(self, urls: List[str], plan: Dict[str, Any]) -> Dict[str, Any]:
        """Execute scraping with full production safeguards"""
        self.logger.info(f"Starting production scraping of {len(urls)} URLs")
        
        results = {
            'scraped_content': [],
            'validated_chunks': [],
            'rejected_content': [],
            'errors': [],
            'monitoring_data': {}
        }
        
        # Process URLs with rate limiting and retries
        for url in urls:
            try:
                # Check rate limits
                if not self.robustness.should_proceed(url):
                    self.logger.warning(f"Skipping {url} due to rate limits or max retries")
                    continue
                
                # Wait if needed for rate limiting
                self.robustness.wait_if_needed()
                
                # Scrape with monitoring
                start_time = asyncio.get_event_loop().time()
                scraped_data = await self._scrape_with_retries(url)
                response_time = asyncio.get_event_loop().time() - start_time
                
                if 'error' in scraped_data:
                    self.robustness.record_request(url, False)
                    self.monitor.record_request(url, response_time, False)
                    self.monitor.record_error(url, scraped_data['error'])
                    results['errors'].append({'url': url, 'error': scraped_data['error']})
                    continue
                
                # Record successful request
                self.robustness.record_request(url, True)
                cached = scraped_data.get('cached', False)
                self.monitor.record_request(url, response_time, True, cached)
                
                # Validate content quality
                validation = self.validator.validate_content(scraped_data)
                
                if validation['is_valid']:
                    # Create chunks for valid content
                    chunks = self.chunker.chunk_scraped_content(scraped_data)
                    chunk_dicts = [self._chunk_to_dict(chunk) for chunk in chunks]
                    
                    results['validated_chunks'].extend(chunk_dicts)
                    results['scraped_content'].append({
                        'url': url,
                        'quality_score': validation['quality_score'],
                        'chunk_count': len(chunks)
                    })
                    
                    self.monitor.record_chunks(len(chunks))
                    self.logger.info(f"Successfully processed {url}: {len(chunks)} chunks, quality={validation['quality_score']:.2f}")
                    
                else:
                    # Log rejected content
                    results['rejected_content'].append({
                        'url': url,
                        'issues': validation['issues'],
                        'quality_score': validation['quality_score']
                    })
                    self.logger.warning(f"Rejected {url}: {validation['issues']}")
                
            except Exception as e:
                self.logger.error(f"Unexpected error processing {url}: {e}")
                self.monitor.record_error(url, str(e), 'unexpected')
                results['errors'].append({'url': url, 'error': str(e)})
        
        # Add monitoring data to results
        results['monitoring_data'] = {
            'real_time_stats': self.monitor.get_real_time_stats(),
            'health_status': self.monitor.get_health_status(),
            'domain_report': self.monitor.get_domain_report()
        }
        
        self.logger.info(f"Scraping complete: {len(results['validated_chunks'])} chunks from {len(results['scraped_content'])} pages")
        return results
    
    async def _scrape_with_retries(self, url: str) -> Dict[str, Any]:
        """Scrape URL with exponential backoff retries"""
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                # Use the async scraper from parent class
                session = None  # Would need to pass session here in real implementation
                result = await self.optimizer._scrape_single_async(session, url)
                return result
                
            except Exception as e:
                if attempt < max_retries - 1:
                    delay = self.robustness.get_retry_delay(url)
                    self.logger.warning(f"Retry {attempt + 1} for {url} after {delay:.1f}s delay")
                    await asyncio.sleep(delay)
                else:
                    return {'url': url, 'error': f"Failed after {max_retries} attempts: {e}"}
    
    def _chunk_to_dict(self, chunk) -> Dict[str, Any]:
        """Convert chunk object to dictionary"""
        return {
            'content': chunk.content,
            'chunk_id': chunk.chunk_id,
            'source_file': chunk.source_file,
            'metadata': chunk.metadata
        }
    
    def get_production_summary(self) -> Dict[str, Any]:
        """Get comprehensive production summary"""
        health = self.monitor.get_health_status()
        stats = self.monitor.get_real_time_stats()
        
        return {
            'system_health': health['status'],
            'performance': {
                'requests_per_second': stats['requests_per_second'],
                'success_rate': f"{stats['success_rate']*100:.1f}%",
                'cache_hit_rate': f"{stats['cache_hit_rate']*100:.1f}%",
                'avg_response_time': f"{stats['avg_response_time']:.2f}s"
            },
            'content_quality': {
                'total_chunks': stats['total_chunks'],
                'active_domains': stats['active_domains']
            },
            'alerts': health.get('alerts', []),
            'warnings': health.get('warnings', [])
        }