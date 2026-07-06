"""
Monitoring and observability for scraping operations
"""
import time
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict, deque

@dataclass
class ScrapingMetrics:
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    cache_hits: int = 0
    total_chunks: int = 0
    avg_response_time: float = 0.0
    error_rate: float = 0.0
    
class MonitoringSystem:
    """Real-time monitoring and alerting for scraping operations"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.metrics = ScrapingMetrics()
        self.response_times = deque(maxlen=100)
        self.error_log = deque(maxlen=50)
        self.domain_stats = defaultdict(lambda: {'requests': 0, 'errors': 0})
        self.start_time = time.time()
        
    def record_request(self, url: str, response_time: float, success: bool, cached: bool = False):
        """Record request metrics"""
        self.metrics.total_requests += 1
        self.response_times.append(response_time)
        
        if success:
            self.metrics.successful_requests += 1
        else:
            self.metrics.failed_requests += 1
            
        if cached:
            self.metrics.cache_hits += 1
            
        # Domain-level stats
        domain = self._extract_domain(url)
        self.domain_stats[domain]['requests'] += 1
        if not success:
            self.domain_stats[domain]['errors'] += 1
            
        # Update calculated metrics
        self._update_calculated_metrics()
    
    def record_error(self, url: str, error: str, error_type: str = 'unknown'):
        """Record detailed error information"""
        self.error_log.append({
            'timestamp': time.time(),
            'url': url,
            'error': error,
            'type': error_type,
            'domain': self._extract_domain(url)
        })
    
    def record_chunks(self, chunk_count: int):
        """Record chunk creation metrics"""
        self.metrics.total_chunks += chunk_count
    
    def get_real_time_stats(self) -> Dict[str, Any]:
        """Get current performance statistics"""
        runtime = time.time() - self.start_time
        
        return {
            'runtime_seconds': runtime,
            'requests_per_second': self.metrics.total_requests / runtime if runtime > 0 else 0,
            'success_rate': self.metrics.successful_requests / max(self.metrics.total_requests, 1),
            'cache_hit_rate': self.metrics.cache_hits / max(self.metrics.total_requests, 1),
            'avg_response_time': self.metrics.avg_response_time,
            'total_chunks': self.metrics.total_chunks,
            'active_domains': len(self.domain_stats),
            'recent_errors': len([e for e in self.error_log if time.time() - e['timestamp'] < 300])
        }
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get system health indicators"""
        stats = self.get_real_time_stats()
        
        health = {
            'status': 'healthy',
            'alerts': [],
            'warnings': []
        }
        
        # Check error rate
        if stats['success_rate'] < 0.8:
            health['status'] = 'degraded'
            health['alerts'].append(f"High error rate: {(1-stats['success_rate'])*100:.1f}%")
        
        # Check response time
        if stats['avg_response_time'] > 10.0:
            health['warnings'].append(f"Slow responses: {stats['avg_response_time']:.1f}s avg")
        
        # Check recent errors
        if stats['recent_errors'] > 10:
            health['warnings'].append(f"Many recent errors: {stats['recent_errors']}")
        
        return health
    
    def get_domain_report(self) -> Dict[str, Any]:
        """Get per-domain performance report"""
        report = {}
        
        for domain, stats in self.domain_stats.items():
            error_rate = stats['errors'] / max(stats['requests'], 1)
            report[domain] = {
                'requests': stats['requests'],
                'errors': stats['errors'],
                'error_rate': error_rate,
                'status': 'problematic' if error_rate > 0.3 else 'good'
            }
        
        return report
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL"""
        from urllib.parse import urlparse
        return urlparse(url).netloc
    
    def _update_calculated_metrics(self):
        """Update calculated metrics"""
        if self.response_times:
            self.metrics.avg_response_time = sum(self.response_times) / len(self.response_times)
        
        if self.metrics.total_requests > 0:
            self.metrics.error_rate = self.metrics.failed_requests / self.metrics.total_requests