"""
Critical robustness features for production scraping
"""
import time
import random
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import logging

@dataclass
class RateLimitConfig:
    requests_per_second: float = 2.0
    burst_limit: int = 5
    backoff_factor: float = 2.0
    max_retries: int = 3

class RobustnessManager:
    """Handles rate limiting, retries, and error recovery"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.rate_limit = RateLimitConfig(**self.config.get('rate_limit', {}))
        self.request_times = []
        self.failed_urls = {}
        
    def should_proceed(self, url: str) -> bool:
        """Check if request should proceed based on rate limits"""
        now = time.time()
        
        # Clean old requests (older than 1 second)
        self.request_times = [t for t in self.request_times if now - t < 1.0]
        
        # Check rate limit
        if len(self.request_times) >= self.rate_limit.requests_per_second:
            return False
            
        # Check if URL has failed too many times
        if self.failed_urls.get(url, 0) >= self.rate_limit.max_retries:
            return False
            
        return True
    
    def wait_if_needed(self):
        """Wait if rate limit exceeded"""
        if len(self.request_times) >= self.rate_limit.requests_per_second:
            sleep_time = 1.0 / self.rate_limit.requests_per_second
            time.sleep(sleep_time)
    
    def record_request(self, url: str, success: bool):
        """Record request for rate limiting and retry logic"""
        self.request_times.append(time.time())
        
        if not success:
            self.failed_urls[url] = self.failed_urls.get(url, 0) + 1
        else:
            # Reset failure count on success
            self.failed_urls.pop(url, None)
    
    def get_retry_delay(self, url: str) -> float:
        """Calculate exponential backoff delay"""
        failures = self.failed_urls.get(url, 0)
        base_delay = 1.0
        delay = base_delay * (self.rate_limit.backoff_factor ** failures)
        # Add jitter
        jitter = random.uniform(0.1, 0.3) * delay
        return min(delay + jitter, 60.0)  # Cap at 60 seconds