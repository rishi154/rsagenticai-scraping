"""
Tool for detecting rate limiting and suggesting adaptive delays.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime
from collections import deque
import statistics


@dataclass
class RateDetectorTool:
    """
    Detects rate limiting and suggests adaptive request delays.

    Monitors response patterns to:
    - Detect explicit rate limiting (429, Retry-After)
    - Identify implicit rate limiting (slowing responses)
    - Suggest optimal request delays
    """

    name: str = "detect_rate_limit"
    description: str = "Analyze response patterns to detect rate limiting and suggest delays"

    # Configuration
    window_size: int = 50  # Number of responses to track
    min_delay: float = 0.5  # Minimum delay in seconds
    max_delay: float = 60.0  # Maximum delay in seconds
    slowdown_threshold: float = 1.5  # Response time increase ratio to trigger slowdown

    # Internal state
    _response_times: deque = field(default_factory=lambda: deque(maxlen=50))
    _status_codes: deque = field(default_factory=lambda: deque(maxlen=50))
    _timestamps: deque = field(default_factory=lambda: deque(maxlen=50))
    _errors: deque = field(default_factory=lambda: deque(maxlen=50))

    current_delay: float = 1.0
    consecutive_errors: int = 0
    consecutive_rate_limits: int = 0
    total_requests: int = 0
    total_rate_limited: int = 0

    def __post_init__(self):
        """Initialize deques after dataclass init."""
        if not isinstance(self._response_times, deque):
            self._response_times = deque(maxlen=self.window_size)
            self._status_codes = deque(maxlen=self.window_size)
            self._timestamps = deque(maxlen=self.window_size)
            self._errors = deque(maxlen=self.window_size)

    def execute(
        self,
        status_code: int,
        response_time: float,
        headers: Optional[Dict[str, str]] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Analyze response and detect rate limiting.

        Args:
            status_code: HTTP status code
            response_time: Response time in seconds
            headers: Response headers (for Retry-After, etc.)
            error: Error message if request failed

        Returns:
            Dictionary with rate limit info and recommended action
        """
        headers = headers or {}
        now = datetime.now()

        # Record response
        self._response_times.append(response_time)
        self._status_codes.append(status_code)
        self._timestamps.append(now)
        self._errors.append(error)
        self.total_requests += 1

        # Check for explicit Retry-After header
        retry_after = self._parse_retry_after(headers)
        if retry_after:
            self.total_rate_limited += 1
            self.consecutive_rate_limits += 1
            return {
                "rate_limited": True,
                "explicit": True,
                "recommended_delay": min(retry_after, self.max_delay),
                "reasoning": f"Server requested Retry-After: {retry_after}s",
                "action": "wait",
                "retry_after": retry_after,
                "stats": self._get_stats(),
            }

        # Check for rate limit status codes
        if status_code == 429:
            self.total_rate_limited += 1
            self.consecutive_rate_limits += 1
            new_delay = self._calculate_backoff_delay()
            return {
                "rate_limited": True,
                "explicit": True,
                "recommended_delay": new_delay,
                "reasoning": "HTTP 429 Too Many Requests",
                "action": "slow_down",
                "consecutive_rate_limits": self.consecutive_rate_limits,
                "stats": self._get_stats(),
            }

        # Check for server errors (might indicate overload)
        if status_code >= 500:
            self.consecutive_errors += 1
            if self.consecutive_errors >= 3:
                new_delay = min(self.current_delay * 1.5, self.max_delay)
                return {
                    "rate_limited": False,
                    "server_issues": True,
                    "recommended_delay": new_delay,
                    "reasoning": f"Multiple server errors ({self.consecutive_errors} consecutive)",
                    "action": "slow_down",
                    "stats": self._get_stats(),
                }
        else:
            # Reset consecutive counters on success
            if 200 <= status_code < 300:
                self.consecutive_errors = 0
                self.consecutive_rate_limits = 0

        # Analyze response time patterns
        time_analysis = self._analyze_response_times()
        if time_analysis["action"] != "continue":
            return time_analysis

        # Check for implicit rate limiting patterns
        implicit_check = self._check_implicit_rate_limiting()
        if implicit_check["detected"]:
            return {
                "rate_limited": True,
                "explicit": False,
                "recommended_delay": implicit_check["recommended_delay"],
                "reasoning": implicit_check["reasoning"],
                "action": "slow_down",
                "stats": self._get_stats(),
            }

        # All good - check if we can speed up
        speedup_check = self._check_can_speedup()
        if speedup_check["can_speedup"]:
            return {
                "rate_limited": False,
                "recommended_delay": speedup_check["recommended_delay"],
                "reasoning": speedup_check["reasoning"],
                "action": "speed_up",
                "stats": self._get_stats(),
            }

        # Maintain current pace
        return {
            "rate_limited": False,
            "recommended_delay": self.current_delay,
            "reasoning": "No rate limiting detected, maintaining current pace",
            "action": "continue",
            "stats": self._get_stats(),
        }

    def _parse_retry_after(self, headers: Dict[str, str]) -> Optional[int]:
        """Parse Retry-After header value."""
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if not retry_after:
            return None

        try:
            # Try parsing as integer seconds
            return int(retry_after)
        except ValueError:
            pass

        try:
            # Try parsing as HTTP date
            from email.utils import parsedate_to_datetime
            target_time = parsedate_to_datetime(retry_after)
            return max(0, int((target_time - datetime.now()).total_seconds()))
        except (ValueError, TypeError):
            pass

        return None

    def _calculate_backoff_delay(self) -> float:
        """Calculate exponential backoff delay."""
        # Exponential backoff with jitter
        base_delay = self.current_delay * (2 ** min(self.consecutive_rate_limits, 5))
        return min(base_delay, self.max_delay)

    def _analyze_response_times(self) -> Dict[str, Any]:
        """Analyze response time patterns."""
        if len(self._response_times) < 10:
            return {"action": "continue"}

        times = list(self._response_times)
        recent_times = times[-5:]
        older_times = times[-15:-5] if len(times) >= 15 else times[:-5]

        if not older_times:
            return {"action": "continue"}

        recent_avg = statistics.mean(recent_times)
        older_avg = statistics.mean(older_times)

        # Check if responses are getting significantly slower
        if recent_avg > older_avg * self.slowdown_threshold:
            new_delay = min(self.current_delay * 1.3, self.max_delay)
            return {
                "rate_limited": False,
                "recommended_delay": new_delay,
                "reasoning": f"Response times increasing ({older_avg:.2f}s → {recent_avg:.2f}s)",
                "action": "slow_down",
                "stats": self._get_stats(),
            }

        return {"action": "continue"}

    def _check_implicit_rate_limiting(self) -> Dict[str, Any]:
        """Check for implicit rate limiting patterns."""
        if len(self._status_codes) < 10:
            return {"detected": False}

        recent_codes = list(self._status_codes)[-10:]

        # Check for unusual patterns
        error_count = sum(1 for c in recent_codes if c >= 400)
        redirect_count = sum(1 for c in recent_codes if 300 <= c < 400)

        # Many redirects might indicate rate limiting via redirect
        if redirect_count >= 5:
            return {
                "detected": True,
                "recommended_delay": min(self.current_delay * 2, self.max_delay),
                "reasoning": f"Many redirects detected ({redirect_count}/10), possible rate limiting",
            }

        # Many errors might indicate implicit limiting
        if error_count >= 4:
            return {
                "detected": True,
                "recommended_delay": min(self.current_delay * 1.5, self.max_delay),
                "reasoning": f"High error rate detected ({error_count}/10)",
            }

        return {"detected": False}

    def _check_can_speedup(self) -> Dict[str, Any]:
        """Check if we can safely increase speed."""
        if len(self._response_times) < 20:
            return {"can_speedup": False}

        if self.current_delay <= self.min_delay:
            return {"can_speedup": False}

        # Check recent success rate
        recent_codes = list(self._status_codes)[-20:]
        success_count = sum(1 for c in recent_codes if 200 <= c < 300)
        success_rate = success_count / len(recent_codes)

        if success_rate < 0.95:
            return {"can_speedup": False}

        # Check response time stability
        recent_times = list(self._response_times)[-10:]
        if statistics.stdev(recent_times) > 1.0:
            return {"can_speedup": False}

        avg_time = statistics.mean(recent_times)
        if avg_time > 2.0:
            return {"can_speedup": False}

        # Safe to speed up
        new_delay = max(self.min_delay, self.current_delay * 0.8)
        return {
            "can_speedup": True,
            "recommended_delay": new_delay,
            "reasoning": f"Stable performance (success: {success_rate:.0%}, avg: {avg_time:.2f}s)",
        }

    def _get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        times = list(self._response_times)
        codes = list(self._status_codes)

        success_count = sum(1 for c in codes if 200 <= c < 300) if codes else 0

        return {
            "total_requests": self.total_requests,
            "total_rate_limited": self.total_rate_limited,
            "current_delay": self.current_delay,
            "consecutive_errors": self.consecutive_errors,
            "consecutive_rate_limits": self.consecutive_rate_limits,
            "recent_success_rate": success_count / len(codes) if codes else 0,
            "avg_response_time": statistics.mean(times) if times else 0,
            "response_time_stdev": statistics.stdev(times) if len(times) > 1 else 0,
        }

    def update_delay(self, new_delay: float) -> None:
        """Update current delay after applying recommendation."""
        self.current_delay = max(self.min_delay, min(new_delay, self.max_delay))

    def reset(self) -> None:
        """Reset all state for new scraping session."""
        self._response_times.clear()
        self._status_codes.clear()
        self._timestamps.clear()
        self._errors.clear()
        self.current_delay = 1.0
        self.consecutive_errors = 0
        self.consecutive_rate_limits = 0
        self.total_requests = 0
        self.total_rate_limited = 0
