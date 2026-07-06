"""
Tool for discovering and classifying links on web pages.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urldefrag
import re


@dataclass
class LinkDiscovererTool:
    """
    Discovers and classifies links on web pages.

    Classifies links into:
    - Content links (main navigation targets)
    - Navigation links (menus, sidebars)
    - Resource links (PDFs, images, etc.)
    - External links (other domains)
    """

    name: str = "discover_links"
    description: str = "Discover and classify links on a page into content, navigation, and external"

    # Configuration
    max_links_per_page: int = 100
    track_seen_urls: bool = True

    # Internal state for deduplication
    _seen_urls: Set[str] = field(default_factory=set)

    # Resource extensions to identify
    _resource_extensions: Tuple[str, ...] = (
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
        ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
        ".zip", ".tar", ".gz", ".rar", ".7z",
        ".mp3", ".mp4", ".wav", ".avi", ".mov", ".webm",
        ".css", ".js", ".json", ".xml", ".rss", ".atom",
        ".woff", ".woff2", ".ttf", ".eot",
    )

    def __post_init__(self):
        """Initialize set after dataclass init."""
        if not isinstance(self._seen_urls, set):
            self._seen_urls = set()

    def execute(
        self,
        html: str,
        base_url: str,
        allowed_domains: Optional[List[str]] = None,
        excluded_patterns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Discover and classify links on a page.

        Args:
            html: HTML content of the page
            base_url: Base URL for resolving relative links
            allowed_domains: List of allowed domains (default: same domain as base_url)
            excluded_patterns: URL patterns to exclude

        Returns:
            Dictionary with classified links and statistics
        """
        base_domain = urlparse(base_url).netloc
        allowed_domains = allowed_domains or [base_domain]
        excluded_patterns = excluded_patterns or []

        # Extract all links (pass base_url for SPA/text URL extraction)
        links = self._extract_all_links(html, base_url)

        # Classify links
        classified = {
            "content_links": [],
            "navigation_links": [],
            "resource_links": [],
            "external_links": [],
            "fragment_links": [],
            "skipped_links": [],
        }

        # Find navigation sections for context
        nav_content = self._extract_navigation_content(html)

        for href in links:
            classification = self._classify_link(
                href=href,
                base_url=base_url,
                base_domain=base_domain,
                allowed_domains=allowed_domains,
                excluded_patterns=excluded_patterns,
                nav_content=nav_content,
            )

            category = classification["category"]
            if category in classified:
                classified[category].append(classification)

        # Sort content links by priority
        classified["content_links"].sort(key=lambda x: x.get("priority", 0), reverse=True)

        # Deduplicate content links by normalized URL (within same page)
        seen_normalized_in_page: Set[str] = set()
        deduplicated_content: List[Dict[str, Any]] = []
        for link in classified["content_links"]:
            normalized = link.get("normalized_url", link["url"])
            if normalized not in seen_normalized_in_page:
                seen_normalized_in_page.add(normalized)
                # Update is_new based on global _seen_urls
                link["is_new"] = normalized not in self._seen_urls
                deduplicated_content.append(link)
        classified["content_links"] = deduplicated_content

        # Limit results
        for category in ["content_links", "navigation_links"]:
            classified[category] = classified[category][:self.max_links_per_page]

        # Calculate statistics
        stats = {
            "total_found": len(links),
            "content": len(classified["content_links"]),
            "navigation": len(classified["navigation_links"]),
            "resources": len(classified["resource_links"]),
            "external": len(classified["external_links"]),
            "fragments": len(classified["fragment_links"]),
            "skipped": len(classified["skipped_links"]),
        }

        # Get new URLs (not seen before) - use normalized URLs for comparison
        new_urls = [
            link["url"]
            for link in classified["content_links"]
            if link.get("is_new", True)
        ]

        if self.track_seen_urls:
            for link in classified["content_links"]:
                # Add normalized URL to prevent duplicates with trailing slashes, etc.
                self._seen_urls.add(link.get("normalized_url", link["url"]))

        return {
            "base_url": base_url,
            "total_links": len(links),
            "new_content_links": len(new_urls),
            "classified": classified,
            "stats": stats,
            "new_urls": new_urls[:self.max_links_per_page],
        }

    def _extract_all_links(self, html: str, base_url: str = "") -> List[str]:
        """Extract all href values from HTML using multiple methods."""
        links = set()
        # Track which hrefs are ONLY in navigation (for proper classification)
        self._nav_only_hrefs: Set[str] = set()
        self._content_hrefs: Set[str] = set()

        # Method 1: Try BeautifulSoup first (more robust and tracks nav context)
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, 'html.parser')

            # First, identify links that are ONLY in nav elements
            nav_elements = soup.find_all(['nav', 'header', 'footer'])
            nav_hrefs = set()
            for nav in nav_elements:
                for a_tag in nav.find_all('a', href=True):
                    href = a_tag['href']
                    if href and not href.isspace():
                        nav_hrefs.add(href)

            # Now get ALL links and track which are in content areas
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                if href and not href.isspace():
                    links.add(href)
                    # Check if this link instance is NOT inside nav/header/footer
                    is_in_nav = any(a_tag.find_parent(tag) for tag in ['nav', 'header', 'footer'])
                    if not is_in_nav:
                        self._content_hrefs.add(href)

            # Nav-only hrefs are those in nav but never in content
            self._nav_only_hrefs = nav_hrefs - self._content_hrefs

        except ImportError:
            # Fallback to regex (can't track nav context accurately)
            href_pattern = r'<a\s+[^>]*href=["\']([^"\']+)["\']'
            links.update(re.findall(href_pattern, html, re.IGNORECASE))

        # Method 2: Extract URLs from text/JSON (important for SPAs)
        # Look for URLs in JavaScript, JSON data, or inline content
        if base_url:
            domain = urlparse(base_url).netloc
            # Full URLs with the same domain (stop at whitespace, quotes, brackets, etc.)
            domain_url_pattern = rf'https?://{re.escape(domain)}[^\s"\'<>\)\]\}},]*'
            for match in re.findall(domain_url_pattern, html):
                # Clean up common trailing characters
                clean_match = match.rstrip('.,;:!?)]\'"')
                if clean_match and len(clean_match) > len(f'https://{domain}'):
                    links.add(clean_match)

            # Relative paths that look like content URLs
            relative_path_pattern = r'["\'](/[a-zA-Z0-9][a-zA-Z0-9/_-]*)["\']'
            for match in re.findall(relative_path_pattern, html):
                # Filter out obvious non-content paths
                if not any(ext in match.lower() for ext in ['.js', '.css', '.png', '.jpg', '.svg', '.ico']):
                    links.add(match)

        # Method 3: Fallback common paths for developer/docs sites
        if base_url and len(links) < 5:
            domain = urlparse(base_url).netloc
            if any(kw in domain.lower() for kw in ['developer', 'docs', 'api', 'documentation']):
                common_paths = [
                    '/api', '/docs', '/documentation', '/getting-started',
                    '/guides', '/reference', '/authentication', '/webhooks',
                    '/sdks', '/examples', '/tutorials', '/quickstart',
                ]
                for path in common_paths:
                    # Only add if not already found
                    if not any(path in link for link in links):
                        links.add(path)

        return list(links)

    def _extract_navigation_content(self, html: str) -> str:
        """Extract content from navigation elements."""
        nav_patterns = [
            r"<nav[^>]*>(.*?)</nav>",
            r"<header[^>]*>(.*?)</header>",
            r"<footer[^>]*>(.*?)</footer>",
            r'<[^>]*class=["\'][^"\']*\bnav\b[^"\']*["\'][^>]*>(.*?)</[^>]+>',
            r'<[^>]*class=["\'][^"\']*\bmenu\b[^"\']*["\'][^>]*>(.*?)</[^>]+>',
            r'<[^>]*class=["\'][^"\']*\bsidebar\b[^"\']*["\'][^>]*>(.*?)</[^>]+>',
        ]

        nav_content = []
        for pattern in nav_patterns:
            matches = re.findall(pattern, html, re.DOTALL | re.IGNORECASE)
            nav_content.extend(matches)

        return "\n".join(nav_content)

    def _classify_link(
        self,
        href: str,
        base_url: str,
        base_domain: str,
        allowed_domains: List[str],
        excluded_patterns: List[str],
        nav_content: str,
    ) -> Dict[str, Any]:
        """Classify a single link."""
        # Handle special cases
        if not href or href.isspace():
            return {"category": "skipped_links", "url": href, "reason": "empty"}

        if href.startswith("#"):
            return {"category": "fragment_links", "url": href, "reason": "anchor"}

        if href.lower().startswith(("javascript:", "mailto:", "tel:", "data:")):
            return {"category": "skipped_links", "url": href, "reason": "special_protocol"}

        # Resolve relative URL
        try:
            full_url = urljoin(base_url, href)
            full_url, fragment = urldefrag(full_url)
            parsed = urlparse(full_url)
        except Exception:
            return {"category": "skipped_links", "url": href, "reason": "invalid_url"}

        # Check domain
        link_domain = parsed.netloc or base_domain
        if link_domain not in allowed_domains:
            return {
                "category": "external_links",
                "url": full_url,
                "domain": link_domain,
            }

        # Check excluded patterns
        for pattern in excluded_patterns:
            if re.search(pattern, full_url, re.IGNORECASE):
                return {
                    "category": "skipped_links",
                    "url": full_url,
                    "reason": f"excluded_pattern:{pattern}",
                }

        # Check if resource
        if self._is_resource_url(full_url):
            return {
                "category": "resource_links",
                "url": full_url,
                "resource_type": self._get_resource_type(full_url),
            }

        # Normalize URL
        normalized = self._normalize_url(full_url)

        # Check if already seen
        is_new = normalized not in self._seen_urls

        # Check if in navigation context (only nav if it NEVER appears in content)
        # Use the tracked nav_only_hrefs from _extract_all_links if available
        is_nav_only = href in getattr(self, '_nav_only_hrefs', set())

        # Calculate priority
        priority = self._calculate_priority(full_url, base_url, is_nav_only)

        # Determine category - only classify as nav if it's ONLY in nav areas
        # Links that appear in both nav AND content should be content_links
        category = "navigation_links" if is_nav_only else "content_links"

        return {
            "category": category,
            "url": full_url,
            "normalized_url": normalized,
            "priority": priority,
            "depth": self._estimate_depth(full_url, base_url),
            "is_new": is_new,
            "has_fragment": bool(fragment),
        }

    def _is_resource_url(self, url: str) -> bool:
        """Check if URL points to a resource (not HTML)."""
        url_lower = url.lower().split("?")[0]  # Remove query string
        return url_lower.endswith(self._resource_extensions)

    def _get_resource_type(self, url: str) -> str:
        """Get resource type from URL."""
        url_lower = url.lower().split("?")[0]
        ext = "." + url_lower.split(".")[-1] if "." in url_lower else ""

        type_map = {
            ".pdf": "document",
            ".doc": "document",
            ".docx": "document",
            ".xls": "spreadsheet",
            ".xlsx": "spreadsheet",
            ".ppt": "presentation",
            ".pptx": "presentation",
            ".jpg": "image",
            ".jpeg": "image",
            ".png": "image",
            ".gif": "image",
            ".svg": "image",
            ".mp4": "video",
            ".mp3": "audio",
            ".zip": "archive",
            ".css": "stylesheet",
            ".js": "script",
        }

        return type_map.get(ext, "other")

    def _normalize_url(self, url: str) -> str:
        """Normalize URL for deduplication."""
        parsed = urlparse(url)

        # Remove trailing slash
        path = parsed.path.rstrip("/") or "/"

        # Sort query parameters
        query = parsed.query
        if query:
            params = sorted(query.split("&"))
            query = "&".join(params)

        # Reconstruct
        normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
        if query:
            normalized += f"?{query}"

        return normalized

    def _calculate_priority(self, url: str, base_url: str, is_nav: bool) -> float:
        """Calculate priority score for a URL."""
        priority = 0.5

        url_lower = url.lower()

        # Boost documentation-like paths
        high_value_patterns = [
            "/docs/", "/documentation/", "/guide/", "/tutorial/",
            "/api/", "/reference/", "/manual/", "/learn/",
            "/getting-started", "/quickstart", "/introduction",
        ]
        if any(p in url_lower for p in high_value_patterns):
            priority += 0.3

        # Penalize low-value paths
        low_value_patterns = [
            "/search", "/login", "/signin", "/signup", "/register",
            "/auth/", "/oauth/", "/cart", "/checkout", "/account",
            "/share", "/print", "/email", "/rss", "/feed",
            "/tag/", "/tags/", "/category/", "/archive/",
        ]
        if any(p in url_lower for p in low_value_patterns):
            priority -= 0.3

        # Navigation links are usually less important
        if is_nav:
            priority -= 0.1

        # Shorter paths often more important
        path_depth = url.count("/") - 2  # Subtract protocol slashes
        priority -= path_depth * 0.03

        # Clamp to [0, 1]
        return max(0.0, min(1.0, priority))

    def _estimate_depth(self, url: str, base_url: str) -> int:
        """Estimate URL depth from base."""
        base_path = urlparse(base_url).path
        url_path = urlparse(url).path

        base_parts = [p for p in base_path.split("/") if p]
        url_parts = [p for p in url_path.split("/") if p]

        # Find common prefix
        common = 0
        for i, (bp, up) in enumerate(zip(base_parts, url_parts)):
            if bp == up:
                common = i + 1
            else:
                break

        return len(url_parts) - common

    def get_seen_count(self) -> int:
        """Get count of seen URLs."""
        return len(self._seen_urls)

    def is_seen(self, url: str) -> bool:
        """Check if URL has been seen."""
        return self._normalize_url(url) in self._seen_urls

    def reset(self) -> None:
        """Reset seen URLs for new scraping session."""
        self._seen_urls.clear()
