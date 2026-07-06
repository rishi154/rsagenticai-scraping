"""
Tool for analyzing web page structure and content.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import re


@dataclass
class PageAnalyzerTool:
    """
    Analyzes web page structure to inform scraping decisions.

    This tool examines HTML to detect:
    - Dynamic content indicators (React, Vue, Angular, etc.)
    - Code blocks and structured content
    - Best selectors for content extraction
    - Navigation elements to exclude
    """

    name: str = "analyze_page"
    description: str = "Analyze a web page's structure, content type, and dynamic elements"

    # Configuration
    min_content_length: int = 100

    def execute(self, html: str, url: str) -> Dict[str, Any]:
        """
        Analyze page structure.

        Args:
            html: Raw HTML content of the page
            url: URL of the page

        Returns:
            Dictionary with analysis results
        """
        analysis = {
            "url": url,
            "has_dynamic_content": self._detect_dynamic_content(html),
            "has_code_blocks": self._detect_code_blocks(html),
            "has_tables": self._detect_tables(html),
            "has_forms": self._detect_forms(html),
            "has_structured_data": self._detect_structured_data(html),
            "content_selectors": self._find_content_selectors(html),
            "navigation_selectors": self._find_navigation_selectors(html),
            "estimated_content_length": len(self._extract_text(html)),
            "link_count": len(re.findall(r"<a\s+[^>]*href=", html, re.IGNORECASE)),
            "image_count": len(re.findall(r"<img\s+[^>]*src=", html, re.IGNORECASE)),
            "meta_info": self._extract_meta_info(html),
            "framework_detected": self._detect_framework(html),
            "language": self._detect_language(html),
        }

        # Add content type guess
        analysis["content_type_guess"] = self._guess_content_type(html, url)

        # Add complexity assessment
        analysis["structure_complexity"] = self._assess_complexity(analysis)

        return analysis

    def _detect_dynamic_content(self, html: str) -> bool:
        """Detect if page has dynamic/JavaScript-rendered content."""
        indicators = [
            r"<script[^>]*src=[^>]*(react|vue|angular|svelte|next|nuxt)",
            r"__NEXT_DATA__",
            r"__NUXT__",
            r"window\.__INITIAL_STATE__",
            r"window\.__PRELOADED_STATE__",
            r'data-reactroot|data-react-helmet',
            r"ng-app|ng-controller|\[ng-",
            r'v-cloak|v-if|v-for|:class=',
            r"<script[^>]*type=['\"]module['\"]",
            r"hydrate|rehydrate",
        ]
        for pattern in indicators:
            if re.search(pattern, html, re.IGNORECASE):
                return True
        return False

    def _detect_framework(self, html: str) -> Optional[str]:
        """Detect which JavaScript framework is used."""
        frameworks = {
            "react": [r"data-reactroot", r"__REACT", r"_reactRootContainer"],
            "vue": [r"v-cloak", r"v-if", r"__VUE__", r"Vue\."],
            "angular": [r"ng-app", r"ng-controller", r"\[ng-"],
            "next": [r"__NEXT_DATA__", r"_next/static"],
            "nuxt": [r"__NUXT__", r"_nuxt/"],
            "svelte": [r"svelte-", r"__svelte"],
            "gatsby": [r"___gatsby", r"gatsby-"],
        }

        for framework, patterns in frameworks.items():
            for pattern in patterns:
                if re.search(pattern, html, re.IGNORECASE):
                    return framework
        return None

    def _detect_code_blocks(self, html: str) -> bool:
        """Detect if page contains code blocks."""
        patterns = [
            r"<pre[^>]*>",
            r"<code[^>]*>",
            r'class=["\'][^"\']*highlight[^"\']*["\']',
            r'class=["\'][^"\']*syntax[^"\']*["\']',
            r'class=["\'][^"\']*prism[^"\']*["\']',
            r'class=["\'][^"\']*hljs[^"\']*["\']',
            r"```",  # Markdown code blocks (if rendered)
        ]
        return any(re.search(p, html, re.IGNORECASE) for p in patterns)

    def _detect_tables(self, html: str) -> bool:
        """Detect if page contains data tables."""
        # Look for tables that aren't just layout tables
        table_patterns = [
            r"<table[^>]*class=[^>]*(data|grid|list)",
            r"<table[^>]*>.*?<th[^>]*>",  # Tables with headers
            r"<table[^>]*role=['\"]grid['\"]",
        ]
        return any(re.search(p, html, re.IGNORECASE | re.DOTALL) for p in table_patterns)

    def _detect_forms(self, html: str) -> bool:
        """Detect if page contains interactive forms."""
        return bool(re.search(r"<form[^>]*>", html, re.IGNORECASE))

    def _detect_structured_data(self, html: str) -> bool:
        """Detect structured data (JSON-LD, microdata, RDFa)."""
        patterns = [
            r'application/ld\+json',
            r"itemscope",
            r"itemtype=",
            r"vocab=.*schema\.org",
            r'property=["\']og:',
        ]
        return any(re.search(p, html, re.IGNORECASE) for p in patterns)

    def _find_content_selectors(self, html: str) -> List[str]:
        """Find CSS selectors likely to contain main content."""
        selectors = []
        content_patterns = [
            (r"<main[^>]*>", "main"),
            (r"<article[^>]*>", "article"),
            (r'id=["\']content["\']', "#content"),
            (r'id=["\']main["\']', "#main"),
            (r'id=["\']main-content["\']', "#main-content"),
            (r'class=["\'][^"\']*\bcontent\b[^"\']*["\']', ".content"),
            (r'class=["\'][^"\']*\bpost\b[^"\']*["\']', ".post"),
            (r'class=["\'][^"\']*\barticle\b[^"\']*["\']', ".article"),
            (r'class=["\'][^"\']*\bdocs\b[^"\']*["\']', ".docs"),
            (r'class=["\'][^"\']*\bdocumentation\b[^"\']*["\']', ".documentation"),
            (r'role=["\']main["\']', '[role="main"]'),
        ]

        for pattern, selector in content_patterns:
            if re.search(pattern, html, re.IGNORECASE):
                selectors.append(selector)

        return selectors if selectors else ["body"]

    def _find_navigation_selectors(self, html: str) -> List[str]:
        """Find CSS selectors for navigation elements to exclude."""
        selectors = []
        nav_patterns = [
            (r"<nav[^>]*>", "nav"),
            (r"<header[^>]*>", "header"),
            (r"<footer[^>]*>", "footer"),
            (r"<aside[^>]*>", "aside"),
            (r'class=["\'][^"\']*\bsidebar\b[^"\']*["\']', ".sidebar"),
            (r'class=["\'][^"\']*\bmenu\b[^"\']*["\']', ".menu"),
            (r'class=["\'][^"\']*\bnav\b[^"\']*["\']', ".nav"),
            (r'class=["\'][^"\']*\bnavigation\b[^"\']*["\']', ".navigation"),
            (r'class=["\'][^"\']*\bbreadcrumb\b[^"\']*["\']', ".breadcrumb"),
            (r'class=["\'][^"\']*\btoc\b[^"\']*["\']', ".toc"),
            (r'role=["\']navigation["\']', '[role="navigation"]'),
        ]

        for pattern, selector in nav_patterns:
            if re.search(pattern, html, re.IGNORECASE):
                selectors.append(selector)

        return selectors

    def _extract_text(self, html: str) -> str:
        """Extract visible text from HTML."""
        # Remove scripts and styles
        text = re.sub(
            r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE
        )
        text = re.sub(
            r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE
        )
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

        # Remove tags
        text = re.sub(r"<[^>]+>", " ", text)

        # Decode HTML entities
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&[a-zA-Z]+;", "", text)
        text = re.sub(r"&#\d+;", "", text)

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _extract_meta_info(self, html: str) -> Dict[str, str]:
        """Extract meta information from HTML."""
        info = {}

        # Title
        title_match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
        if title_match:
            info["title"] = title_match.group(1).strip()

        # Meta description
        desc_match = re.search(
            r'<meta[^>]*name=["\']description["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if not desc_match:
            desc_match = re.search(
                r'<meta[^>]*content=["\']([^"\']+)["\'][^>]*name=["\']description["\']',
                html,
                re.IGNORECASE,
            )
        if desc_match:
            info["description"] = desc_match.group(1).strip()

        # Canonical URL
        canonical_match = re.search(
            r'<link[^>]*rel=["\']canonical["\'][^>]*href=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if canonical_match:
            info["canonical"] = canonical_match.group(1).strip()

        # Last modified
        modified_match = re.search(
            r'<meta[^>]*http-equiv=["\']last-modified["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if modified_match:
            info["last_modified"] = modified_match.group(1).strip()

        # Author
        author_match = re.search(
            r'<meta[^>]*name=["\']author["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if author_match:
            info["author"] = author_match.group(1).strip()

        return info

    def _detect_language(self, html: str) -> str:
        """Detect page language."""
        # Check html lang attribute
        lang_match = re.search(r'<html[^>]*lang=["\']([^"\']+)["\']', html, re.IGNORECASE)
        if lang_match:
            return lang_match.group(1).split("-")[0].lower()

        # Check content-language meta
        content_lang_match = re.search(
            r'<meta[^>]*http-equiv=["\']content-language["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        if content_lang_match:
            return content_lang_match.group(1).split("-")[0].lower()

        return "en"  # Default

    def _guess_content_type(self, html: str, url: str) -> str:
        """Guess the type of content on the page."""
        url_lower = url.lower()
        html_lower = html.lower()

        # Check URL patterns
        if any(p in url_lower for p in ["/docs/", "/documentation/", "/guide/", "/manual/"]):
            return "documentation"
        if any(p in url_lower for p in ["/api/", "/reference/", "/sdk/"]):
            return "api_reference"
        if any(p in url_lower for p in ["/blog/", "/posts/", "/articles/"]):
            return "blog"
        if any(p in url_lower for p in ["/product/", "/shop/", "/store/"]):
            return "product"
        if any(p in url_lower for p in ["/tutorial/", "/how-to/", "/learn/"]):
            return "tutorial"

        # Check content patterns
        if re.search(r"(api|endpoint|request|response|parameter)", html_lower):
            if re.search(r"(get|post|put|delete|patch)\s+/", html_lower):
                return "api_reference"

        if self._detect_code_blocks(html):
            return "technical_documentation"

        return "general"

    def _assess_complexity(self, analysis: Dict[str, Any]) -> str:
        """Assess the structural complexity of the page."""
        complexity_score = 0

        if analysis.get("has_dynamic_content"):
            complexity_score += 2
        if analysis.get("has_code_blocks"):
            complexity_score += 1
        if analysis.get("has_tables"):
            complexity_score += 1
        if analysis.get("has_forms"):
            complexity_score += 1
        if len(analysis.get("content_selectors", [])) > 3:
            complexity_score += 1
        if analysis.get("estimated_content_length", 0) > 10000:
            complexity_score += 1

        if complexity_score <= 1:
            return "simple"
        elif complexity_score <= 3:
            return "moderate"
        else:
            return "complex"
