"""
AI-Powered Scraping Agent

Uses LLM reasoning to intelligently plan, execute, and adapt web scraping operations.
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Protocol, Union
from urllib.parse import urlparse, urldefrag

# Models
from ..models.scraping_plan import (
    ChunkingStrategy,
    PageAnalysis,
    ScrapingPlan,
    ScrapingStrategy,
)
from ..models.page_result import ContentQuality, PageResult, ScrapingProgress
from ..models.decisions import (
    AdaptationAction,
    AdaptationDecision,
    DecisionLog,
    QualityAction,
    QualityDecision,
)

# Tools
from .tools.page_analyzer import PageAnalyzerTool
from .tools.quality_scorer import QualityScorerTool
from .tools.rate_detector import RateDetectorTool
from .tools.link_discoverer import LinkDiscovererTool

# Prompts
from .prompts.scraping_prompts import ScrapingPrompts

logger = logging.getLogger(__name__)


class LLMProtocol(Protocol):
    """Protocol for LLM interface."""

    def invoke(self, prompt: str) -> Any:
        """Synchronous invocation."""
        ...

    async def ainvoke(self, prompt: str) -> Any:
        """Asynchronous invocation."""
        ...


@dataclass
class ScrapingAgentConfig:
    """Configuration for the scraping agent."""

    # Scraping limits
    max_pages: int = 100
    max_depth: int = 3
    default_delay: float = 1.0
    timeout: int = 30
    max_concurrent: int = 5

    # Approval settings
    require_approval: bool = True
    auto_approve_confidence: float = 0.85

    # Quality settings
    min_content_length: int = 100
    quality_threshold: float = 0.4

    # LLM settings
    use_llm_for_planning: bool = True
    use_llm_for_quality: bool = True
    use_llm_for_adaptation: bool = True

    # Retry settings
    max_retries: int = 3
    retry_delay: float = 2.0

    # Strategy settings
    prefer_hybrid_strategy: bool = False  # Always use HYBRID (static first, JS fallback)

    # Content cleaning settings
    remove_repeated_content: bool = True  # Remove content that repeats across pages (nav/boilerplate)


class ScrapingAgent:
    """
    AI-Powered Scraping Agent.

    Uses LLM reasoning to:
    1. Analyze target sites and create optimal scraping plans
    2. Adapt strategy during scraping based on observations
    3. Evaluate content quality and decide what to keep
    4. Handle errors and rate limiting intelligently

    Example:
        ```python
        from rsagenticai_scraping import ScrapingAgent

        # Create agent with LLM
        agent = ScrapingAgent(llm=your_llm)

        # Create a scraping plan
        plan = await agent.create_plan(["https://docs.example.com"])

        # Execute the plan
        if plan.approved:
            results = await agent.execute_plan(plan)
        ```
    """

    def __init__(
        self,
        llm: Optional[LLMProtocol] = None,
        config: Optional[Union[ScrapingAgentConfig, Dict[str, Any]]] = None,
    ):
        """
        Initialize the scraping agent.

        Args:
            llm: LLM instance for intelligent decisions (optional)
            config: Agent configuration
        """
        # Configuration
        if config is None:
            self.config = ScrapingAgentConfig()
        elif isinstance(config, dict):
            self.config = ScrapingAgentConfig(**config)
        else:
            self.config = config

        self.llm = llm

        # Initialize tools
        self.tools = {
            "analyze_page": PageAnalyzerTool(),
            "score_quality": QualityScorerTool(),
            "detect_rate_limit": RateDetectorTool(),
            "discover_links": LinkDiscovererTool(),
        }

        # State
        self.current_plan: Optional[ScrapingPlan] = None
        self._scraped_pages: Dict[str, PageResult] = {}
        self._decision_log: Optional[DecisionLog] = None

        # Callbacks
        self.on_progress: Optional[Callable[[ScrapingProgress], None]] = None
        self.on_page_scraped: Optional[Callable[[PageResult], None]] = None
        self.on_decision: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_error: Optional[Callable[[str, Exception], None]] = None

        logger.info("ScrapingAgent initialized")

    # =========================================================================
    # PLANNING PHASE
    # =========================================================================

    async def create_plan(
        self,
        urls: List[str],
    ) -> ScrapingPlan:
        """
        Create an intelligent scraping plan.

        Samples pages, analyzes structure, and uses LLM to create
        an optimal scraping strategy.

        Args:
            urls: Target URLs to scrape

        Returns:
            ScrapingPlan with strategy and configuration
        """
        logger.info(f"Creating scraping plan for {len(urls)} URLs")

        # Sample pages for analysis
        sample_size = min(3, len(urls))
        samples = await self._sample_pages(urls[:sample_size])

        # Analyze samples with tools
        analyses = []
        for url, html in samples.items():
            if html:
                analysis = self.tools["analyze_page"].execute(html, url)
                links = self.tools["discover_links"].execute(html, url)
                analyses.append({
                    "url": url,
                    "analysis": analysis,
                    "links": links,
                })

        # Create plan (with or without LLM)
        if self.llm and self.config.use_llm_for_planning:
            plan = await self._llm_create_plan(urls, analyses)
        else:
            plan = self._rule_based_plan(urls, analyses)

        # Initialize decision log
        self._decision_log = DecisionLog(plan_id=plan.id)

        # Handle approval
        if not self.config.require_approval:
            plan.approve("auto_disabled")
        elif plan.confidence >= self.config.auto_approve_confidence:
            plan.approve("auto_confidence", f"Confidence {plan.confidence:.0%} >= threshold")

        self.current_plan = plan
        logger.info(f"Plan created: {plan.id}, confidence: {plan.confidence:.0%}, approved: {plan.approved}")

        return plan

    async def _sample_pages(self, urls: List[str]) -> Dict[str, Optional[str]]:
        """Fetch sample pages for analysis."""
        samples = {}
        for url in urls:
            try:
                html = await self._fetch_page(url)
                samples[url] = html
                logger.debug(f"Sampled {url}: {len(html) if html else 0} chars")
            except Exception as e:
                logger.warning(f"Failed to sample {url}: {e}")
                samples[url] = None
        return samples

    async def _llm_create_plan(
        self,
        urls: List[str],
        analyses: List[Dict[str, Any]],
    ) -> ScrapingPlan:
        """Use LLM to create scraping plan."""
        prompt = ScrapingPrompts.create_plan_prompt(urls, analyses)

        try:
            response = await self._invoke_llm(prompt)
            plan = self._parse_plan_response(response, urls)

            if self.on_decision:
                self.on_decision({
                    "type": "plan_created",
                    "method": "llm",
                    "reasoning": plan.reasoning,
                    "confidence": plan.confidence,
                })

            return plan

        except Exception as e:
            logger.warning(f"LLM planning failed: {e}, falling back to rules")
            return self._rule_based_plan(urls, analyses)

    def _rule_based_plan(
        self,
        urls: List[str],
        analyses: List[Dict[str, Any]],
    ) -> ScrapingPlan:
        """Create plan using rule-based logic."""
        plan = ScrapingPlan(seed_urls=urls)

        # Analyze patterns
        dynamic_count = sum(
            1 for a in analyses
            if a.get("analysis", {}).get("has_dynamic_content", False)
        )
        static_count = len(analyses) - dynamic_count
        has_code = any(
            a.get("analysis", {}).get("has_code_blocks", False)
            for a in analyses
        )

        # Estimate total links
        total_links = sum(
            a.get("links", {}).get("stats", {}).get("content", 0)
            for a in analyses
        )
        avg_links = total_links / max(len(analyses), 1)

        # Strategy selection based on content mix
        if self.config.prefer_hybrid_strategy:
            # User prefers hybrid - always try static first with JS fallback
            plan.scraping_strategy = ScrapingStrategy.HYBRID
            plan.reasoning = "Using hybrid strategy (static first with JS fallback) as configured"
        elif dynamic_count > 0 and static_count > 0:
            # Mixed content - use hybrid (tries static first, falls back to JS)
            plan.scraping_strategy = ScrapingStrategy.HYBRID
            plan.reasoning = f"Mixed content detected ({dynamic_count} dynamic, {static_count} static pages). Using hybrid strategy (static first with JS fallback)"
        elif dynamic_count > 0:
            # All dynamic - use JS rendering
            plan.scraping_strategy = ScrapingStrategy.JAVASCRIPT_RENDER
            plan.reasoning = "Dynamic content detected (SPA/JavaScript), using browser rendering"
        else:
            # All static - use fast static scraping
            plan.scraping_strategy = ScrapingStrategy.STATIC_HTML
            plan.reasoning = "Static content, using fast requests-based scraping"

        # Chunking strategy
        if has_code:
            plan.chunking_strategy = ChunkingStrategy.CODE_AWARE
            plan.reasoning += "; Code blocks detected, using code-aware chunking"
        else:
            plan.chunking_strategy = ChunkingStrategy.SEMANTIC
            plan.reasoning += "; Using semantic chunking"

        # Scope
        plan.estimated_pages = min(int(avg_links * 3), self.config.max_pages)
        plan.max_pages = self.config.max_pages
        plan.max_depth = self.config.max_depth
        plan.rate_limit_delay = self.config.default_delay

        # Common excludes
        plan.common_elements_to_skip = ["nav", "header", "footer", ".sidebar", ".menu"]

        plan.confidence = 0.6  # Lower confidence for rule-based

        if self.on_decision:
            self.on_decision({
                "type": "plan_created",
                "method": "rules",
                "reasoning": plan.reasoning,
                "confidence": plan.confidence,
            })

        return plan

    def _parse_plan_response(self, response: str, urls: List[str]) -> ScrapingPlan:
        """Parse LLM response into ScrapingPlan."""
        plan = ScrapingPlan(seed_urls=urls)

        # Extract JSON from response
        json_match = re.search(r"\{[\s\S]*\}", response)
        if not json_match:
            plan.reasoning = response[:500]
            plan.confidence = 0.5
            return plan

        try:
            data = json.loads(json_match.group())

            # Strategy mapping
            strategy_map = {
                "static_html": ScrapingStrategy.STATIC_HTML,
                "static": ScrapingStrategy.STATIC_HTML,
                "js_render": ScrapingStrategy.JAVASCRIPT_RENDER,
                "javascript": ScrapingStrategy.JAVASCRIPT_RENDER,
                "dynamic": ScrapingStrategy.JAVASCRIPT_RENDER,
                "api_discovery": ScrapingStrategy.API_DISCOVERY,
                "api": ScrapingStrategy.API_DISCOVERY,
                "sitemap_based": ScrapingStrategy.SITEMAP_BASED,
                "sitemap": ScrapingStrategy.SITEMAP_BASED,
                "hybrid": ScrapingStrategy.HYBRID,
            }
            strategy_str = data.get("scraping_strategy", "static_html").lower()
            plan.scraping_strategy = strategy_map.get(strategy_str, ScrapingStrategy.STATIC_HTML)

            # Chunking mapping
            chunking_map = {
                "semantic": ChunkingStrategy.SEMANTIC,
                "heading_based": ChunkingStrategy.HEADING_BASED,
                "heading": ChunkingStrategy.HEADING_BASED,
                "code_aware": ChunkingStrategy.CODE_AWARE,
                "code": ChunkingStrategy.CODE_AWARE,
                "fixed_size": ChunkingStrategy.FIXED_SIZE,
                "fixed": ChunkingStrategy.FIXED_SIZE,
                "paragraph": ChunkingStrategy.PARAGRAPH,
                "hybrid": ChunkingStrategy.HYBRID,
            }
            chunking_str = data.get("chunking_strategy", "semantic").lower()
            plan.chunking_strategy = chunking_map.get(chunking_str, ChunkingStrategy.SEMANTIC)

            # Other fields
            plan.reasoning = data.get("reasoning", "")
            plan.confidence = float(data.get("confidence", 0.7))
            plan.max_pages = data.get("max_pages", self.config.max_pages)
            plan.max_depth = data.get("max_depth", self.config.max_depth)
            plan.rate_limit_delay = data.get("delay", self.config.default_delay)
            plan.excluded_patterns = data.get("exclude_patterns", [])
            plan.priority_patterns = data.get("priority_patterns", [])
            plan.common_elements_to_skip = data.get("skip_selectors", [])
            plan.risks = data.get("risks", [])
            plan.mitigations = data.get("mitigations", [])
            plan.estimated_pages = data.get("estimated_pages", 0)
            plan.estimated_time_seconds = data.get("estimated_time_seconds", 0)
            plan.alternative_strategies = data.get("alternatives", [])

        except json.JSONDecodeError:
            plan.reasoning = response[:500]
            plan.confidence = 0.5

        return plan

    # =========================================================================
    # EXECUTION PHASE
    # =========================================================================

    async def execute_plan(
        self,
        plan: Optional[ScrapingPlan] = None,
        approved: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Execute a scraping plan.

        Args:
            plan: Plan to execute (uses current_plan if None)
            approved: Override approval status

        Returns:
            Dictionary with execution results
        """
        plan = plan or self.current_plan
        if not plan:
            raise ValueError("No scraping plan. Call create_plan() first.")

        # Handle approval override
        if approved is not None:
            if approved:
                plan.approve("user_override")
            else:
                plan.approved = False

        if not plan.approved:
            return {
                "status": "not_approved",
                "message": "Plan requires approval before execution",
                "plan_id": plan.id,
            }

        logger.info(f"Executing plan {plan.id} with strategy {plan.scraping_strategy.value}")
        plan.start_execution()

        # Reset tools for new session
        self.tools["score_quality"].reset_deduplication()
        self.tools["detect_rate_limit"].reset()
        self.tools["discover_links"].reset()

        # Initialize progress tracking
        progress = ScrapingProgress(
            plan_id=plan.id,
            pages_total=plan.estimated_pages or plan.max_pages,
            started_at=datetime.now(),
        )

        # URL queue: (url, depth) - normalize seed URLs to avoid duplicates
        # Track ALL normalized URLs we've seen (queued OR scraped) to prevent duplicates
        queued_normalized: set = set()
        to_scrape: List[tuple] = []
        for url in plan.seed_urls:
            normalized = self._normalize_url(url)
            if normalized not in queued_normalized:
                queued_normalized.add(normalized)
                to_scrape.append((url, 0))

        scraped_count = 0
        results: List[PageResult] = []

        # Semaphore for concurrent scraping
        semaphore = asyncio.Semaphore(self.config.max_concurrent)
        abort_scraping = False

        async def scrape_one(url: str, depth: int) -> Optional[PageResult]:
            """Scrape a single page with semaphore control."""
            nonlocal scraped_count, abort_scraping

            if abort_scraping:
                return None

            async with semaphore:
                if abort_scraping:
                    return None

                # Normalize URL for deduplication
                normalized_url = self._normalize_url(url)

                # Skip if already scraped (double-check)
                if normalized_url in self._scraped_pages:
                    logger.debug(f"Skipping already scraped URL: {url}")
                    return None
                if depth > plan.max_depth:
                    return None

                # Skip excluded patterns
                if any(re.search(p, url, re.IGNORECASE) for p in plan.excluded_patterns):
                    return None

                try:
                    # Scrape page
                    page_result = await self._scrape_page(url, plan)
                    self._scraped_pages[normalized_url] = page_result
                    scraped_count += 1

                    # Update progress
                    progress.pages_scraped = scraped_count
                    progress.current_url = url
                    progress.elapsed_seconds = (datetime.now() - progress.started_at).total_seconds()

                    if page_result.success:
                        progress.pages_successful += 1

                        # Evaluate quality
                        quality_decision = await self._evaluate_quality(
                            page_result.content, url, plan
                        )
                        page_result.quality = ContentQuality(quality_decision.action.value) if quality_decision.action != QualityAction.KEEP else ContentQuality.HIGH
                        page_result.quality_score = quality_decision.overall_score
                        page_result.quality_reasoning = quality_decision.reasoning

                        # Update quality stats
                        if page_result.quality == ContentQuality.HIGH:
                            progress.high_quality_count += 1
                        elif page_result.quality == ContentQuality.MEDIUM:
                            progress.medium_quality_count += 1
                        else:
                            progress.low_quality_count += 1

                        # Callback
                        if self.on_page_scraped:
                            self.on_page_scraped(page_result)

                    else:
                        progress.pages_failed += 1

                    # Rate limit detection and adaptation
                    adaptation = await self._check_and_adapt(page_result, plan)
                    if adaptation.action == AdaptationAction.ABORT:
                        logger.warning(f"Aborting: {adaptation.reasoning}")
                        abort_scraping = True
                        return page_result
                    elif adaptation.action == AdaptationAction.SLOW_DOWN and adaptation.new_delay:
                        plan.rate_limit_delay = adaptation.new_delay
                        progress.current_delay = adaptation.new_delay
                    elif adaptation.action == AdaptationAction.PAUSE and adaptation.pause_duration_seconds:
                        logger.info(f"Pausing for {adaptation.pause_duration_seconds}s")
                        await asyncio.sleep(adaptation.pause_duration_seconds)

                    # Progress callback
                    if self.on_progress:
                        self.on_progress(progress)

                    # Small delay between requests to be respectful
                    await asyncio.sleep(plan.rate_limit_delay)

                    return page_result

                except Exception as e:
                    logger.error(f"Error scraping {url}: {e}")
                    progress.pages_failed += 1
                    if self.on_error:
                        self.on_error(url, e)
                    return None

        # Main scraping loop - process in batches for concurrent execution
        while to_scrape and scraped_count < plan.max_pages and not abort_scraping:
            # Get batch of URLs to scrape concurrently
            batch_size = min(
                self.config.max_concurrent,
                plan.max_pages - scraped_count,
                len(to_scrape)
            )
            batch = [to_scrape.pop(0) for _ in range(batch_size)]

            # Scrape batch concurrently
            tasks = [scrape_one(url, depth) for url, depth in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results and discover new links
            for i, result in enumerate(batch_results):
                if isinstance(result, Exception):
                    logger.error(f"Batch scrape error: {result}")
                    continue
                if result and result.success:
                    results.append(result)
                    # Discover new links
                    url, depth = batch[i]
                    if depth < plan.max_depth:
                        new_urls = await self._discover_links(result, plan, depth)
                        for new_url, new_depth in new_urls:
                            new_normalized = self._normalize_url(new_url)
                            if new_normalized not in queued_normalized:
                                queued_normalized.add(new_normalized)
                                to_scrape.append((new_url, new_depth))

        # Post-process: Remove repeated content across pages (navigation/boilerplate)
        if self.config.remove_repeated_content and len(results) > 1:
            results = self._remove_repeated_content(results)

        # Complete
        plan.complete_execution(success=progress.pages_successful > 0)
        progress.status = "completed"

        # Summary
        summary = {
            "status": "completed",
            "plan_id": plan.id,
            "pages_scraped": scraped_count,
            "pages_successful": progress.pages_successful,
            "pages_failed": progress.pages_failed,
            "high_quality": progress.high_quality_count,
            "medium_quality": progress.medium_quality_count,
            "low_quality": progress.low_quality_count,
            "duration_seconds": progress.elapsed_seconds,
            "results": results,
            "decision_log": self._decision_log.to_dict() if self._decision_log else None,
        }

        logger.info(
            f"Scraping complete: {progress.pages_successful}/{scraped_count} successful, "
            f"{progress.high_quality_count} high quality"
        )

        return summary

    async def _scrape_page(self, url: str, plan: ScrapingPlan) -> PageResult:
        """Scrape a single page."""
        result = PageResult(url=url)

        # Choose scraping method based on strategy
        if plan.scraping_strategy == ScrapingStrategy.JAVASCRIPT_RENDER:
            # Always use JS rendering
            html, status = await self._scrape_with_js(url)
        elif plan.scraping_strategy == ScrapingStrategy.HYBRID:
            # Try static first, fall back to JS if content looks incomplete
            html, status = await self._scrape_with_fallback(url)
        else:
            # Static HTML scraping
            html, status = await self._scrape_static(url)

        result.status_code = status
        result.raw_html = html

        if 200 <= status < 300 and html:
            # Extract content
            result.content = self._extract_content(html, plan)
            result.title = self._extract_title(html)
            result.word_count = len(result.content.split())
            result.char_count = len(result.content)

        result.mark_complete()
        return result

    async def _scrape_with_fallback(self, url: str) -> tuple:
        """
        Try static scraping first, fall back to JS rendering if content seems incomplete.

        This is useful for HYBRID strategy where some pages are static and others
        require JavaScript rendering.
        """
        # First try static (faster)
        html, status = await self._scrape_static(url)

        if status != 200 or not html:
            # Static failed, try JS
            logger.debug(f"Static scrape failed for {url}, trying JS rendering")
            return await self._scrape_with_js(url)

        # Check if content looks incomplete (signs of JS-rendered content)
        needs_js = self._detect_needs_js_rendering(html)

        if needs_js:
            logger.debug(f"Detected JS-rendered content at {url}, re-scraping with browser")
            return await self._scrape_with_js(url)

        return html, status

    def _detect_needs_js_rendering(self, html: str) -> bool:
        """
        Detect if the page content suggests JavaScript rendering is needed.

        Returns True if:
        - Content is suspiciously short despite having JS frameworks
        - Contains hydration markers but no visible content
        - Has loading placeholders
        """
        # Check for JS framework indicators
        js_indicators = [
            r"__NEXT_DATA__",
            r"__NUXT__",
            r"data-reactroot",
            r"ng-app",
            r"v-cloak",
            r"window\.__INITIAL_STATE__",
        ]
        has_js_framework = any(re.search(p, html, re.IGNORECASE) for p in js_indicators)

        if not has_js_framework:
            return False

        # Extract visible text
        text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        # If JS framework detected but very little visible content, needs JS rendering
        if len(text) < 500:
            return True

        # Check for loading/placeholder indicators
        loading_patterns = [
            r"loading\.\.\.",
            r"please wait",
            r'class=["\'][^"\']*skeleton[^"\']*["\']',
            r'class=["\'][^"\']*placeholder[^"\']*["\']',
            r'class=["\'][^"\']*spinner[^"\']*["\']',
            r"<noscript>",
        ]
        if any(re.search(p, html, re.IGNORECASE) for p in loading_patterns):
            return True

        return False

    async def _scrape_static(self, url: str) -> tuple:
        """Scrape page with requests/aiohttp."""
        import aiohttp

        try:
            async with aiohttp.ClientSession() as session:
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                }
                async with session.get(
                    url, headers=headers, timeout=self.config.timeout
                ) as response:
                    html = await response.text()
                    return html, response.status
        except Exception as e:
            logger.warning(f"Static scrape failed for {url}: {e}")
            return "", 0

    async def _scrape_with_js(self, url: str) -> tuple:
        """Scrape page with JavaScript rendering."""
        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                page = await browser.new_page()

                try:
                    # Use domcontentloaded instead of networkidle for faster loading
                    response = await page.goto(
                        url,
                        wait_until="domcontentloaded",
                        timeout=self.config.timeout * 1000,
                    )
                    status = response.status if response else 0

                    # Wait briefly for JS to render (reduced from 2000ms)
                    await page.wait_for_timeout(500)

                    # Try to wait for main content to appear (with short timeout)
                    try:
                        await page.wait_for_selector(
                            'main, article, [role="main"], .content',
                            timeout=2000
                        )
                    except Exception:
                        pass  # Continue even if selector not found

                    html = await page.content()
                    return html, status
                finally:
                    await browser.close()

        except ImportError:
            logger.warning("Playwright not available, falling back to static")
            return await self._scrape_static(url)
        except Exception as e:
            logger.warning(f"JS scrape failed for {url}: {e}")
            return "", 0

    def _extract_content(self, html: str, plan: ScrapingPlan) -> str:
        """Extract main content from HTML."""
        # Try to use BeautifulSoup for more robust parsing (if available)
        try:
            from bs4 import BeautifulSoup
            return self._extract_content_bs4(html, plan)
        except ImportError:
            return self._extract_content_regex(html, plan)

    def _extract_content_bs4(self, html: str, plan: ScrapingPlan) -> str:
        """Extract content using BeautifulSoup (more robust)."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, 'html.parser')

        # Remove noise elements first (scripts, styles, etc.)
        noise_tags = [
            'script', 'style', 'noscript', 'iframe', 'svg',
            'canvas', 'video', 'audio', 'source', 'track',
            'object', 'embed', 'applet', 'template',
        ]
        for tag in soup(noise_tags):
            tag.decompose()

        # Remove HTML comments
        from bs4 import Comment
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()

        # Remove navigation elements comprehensively
        nav_tags = ['nav', 'header', 'footer', 'aside']
        for tag in soup(nav_tags):
            tag.decompose()

        # Remove elements with navigation roles
        for elem in soup.find_all(attrs={'role': 'navigation'}):
            elem.decompose()
        for elem in soup.find_all(attrs={'role': 'banner'}):
            elem.decompose()
        for elem in soup.find_all(attrs={'role': 'contentinfo'}):
            elem.decompose()

        # Remove elements with navigation-related class patterns
        nav_class_patterns = [
            'sidebar', 'side-bar', 'sidenav', 'side-nav', 'left-nav', 'right-nav',
            'toc', 'table-of-contents', 'tableofcontents',
            'menu', 'navigation', 'navbar', 'nav-bar', 'topnav', 'top-nav',
            'breadcrumb', 'breadcrumbs',
            'footer', 'header', 'masthead',
            'skip-link', 'skip-nav',
        ]

        def has_nav_class(elem):
            """Check if element has a navigation-related class."""
            classes = elem.get('class', [])
            if not classes:
                return False
            class_str = ' '.join(classes).lower()
            return any(pattern in class_str for pattern in nav_class_patterns)

        # Remove elements with nav-related classes
        for elem in soup.find_all(has_nav_class):
            elem.decompose()

        # Remove elements with nav-related IDs
        nav_id_patterns = [
            'sidebar', 'sidenav', 'side-nav', 'left-nav', 'right-nav',
            'toc', 'table-of-contents', 'menu', 'navigation', 'navbar',
            'footer', 'header', 'nav', 'breadcrumb',
        ]

        def has_nav_id(elem):
            """Check if element has a navigation-related ID."""
            elem_id = elem.get('id', '')
            if not elem_id:
                return False
            id_lower = elem_id.lower()
            return any(pattern in id_lower for pattern in nav_id_patterns)

        for elem in soup.find_all(has_nav_id):
            elem.decompose()

        # Remove elements to skip from plan
        for selector in plan.common_elements_to_skip:
            if selector.startswith("."):
                # Class selector
                for elem in soup.find_all(class_=selector[1:]):
                    elem.decompose()
            elif selector.startswith("#"):
                # ID selector
                elem = soup.find(id=selector[1:])
                if elem:
                    elem.decompose()
            else:
                # Tag selector
                for elem in soup.find_all(selector):
                    elem.decompose()

        # Try to find main content area
        content_elem = None
        content_selectors = ['main', 'article', '[role="main"]']
        for sel in content_selectors:
            if sel.startswith('['):
                # Attribute selector
                content_elem = soup.find(attrs={'role': 'main'})
            else:
                content_elem = soup.find(sel)
            if content_elem:
                break

        # Fallback to common content containers
        if not content_elem:
            for id_name in ['content', 'main-content', 'main', 'article', 'page-content', 'docs-content']:
                content_elem = soup.find(id=id_name)
                if content_elem:
                    break

        if not content_elem:
            for class_name in ['content', 'main-content', 'article', 'post', 'entry', 'page-content', 'docs-content']:
                content_elem = soup.find(class_=class_name)
                if content_elem:
                    break

        # Use body or entire soup if no content area found
        if not content_elem:
            content_elem = soup.find('body') or soup

        # Get text content
        text = content_elem.get_text(separator=' ', strip=True)

        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    def _extract_content_regex(self, html: str, plan: ScrapingPlan) -> str:
        """Extract content using regex (fallback when BeautifulSoup unavailable)."""
        # Remove scripts, styles, and other noise elements first
        noise_patterns = [
            r"<script[^>]*>.*?</script>",
            r"<style[^>]*>.*?</style>",
            r"<noscript[^>]*>.*?</noscript>",
            r"<iframe[^>]*>.*?</iframe>",
            r"<svg[^>]*>.*?</svg>",
            r"<canvas[^>]*>.*?</canvas>",
            r"<template[^>]*>.*?</template>",
            r"<!--.*?-->",  # HTML comments
        ]
        for pattern in noise_patterns:
            html = re.sub(pattern, "", html, flags=re.DOTALL | re.IGNORECASE)

        # Remove navigation elements
        nav_tag_patterns = [
            r"<nav[^>]*>.*?</nav>",
            r"<header[^>]*>.*?</header>",
            r"<footer[^>]*>.*?</footer>",
            r"<aside[^>]*>.*?</aside>",
        ]
        for pattern in nav_tag_patterns:
            html = re.sub(pattern, "", html, flags=re.DOTALL | re.IGNORECASE)

        # Remove elements with navigation-related classes
        nav_class_patterns = [
            r'<[^>]*class=["\'][^"\']*\b(sidebar|sidenav|side-nav|toc|menu|navigation|navbar|breadcrumb)\b[^"\']*["\'][^>]*>.*?</[^>]+>',
        ]
        for pattern in nav_class_patterns:
            html = re.sub(pattern, "", html, flags=re.DOTALL | re.IGNORECASE)

        # Remove elements to skip from plan
        for selector in plan.common_elements_to_skip:
            # Simple regex-based removal
            if selector.startswith("."):
                class_name = selector[1:]
                pattern = f'<[^>]*class=["\'][^"\']*\\b{class_name}\\b[^"\']*["\'][^>]*>.*?</[^>]+>'
            elif selector.startswith("#"):
                id_name = selector[1:]
                pattern = f'<[^>]*id=["\']{ id_name}["\'][^>]*>.*?</[^>]+>'
            else:
                pattern = f"<{selector}[^>]*>.*?</{selector}>"
            html = re.sub(pattern, "", html, flags=re.DOTALL | re.IGNORECASE)

        # Try content selectors
        content = ""
        content_patterns = [
            r"<main[^>]*>(.*?)</main>",
            r"<article[^>]*>(.*?)</article>",
            r'<div[^>]*class=["\'][^"\']*\bcontent\b[^"\']*["\'][^>]*>(.*?)</div>',
            r'<div[^>]*id=["\']content["\'][^>]*>(.*?)</div>',
        ]

        for pattern in content_patterns:
            match = re.search(pattern, html, re.DOTALL | re.IGNORECASE)
            if match:
                content = match.group(1)
                break

        if not content:
            content = html

        # Remove remaining tags
        content = re.sub(r"<[^>]+>", " ", content)

        # Decode entities
        content = re.sub(r"&nbsp;", " ", content)
        content = re.sub(r"&[a-zA-Z]+;", " ", content)

        # Normalize whitespace
        content = re.sub(r"\s+", " ", content)

        return content.strip()

    def _extract_title(self, html: str) -> str:
        """Extract page title."""
        match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
        return match.group(1).strip() if match else ""

    async def _discover_links(
        self, page_result: PageResult, plan: ScrapingPlan, current_depth: int
    ) -> List[tuple]:
        """Discover new links to scrape."""
        if not page_result.raw_html:
            return []

        base_domain = urlparse(page_result.url).netloc

        links_result = self.tools["discover_links"].execute(
            html=page_result.raw_html,
            base_url=page_result.url,
            allowed_domains=[base_domain],
            excluded_patterns=plan.excluded_patterns,
        )

        # Get new content links
        new_urls = []
        for link in links_result.get("classified", {}).get("content_links", []):
            url = link.get("url")
            if url and link.get("is_new", True):
                # Prioritize based on patterns
                priority_boost = any(
                    re.search(p, url, re.IGNORECASE) for p in plan.priority_patterns
                )
                if priority_boost:
                    new_urls.insert(0, (url, current_depth + 1))
                else:
                    new_urls.append((url, current_depth + 1))

        return new_urls[:20]  # Limit new URLs per page

    async def _evaluate_quality(
        self, content: str, url: str, plan: ScrapingPlan
    ) -> QualityDecision:
        """Evaluate content quality."""
        # First use tool
        tool_result = self.tools["score_quality"].execute(content, url)

        # Quick decisions for clear cases
        if tool_result["score"] > 0.8:
            return QualityDecision(
                action=QualityAction.KEEP,
                overall_score=tool_result["score"],
                reasoning=tool_result["reasoning"],
            )
        elif tool_result["score"] < 0.2:
            return QualityDecision(
                action=QualityAction.SKIP,
                overall_score=tool_result["score"],
                reasoning=tool_result["reasoning"],
            )

        # Use LLM for borderline cases
        if self.llm and self.config.use_llm_for_quality:
            try:
                prompt = ScrapingPrompts.create_quality_prompt(content, url)
                response = await self._invoke_llm(prompt)
                return self._parse_quality_response(response, tool_result)
            except Exception as e:
                logger.warning(f"LLM quality evaluation failed: {e}")

        # Fallback to tool result
        action = QualityAction.KEEP if tool_result["decision"] == "keep" else QualityAction.SKIP
        return QualityDecision(
            action=action,
            overall_score=tool_result["score"],
            reasoning=tool_result["reasoning"],
        )

    def _parse_quality_response(
        self, response: str, tool_result: Dict[str, Any]
    ) -> QualityDecision:
        """Parse LLM quality evaluation response."""
        decision = QualityDecision(
            action=QualityAction.KEEP,
            overall_score=tool_result.get("score", 0.5),
            reasoning=tool_result.get("reasoning", ""),
        )

        json_match = re.search(r"\{[\s\S]*\}", response)
        if json_match:
            try:
                data = json.loads(json_match.group())

                # Map action
                action_map = {
                    "keep": QualityAction.KEEP,
                    "summarize": QualityAction.SUMMARIZE,
                    "extract_key": QualityAction.EXTRACT_KEY,
                    "skip": QualityAction.SKIP,
                    "flag_review": QualityAction.FLAG_REVIEW,
                }
                action_str = data.get("action", "keep").lower()
                decision.action = action_map.get(action_str, QualityAction.KEEP)

                # Scores
                scores = data.get("scores", {})
                decision.information_density = scores.get("information_density", 5) / 10
                decision.relevance = scores.get("relevance", 5) / 10
                decision.uniqueness = scores.get("uniqueness", 5) / 10
                decision.structure_quality = scores.get("quality", 5) / 10
                decision.overall_score = data.get("overall_score", decision.overall_score)

                decision.reasoning = data.get("reasoning", "")
                decision.key_topics = data.get("key_topics", [])
                decision.detected_content_type = data.get("content_type", "")
                decision.issues = data.get("issues", [])

            except json.JSONDecodeError:
                pass

        return decision

    async def _check_and_adapt(
        self, page_result: PageResult, plan: ScrapingPlan
    ) -> AdaptationDecision:
        """Check for issues and adapt strategy."""
        # Rate limit detection
        rate_info = self.tools["detect_rate_limit"].execute(
            status_code=page_result.status_code,
            response_time=page_result.duration_seconds or 0,
            error=page_result.error,
        )

        # Update current delay
        if rate_info.get("recommended_delay"):
            self.tools["detect_rate_limit"].update_delay(rate_info["recommended_delay"])

        # Quick decisions
        if rate_info.get("action") == "continue":
            return AdaptationDecision(action=AdaptationAction.CONTINUE)

        # Use LLM for complex adaptation
        if self.llm and self.config.use_llm_for_adaptation:
            history = (
                [d for d in self._decision_log.decisions if d.get("phase") == "execution"]
                if self._decision_log
                else []
            )

            try:
                prompt = ScrapingPrompts.create_adaptation_prompt(
                    rate_info=rate_info,
                    page_result=page_result,
                    history=history[-5:],
                    current_plan=plan,
                )
                response = await self._invoke_llm(prompt)
                decision = self._parse_adaptation_response(response)

                if self._decision_log:
                    self._decision_log.add_adaptation_decision(decision)

                if self.on_decision:
                    self.on_decision({
                        "type": "adaptation",
                        "action": decision.action.value,
                        "reasoning": decision.reasoning,
                    })

                return decision

            except Exception as e:
                logger.warning(f"LLM adaptation failed: {e}")

        # Rule-based fallback
        action_map = {
            "slow_down": AdaptationAction.SLOW_DOWN,
            "speed_up": AdaptationAction.SPEED_UP,
            "wait": AdaptationAction.PAUSE,
        }
        action = action_map.get(rate_info.get("action", "continue"), AdaptationAction.CONTINUE)

        return AdaptationDecision(
            action=action,
            reasoning=rate_info.get("reasoning", ""),
            new_delay=rate_info.get("recommended_delay"),
        )

    def _parse_adaptation_response(self, response: str) -> AdaptationDecision:
        """Parse LLM adaptation response."""
        decision = AdaptationDecision(action=AdaptationAction.CONTINUE)

        json_match = re.search(r"\{[\s\S]*\}", response)
        if json_match:
            try:
                data = json.loads(json_match.group())

                action_map = {
                    "continue": AdaptationAction.CONTINUE,
                    "slow_down": AdaptationAction.SLOW_DOWN,
                    "speed_up": AdaptationAction.SPEED_UP,
                    "skip_pattern": AdaptationAction.SKIP_PATTERN,
                    "change_strategy": AdaptationAction.CHANGE_STRATEGY,
                    "pause": AdaptationAction.PAUSE,
                    "abort": AdaptationAction.ABORT,
                }
                action_str = data.get("action", "continue").lower()
                decision.action = action_map.get(action_str, AdaptationAction.CONTINUE)

                decision.reasoning = data.get("reasoning", "")
                decision.confidence = data.get("confidence", 0.7)
                decision.new_delay = data.get("new_delay")
                decision.skip_pattern = data.get("skip_pattern")
                decision.new_strategy = data.get("new_strategy")
                decision.pause_duration_seconds = data.get("pause_duration")
                decision.abort_reason = data.get("abort_reason")

            except json.JSONDecodeError:
                decision.reasoning = response[:200]

        return decision

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    async def _fetch_page(self, url: str) -> str:
        """Fetch page content."""
        html, _ = await self._scrape_static(url)
        return html

    async def _invoke_llm(self, prompt: str) -> str:
        """Invoke LLM with prompt."""
        if hasattr(self.llm, "ainvoke"):
            response = await self.llm.ainvoke(prompt)
        else:
            # Sync fallback
            response = self.llm.invoke(prompt)

        return response.content if hasattr(response, "content") else str(response)

    def approve_plan(self, notes: str = "") -> bool:
        """Approve the current plan."""
        if self.current_plan:
            self.current_plan.approve("user", notes)
            return True
        return False

    def get_status(self) -> Dict[str, Any]:
        """Get current agent status."""
        return {
            "has_plan": self.current_plan is not None,
            "plan_id": self.current_plan.id if self.current_plan else None,
            "plan_approved": self.current_plan.approved if self.current_plan else False,
            "plan_status": self.current_plan.status if self.current_plan else None,
            "pages_scraped": len(self._scraped_pages),
            "has_llm": self.llm is not None,
        }

    def get_results(self) -> List[PageResult]:
        """Get all scraped page results."""
        return list(self._scraped_pages.values())

    def get_decision_log(self) -> Optional[Dict[str, Any]]:
        """Get the decision log."""
        return self._decision_log.to_dict() if self._decision_log else None

    def reset(self) -> None:
        """Reset agent state for new scraping session."""
        self.current_plan = None
        self._scraped_pages.clear()
        self._decision_log = None
        self.tools["score_quality"].reset_deduplication()
        self.tools["detect_rate_limit"].reset()
        self.tools["discover_links"].reset()

    def _normalize_url(self, url: str) -> str:
        """
        Normalize URL for deduplication.

        Handles:
        - Trailing slashes
        - Fragment removal
        - Query parameter ordering
        """
        # Remove fragment
        url, _ = urldefrag(url)
        parsed = urlparse(url)

        # Remove trailing slash (but keep root path)
        path = parsed.path.rstrip("/") or "/"

        # Sort query parameters for consistent comparison
        query = parsed.query
        if query:
            params = sorted(query.split("&"))
            query = "&".join(params)

        # Reconstruct normalized URL
        normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
        if query:
            normalized += f"?{query}"

        return normalized

    def _remove_repeated_content(self, results: List[PageResult]) -> List[PageResult]:
        """
        Remove repeated content (navigation/boilerplate) that appears across multiple pages.

        This detects common text blocks that appear on most pages and removes them,
        as they're likely navigation menus, sidebars, or footer content.
        """
        if len(results) < 2:
            return results

        # Get content from all pages
        contents = [r.content for r in results if r.content]
        if len(contents) < 2:
            return results

        def find_common_block(texts: List[str], min_occurrence: float = 0.6, min_words: int = 15) -> str:
            """
            Find a common block of text that appears in most pages.
            Uses sliding window to find repeated sequences, not just prefixes.
            """
            if not texts or len(texts) < 2:
                return ""

            # Build word sequences from first few texts to find patterns
            all_words_lists = [t.split() for t in texts[:5]]  # Sample first 5 texts

            # Try to find common sequences using n-grams
            best_match = ""
            best_match_count = 0

            # Check sequences of different lengths (15-100 words)
            for seq_len in range(min_words, min(100, min(len(w) for w in all_words_lists) // 2)):
                # Get sequences from first text
                words = all_words_lists[0]
                for start in range(0, min(200, len(words) - seq_len)):  # Check first 200 positions
                    sequence = ' '.join(words[start:start + seq_len])

                    # Count occurrences across all texts
                    matches = sum(1 for t in texts if sequence in t)

                    if matches / len(texts) >= min_occurrence and matches > best_match_count:
                        # Found a better match, try to extend it
                        extended = sequence
                        for ext_len in range(seq_len + 1, min(150, len(words) - start)):
                            ext_sequence = ' '.join(words[start:start + ext_len])
                            ext_matches = sum(1 for t in texts if ext_sequence in t)
                            if ext_matches / len(texts) >= min_occurrence:
                                extended = ext_sequence
                            else:
                                break

                        if len(extended.split()) > len(best_match.split()):
                            best_match = extended
                            best_match_count = matches

                # Early exit if we found a good match
                if len(best_match.split()) >= 50:
                    break

            return best_match

        # Iteratively find and remove multiple common blocks
        total_removed_words = 0
        max_iterations = 5  # Prevent infinite loops

        for iteration in range(max_iterations):
            # Get current content state
            current_contents = [r.content for r in results if r.content]
            if len(current_contents) < 2:
                break

            common_block = find_common_block(current_contents)
            block_words = len(common_block.split()) if common_block else 0

            if block_words < 15:
                break  # No more significant common blocks

            # Remove common block from all results
            removed_count = 0
            for result in results:
                if result.content and common_block in result.content:
                    content = result.content.replace(common_block, ' ', 1)  # Remove first occurrence
                    content = ' '.join(content.split())  # Normalize whitespace
                    result.content = content
                    result.word_count = len(content.split())
                    removed_count += 1

            if removed_count == 0:
                break

            total_removed_words += block_words
            logger.debug(f"Iteration {iteration + 1}: Removed {block_words}-word block from {removed_count} pages")

        if total_removed_words > 0:
            logger.info(f"Removed repeated content: {total_removed_words} total words across multiple blocks")

        return results
