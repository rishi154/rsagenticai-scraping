"""
Prompts for the AI Scraping Agent's LLM interactions.

These prompts guide the LLM to make intelligent decisions about:
- Scraping strategy selection
- Content quality evaluation
- Adaptive behavior during scraping
- Selector discovery
"""

from typing import Any, Dict, List, Optional


class ScrapingPrompts:
    """Collection of prompts for the scraping agent's LLM calls."""

    @staticmethod
    def create_plan_prompt(urls: List[str], analyses: List[Dict[str, Any]]) -> str:
        """
        Create prompt for scraping plan generation.

        Args:
            urls: Target URLs to scrape
            analyses: Page analysis results from sampling

        Returns:
            Prompt string for LLM
        """
        # Format analyses for prompt
        analysis_text = ""
        for i, a in enumerate(analyses, 1):
            analysis_text += f"""
Page {i}: {a.get('url', 'Unknown')}
  - Dynamic content: {a.get('analysis', {}).get('has_dynamic_content', False)}
  - Code blocks: {a.get('analysis', {}).get('has_code_blocks', False)}
  - Tables: {a.get('analysis', {}).get('has_tables', False)}
  - Content selectors: {a.get('analysis', {}).get('content_selectors', [])}
  - Framework detected: {a.get('analysis', {}).get('framework_detected', 'None')}
  - Content type: {a.get('analysis', {}).get('content_type_guess', 'Unknown')}
  - Complexity: {a.get('analysis', {}).get('structure_complexity', 'Unknown')}
  - Links found: {a.get('links', {}).get('stats', {})}
"""

        return f"""You are an expert web scraping strategist. Analyze these websites and create an optimal scraping plan.

TARGET URLS:
{chr(10).join(f'- {url}' for url in urls[:10])}
{f'... and {len(urls) - 10} more' if len(urls) > 10 else ''}

PAGE ANALYSES:
{analysis_text}

Based on this analysis, create a comprehensive scraping plan. Consider:

1. **Scraping Strategy** (choose one):
   - static_html: Fast requests-based scraping for simple static sites
   - js_render: Playwright/browser rendering for SPAs and dynamic content
   - api_discovery: If site has accessible underlying API
   - sitemap_based: Use sitemap.xml for comprehensive URL discovery
   - hybrid: Mix strategies based on page type

2. **Chunking Strategy** (choose one):
   - semantic: For prose, documentation - respects sentence/paragraph boundaries
   - code_aware: For technical docs - keeps code blocks intact
   - heading_based: For well-structured docs - splits on headers
   - fixed_size: When structure varies - consistent chunk sizes
   - paragraph: One chunk per paragraph

3. **Scope Recommendations**:
   - max_pages: Reasonable limit based on site size
   - max_depth: How deep to crawl from seed URLs
   - rate_limit_delay: Seconds between requests (be respectful)

4. **Risk Assessment**:
   - Potential issues (rate limiting, anti-bot measures, etc.)
   - Suggested mitigations

5. **Content Optimization**:
   - Elements to skip (navigation, footers, sidebars)
   - Deduplication strategies

Respond with a JSON object:
{{
    "scraping_strategy": "static_html|js_render|api_discovery|sitemap_based|hybrid",
    "chunking_strategy": "semantic|code_aware|heading_based|fixed_size|paragraph",
    "max_pages": <recommended_limit>,
    "max_depth": <recommended_depth>,
    "delay": <seconds_between_requests>,
    "exclude_patterns": ["pattern1", "pattern2"],
    "skip_selectors": ["nav", "footer", ".sidebar"],
    "priority_patterns": ["/docs/", "/api/"],
    "reasoning": "Detailed explanation of your strategy choices",
    "confidence": <0.0-1.0>,
    "risks": ["risk1", "risk2"],
    "mitigations": ["mitigation1", "mitigation2"],
    "estimated_pages": <estimated_total>,
    "estimated_time_seconds": <estimated_duration>,
    "alternatives": [
        {{"strategy": "alternative_strategy", "confidence": 0.7, "reasoning": "why this could work"}}
    ]
}}

Important: Be conservative with estimates and delays. It's better to be slower and more reliable than fast and blocked.
"""

    @staticmethod
    def create_adaptation_prompt(
        rate_info: Dict[str, Any],
        page_result: Any,
        history: List[Any],
        current_plan: Any,
    ) -> str:
        """
        Create prompt for adaptation decisions during scraping.

        Args:
            rate_info: Rate limiting detection results
            page_result: Result of the last scraped page
            history: Recent adaptation decision history
            current_plan: Current scraping plan

        Returns:
            Prompt string for LLM
        """
        history_text = ""
        for h in history[-5:]:  # Last 5 decisions
            action = h.action.value if hasattr(h.action, 'value') else h.action
            history_text += f"  - {action}: {h.reasoning}\n"

        page_quality = page_result.quality.value if hasattr(page_result.quality, 'value') else str(page_result.quality)
        plan_strategy = current_plan.scraping_strategy.value if hasattr(current_plan.scraping_strategy, 'value') else str(current_plan.scraping_strategy)

        return f"""You are managing an active web scraping operation. Based on recent observations, decide how to adapt.

CURRENT SITUATION:
- URL just processed: {page_result.url}
- Status code: {page_result.status_code}
- Response time: {page_result.duration_seconds:.2f}s if page_result.duration_seconds else 'N/A'
- Content quality: {page_quality}
- Content length: {page_result.word_count} words
- Error: {page_result.error or 'None'}

RATE LIMIT DETECTION:
- Rate limited: {rate_info.get('rate_limited', False)}
- Explicit (429/Retry-After): {rate_info.get('explicit', False)}
- Current delay: {rate_info.get('stats', {}).get('current_delay', 1.0)}s
- Detection reasoning: {rate_info.get('reasoning', 'None')}
- Consecutive errors: {rate_info.get('stats', {}).get('consecutive_errors', 0)}
- Consecutive rate limits: {rate_info.get('stats', {}).get('consecutive_rate_limits', 0)}

RECENT ADAPTATIONS:
{history_text if history_text else '  None yet'}

CURRENT PLAN:
- Strategy: {plan_strategy}
- Current delay: {current_plan.rate_limit_delay}s
- Max pages: {current_plan.max_pages}
- Pages scraped so far: (check stats)

Decide the best action to take. Options:
- continue: Keep going with current settings
- slow_down: Increase delay between requests
- speed_up: Decrease delay (only if clearly safe)
- skip_pattern: Skip URLs matching a pattern (if seeing repeated failures)
- change_strategy: Switch scraping strategy (e.g., static to js_render)
- pause: Temporarily pause (if getting blocked)
- abort: Stop scraping entirely (only for serious, unrecoverable issues)

Respond with JSON:
{{
    "action": "continue|slow_down|speed_up|skip_pattern|change_strategy|pause|abort",
    "reasoning": "Detailed explanation of why this action",
    "confidence": <0.0-1.0>,
    "new_delay": <if slow_down or speed_up, new delay in seconds>,
    "skip_pattern": "<if skip_pattern, the pattern to skip>",
    "new_strategy": "<if change_strategy, the new strategy>",
    "pause_duration": <if pause, seconds to pause>,
    "abort_reason": "<if abort, detailed reason>"
}}

Be conservative: prefer slowing down over aborting, and only abort for serious issues.
"""

    @staticmethod
    def create_quality_prompt(
        content: str,
        url: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Create prompt for content quality evaluation.

        Args:
            content: Text content to evaluate
            url: URL of the content
            context: Optional context (topic, keywords, etc.)

        Returns:
            Prompt string for LLM
        """
        context = context or {}
        topic = context.get("topic", "general")
        keywords = context.get("keywords", [])

        content_preview = content[:3000] if len(content) > 3000 else content
        content_truncated = len(content) > 3000

        keywords_text = f"\nExpected keywords: {', '.join(keywords)}" if keywords else ""

        return f"""Evaluate this scraped content for inclusion in a knowledge base.

URL: {url}
Expected topic: {topic}{keywords_text}

CONTENT ({len(content)} characters total{', showing first 3000' if content_truncated else ''}):
---
{content_preview}
---

Evaluate the content on these criteria (score 1-10 for each):

1. **Information Density**: How much useful, substantive information does it contain?
   - 1-3: Mostly filler, navigation, or boilerplate
   - 4-6: Some useful information mixed with fluff
   - 7-10: Rich with valuable, actionable information

2. **Relevance**: How well does it match the expected topic?
   - 1-3: Off-topic or tangentially related
   - 4-6: Somewhat relevant
   - 7-10: Highly relevant and on-topic

3. **Quality**: Is it well-written, accurate, and well-structured?
   - 1-3: Poorly written, disorganized, or potentially inaccurate
   - 4-6: Acceptable quality
   - 7-10: High quality, professional content

4. **Uniqueness**: Is this content unique or likely duplicated elsewhere?
   - 1-3: Boilerplate, commonly seen across many pages
   - 4-6: Some unique content mixed with common elements
   - 7-10: Unique, valuable content

Based on your evaluation, decide:
- KEEP: High value content, include as-is in the knowledge base
- SUMMARIZE: Useful but verbose, should be condensed before inclusion
- EXTRACT_KEY: Only extract key facts/information
- SKIP: Low value, boilerplate, or duplicate - don't include
- FLAG_REVIEW: Uncertain, needs human review

Respond with JSON:
{{
    "scores": {{
        "information_density": <1-10>,
        "relevance": <1-10>,
        "quality": <1-10>,
        "uniqueness": <1-10>
    }},
    "overall_score": <0.0-1.0>,
    "quality": "high|medium|low",
    "action": "keep|summarize|extract_key|skip|flag_review",
    "reasoning": "Brief explanation of your evaluation",
    "key_topics": ["topic1", "topic2"],
    "issues": ["issue1", "issue2"],
    "content_type": "documentation|tutorial|api_reference|blog|product|other"
}}
"""

    @staticmethod
    def create_selector_discovery_prompt(html_sample: str, url: str) -> str:
        """
        Create prompt for discovering optimal CSS selectors.

        Args:
            html_sample: Sample HTML to analyze
            url: URL of the page

        Returns:
            Prompt string for LLM
        """
        # Truncate HTML if too long, but try to preserve structure
        if len(html_sample) > 8000:
            # Try to get head + start of body
            html_sample = html_sample[:8000] + "\n... [truncated]"

        return f"""Analyze this HTML and identify the best CSS selectors for content extraction.

URL: {url}

HTML STRUCTURE:
---
{html_sample}
---

Identify:
1. **Main Content Selector**: The CSS selector for the primary content container
2. **Exclude Selectors**: Elements to exclude (navigation, ads, footers, sidebars)
3. **Special Content**: Selectors for code blocks, tables, or other special content

Consider:
- Prefer semantic selectors (main, article) over class-based when available
- Identify patterns that would work across similar pages on this site
- Note any dynamic content indicators

Respond with JSON:
{{
    "main_content_selector": "main|article|.content|#main-content",
    "fallback_selectors": ["article", ".post-content", "body"],
    "exclude_selectors": ["nav", "header", "footer", ".sidebar", ".advertisement"],
    "special_content": {{
        "code_blocks": "pre, .highlight, .code-block",
        "tables": "table.data-table",
        "images": ".content img"
    }},
    "confidence": <0.0-1.0>,
    "reasoning": "Brief explanation of selector choices",
    "site_patterns": "Description of observed patterns that could help with other pages"
}}
"""

    @staticmethod
    def create_error_recovery_prompt(
        error: str,
        url: str,
        retry_count: int,
        context: Dict[str, Any],
    ) -> str:
        """
        Create prompt for error recovery decisions.

        Args:
            error: Error message
            url: URL that failed
            retry_count: Number of retries attempted
            context: Additional context

        Returns:
            Prompt string for LLM
        """
        return f"""A scraping error occurred. Decide how to handle it.

ERROR DETAILS:
- URL: {url}
- Error: {error}
- Retry attempts: {retry_count}
- Max retries: {context.get('max_retries', 3)}

CONTEXT:
- Scraping strategy: {context.get('strategy', 'unknown')}
- Current delay: {context.get('delay', 1.0)}s
- Recent success rate: {context.get('success_rate', 'unknown')}
- Similar errors recently: {context.get('similar_errors', 0)}

Common error patterns:
- Timeout: Site might be slow, try increasing timeout or delay
- Connection refused: Site might be blocking, try different approach
- 403 Forbidden: Access denied, might need headers or different strategy
- 404 Not Found: Page doesn't exist, skip it
- SSL Error: Certificate issues, might need to handle differently

Decide the best recovery action:

Respond with JSON:
{{
    "action": "retry|skip|change_strategy|abort_url|abort_all",
    "reasoning": "Why this action is appropriate",
    "modifications": {{
        "increase_timeout": <true|false>,
        "increase_delay": <true|false>,
        "new_delay": <if increasing, new delay>,
        "try_js_render": <true|false>,
        "add_headers": {{"User-Agent": "...", "Accept": "..."}}
    }},
    "should_skip_similar": <true|false>,
    "skip_pattern": "<if should_skip_similar, pattern to skip>"
}}
"""

    @staticmethod
    def create_summary_prompt(results_summary: Dict[str, Any]) -> str:
        """
        Create prompt for summarizing scraping results.

        Args:
            results_summary: Summary statistics of scraping operation

        Returns:
            Prompt string for LLM
        """
        return f"""Summarize this web scraping operation and provide insights.

SCRAPING RESULTS:
- Total pages attempted: {results_summary.get('total_attempted', 0)}
- Successfully scraped: {results_summary.get('successful', 0)}
- Failed: {results_summary.get('failed', 0)}
- Skipped (quality): {results_summary.get('skipped_quality', 0)}
- Skipped (duplicate): {results_summary.get('skipped_duplicate', 0)}

QUALITY BREAKDOWN:
- High quality: {results_summary.get('high_quality', 0)}
- Medium quality: {results_summary.get('medium_quality', 0)}
- Low quality: {results_summary.get('low_quality', 0)}

TIMING:
- Total duration: {results_summary.get('duration_seconds', 0):.1f} seconds
- Average per page: {results_summary.get('avg_time_per_page', 0):.2f} seconds
- Rate limited: {results_summary.get('rate_limited_count', 0)} times

ADAPTATIONS MADE:
{chr(10).join(f"- {a}" for a in results_summary.get('adaptations', ['None']))}

Provide a brief summary including:
1. Overall assessment of the scraping operation
2. Content quality overview
3. Any issues encountered and how they were handled
4. Recommendations for future scrapes of similar sites

Respond with JSON:
{{
    "summary": "2-3 sentence overview",
    "success_assessment": "excellent|good|moderate|poor",
    "quality_assessment": "excellent|good|moderate|poor",
    "key_issues": ["issue1", "issue2"],
    "recommendations": ["recommendation1", "recommendation2"],
    "estimated_useful_content_percent": <0-100>
}}
"""
