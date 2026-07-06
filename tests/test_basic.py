"""
Basic tests for rsagenticai-scraping package
"""
import pytest


class TestImports:
    """Test that main classes can be imported."""

    def test_new_agent_imports(self):
        """Test new AI-powered agent imports."""
        from rsagenticai_scraping import (
            ScrapingAgent,
            ScrapingAgentConfig,
            ScrapingPlan,
            ScrapingStrategy,
            ChunkingStrategy,
            PageResult,
            ContentQuality,
        )

        assert ScrapingAgent is not None
        assert ScrapingAgentConfig is not None
        assert ScrapingPlan is not None
        assert ScrapingStrategy is not None
        assert ChunkingStrategy is not None
        assert PageResult is not None
        assert ContentQuality is not None

    def test_executor_imports(self):
        """Test executor and task queue imports."""
        from rsagenticai_scraping import (
            AsyncScrapingExecutor,
            TaskQueue,
            ScrapingTask,
            TaskStatus,
            TaskPriority,
        )

        assert AsyncScrapingExecutor is not None
        assert TaskQueue is not None
        assert ScrapingTask is not None
        assert TaskStatus is not None
        assert TaskPriority is not None

    def test_store_imports(self):
        """Test content store imports."""
        from rsagenticai_scraping import ContentStore, StoredContent

        assert ContentStore is not None
        assert StoredContent is not None

    def test_tools_imports(self):
        """Test agent tools imports."""
        from rsagenticai_scraping import (
            PageAnalyzerTool,
            QualityScorerTool,
            RateDetectorTool,
            LinkDiscovererTool,
        )

        assert PageAnalyzerTool is not None
        assert QualityScorerTool is not None
        assert RateDetectorTool is not None
        assert LinkDiscovererTool is not None

    def test_legacy_imports(self):
        """Test legacy component imports."""
        from rsagenticai_scraping import (
            ProductionScraper,
            WebScraper,
            ContentValidator,
            StrategyAdvisor,
            BaseScraper,
        )

        assert ProductionScraper is not None
        assert WebScraper is not None
        assert ContentValidator is not None
        assert StrategyAdvisor is not None
        assert BaseScraper is not None

    def test_deprecated_imports_warn(self):
        """Test that deprecated classes emit warnings."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from rsagenticai_scraping import StaticWebScraper

            StaticWebScraper()

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()


class TestScrapingAgent:
    """Test ScrapingAgent functionality."""

    def test_agent_creation_no_llm(self):
        """Test creating agent without LLM."""
        from rsagenticai_scraping import ScrapingAgent

        agent = ScrapingAgent()

        assert agent is not None
        assert agent.llm is None
        assert agent.config is not None

    def test_agent_creation_with_config(self):
        """Test creating agent with custom config."""
        from rsagenticai_scraping import ScrapingAgent, ScrapingAgentConfig

        config = ScrapingAgentConfig(
            max_pages=50,
            max_depth=2,
            default_delay=2.0,
            require_approval=False,
        )
        agent = ScrapingAgent(config=config)

        assert agent.config.max_pages == 50
        assert agent.config.max_depth == 2
        assert agent.config.default_delay == 2.0
        assert agent.config.require_approval is False

    def test_agent_creation_with_dict_config(self):
        """Test creating agent with dict config."""
        from rsagenticai_scraping import ScrapingAgent

        agent = ScrapingAgent(config={"max_pages": 25, "max_depth": 1})

        assert agent.config.max_pages == 25
        assert agent.config.max_depth == 1

    def test_agent_tools_initialized(self):
        """Test that agent tools are initialized."""
        from rsagenticai_scraping import ScrapingAgent

        agent = ScrapingAgent()

        assert "analyze_page" in agent.tools
        assert "score_quality" in agent.tools
        assert "detect_rate_limit" in agent.tools
        assert "discover_links" in agent.tools

    def test_agent_status(self):
        """Test agent status method."""
        from rsagenticai_scraping import ScrapingAgent

        agent = ScrapingAgent()
        status = agent.get_status()

        assert status["has_plan"] is False
        assert status["plan_id"] is None
        assert status["pages_scraped"] == 0
        assert status["has_llm"] is False

    def test_agent_reset(self):
        """Test agent reset method."""
        from rsagenticai_scraping import ScrapingAgent

        agent = ScrapingAgent()
        agent.reset()

        assert agent.current_plan is None
        assert len(agent._scraped_pages) == 0


class TestScrapingPlan:
    """Test ScrapingPlan model."""

    def test_plan_creation(self):
        """Test creating a scraping plan."""
        from rsagenticai_scraping import ScrapingPlan, ScrapingStrategy

        plan = ScrapingPlan(seed_urls=["https://example.com"])

        assert plan.id is not None
        assert plan.seed_urls == ["https://example.com"]
        assert plan.scraping_strategy == ScrapingStrategy.STATIC_HTML
        assert plan.approved is False

    def test_plan_approval(self):
        """Test plan approval workflow."""
        from rsagenticai_scraping import ScrapingPlan

        plan = ScrapingPlan(seed_urls=["https://example.com"])
        plan.approve("test_user", "Looks good")

        assert plan.approved is True
        assert plan.approved_by == "test_user"
        assert plan.approval_notes == "Looks good"
        assert plan.status == "approved"

    def test_plan_serialization(self):
        """Test plan to_dict and from_dict."""
        from rsagenticai_scraping import ScrapingPlan, ScrapingStrategy

        plan = ScrapingPlan(
            seed_urls=["https://example.com"],
            scraping_strategy=ScrapingStrategy.JAVASCRIPT_RENDER,
            max_pages=50,
        )

        data = plan.to_dict()
        restored = ScrapingPlan.from_dict(data)

        assert restored.seed_urls == plan.seed_urls
        assert restored.scraping_strategy == plan.scraping_strategy
        assert restored.max_pages == plan.max_pages


class TestTools:
    """Test agent tools."""

    def test_page_analyzer(self):
        """Test PageAnalyzerTool."""
        from rsagenticai_scraping import PageAnalyzerTool

        tool = PageAnalyzerTool()
        html = "<html><body><h1>Test</h1><p>Content</p></body></html>"

        result = tool.execute(html, "https://example.com")

        assert "has_dynamic_content" in result
        assert "has_code_blocks" in result
        assert "word_count" in result

    def test_quality_scorer(self):
        """Test QualityScorerTool."""
        from rsagenticai_scraping import QualityScorerTool

        tool = QualityScorerTool()
        content = "This is a test paragraph with some meaningful content for testing purposes."

        result = tool.execute(content, "https://example.com")

        assert "score" in result
        assert "decision" in result
        assert 0 <= result["score"] <= 1

    def test_rate_detector(self):
        """Test RateDetectorTool."""
        from rsagenticai_scraping import RateDetectorTool

        tool = RateDetectorTool()

        result = tool.execute(status_code=200, response_time=0.5)

        assert "action" in result
        assert "recommended_delay" in result

    def test_rate_detector_429(self):
        """Test RateDetectorTool with rate limit response."""
        from rsagenticai_scraping import RateDetectorTool

        tool = RateDetectorTool()

        result = tool.execute(status_code=429, response_time=0.1)

        assert result["action"] in ["slow_down", "wait"]

    def test_link_discoverer(self):
        """Test LinkDiscovererTool."""
        from rsagenticai_scraping import LinkDiscovererTool

        tool = LinkDiscovererTool()
        html = """
        <html><body>
            <a href="/page1">Page 1</a>
            <a href="/page2">Page 2</a>
            <a href="https://external.com">External</a>
        </body></html>
        """

        result = tool.execute(html, "https://example.com")

        assert "classified" in result
        assert "stats" in result


class TestContentStore:
    """Test ContentStore functionality."""

    def test_store_creation(self):
        """Test creating content store."""
        from rsagenticai_scraping import ContentStore

        store = ContentStore()

        assert store is not None
        assert len(store) == 0

    def test_store_add_content(self):
        """Test adding content to store."""
        from rsagenticai_scraping import ContentStore, PageResult

        store = ContentStore()
        result = PageResult(
            url="https://example.com/page1",
            content="Test content",
            quality_score=0.8,
        )

        store.add_from_page_result(result)

        assert len(store) == 1

    def test_store_filter(self):
        """Test filtering content by quality."""
        from rsagenticai_scraping import ContentStore, PageResult

        store = ContentStore()

        # Add high quality
        store.add_from_page_result(
            PageResult(url="https://example.com/good", content="Good content", quality_score=0.9)
        )

        # Add low quality
        store.add_from_page_result(
            PageResult(url="https://example.com/bad", content="Bad", quality_score=0.2)
        )

        high_quality = store.filter(min_quality_score=0.7)

        assert len(high_quality) == 1


class TestTaskQueue:
    """Test task queue functionality."""

    def test_queue_creation(self):
        """Test creating task queue."""
        from rsagenticai_scraping import TaskQueue

        queue = TaskQueue()

        assert queue is not None

    def test_task_creation(self):
        """Test creating scraping task."""
        from rsagenticai_scraping import ScrapingTask, TaskPriority

        task = ScrapingTask(
            name="test_task",
            urls=["https://example.com"],
            priority=TaskPriority.HIGH,
        )

        assert task.name == "test_task"
        assert task.urls == ["https://example.com"]
        assert task.priority == TaskPriority.HIGH


class TestLegacyComponents:
    """Test legacy components still work."""

    def test_content_validator(self):
        """Test ContentValidator."""
        from rsagenticai_scraping import ContentValidator

        validator = ContentValidator()
        result = validator.validate_content({"content": "This is test content " * 20})

        assert "is_valid" in result
        assert "quality_score" in result

    def test_strategy_advisor(self):
        """Test StrategyAdvisor."""
        from rsagenticai_scraping import StrategyAdvisor

        advisor = StrategyAdvisor()
        result = advisor.analyze_and_recommend("<html><body><p>Test content</p></body></html>")

        assert "recommended_strategy" in result
        assert "confidence" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
