"""
Async tests for ScrapingAgent
"""
import pytest


@pytest.mark.asyncio
async def test_create_plan_rule_based():
    """Test creating a plan without LLM (rule-based)."""
    from rsagenticai_scraping import ScrapingAgent, ScrapingAgentConfig

    config = ScrapingAgentConfig(require_approval=False)
    agent = ScrapingAgent(config=config)

    # Use a simple URL that won't actually be fetched in unit tests
    # The plan creation will fail to fetch but should still create a rule-based plan
    plan = await agent.create_plan(["https://example.com"])

    assert plan is not None
    assert plan.id is not None
    assert plan.seed_urls == ["https://example.com"]
    # Should auto-approve since require_approval=False
    assert plan.approved is True


@pytest.mark.asyncio
async def test_execute_without_plan_raises():
    """Test that execute_plan raises without a plan."""
    from rsagenticai_scraping import ScrapingAgent

    agent = ScrapingAgent()

    with pytest.raises(ValueError, match="No scraping plan"):
        await agent.execute_plan()


@pytest.mark.asyncio
async def test_execute_unapproved_plan():
    """Test that unapproved plans return not_approved status."""
    from rsagenticai_scraping import ScrapingAgent, ScrapingAgentConfig

    config = ScrapingAgentConfig(
        require_approval=True,
        auto_approve_confidence=1.0,  # Never auto-approve
    )
    agent = ScrapingAgent(config=config)

    plan = await agent.create_plan(["https://example.com"])

    # Plan should not be approved
    assert plan.approved is False

    # Execute should return not_approved status
    result = await agent.execute_plan()

    assert result["status"] == "not_approved"


@pytest.mark.asyncio
async def test_approve_plan():
    """Test manual plan approval."""
    from rsagenticai_scraping import ScrapingAgent, ScrapingAgentConfig

    config = ScrapingAgentConfig(
        require_approval=True,
        auto_approve_confidence=1.0,
    )
    agent = ScrapingAgent(config=config)

    plan = await agent.create_plan(["https://example.com"])
    assert plan.approved is False

    # Manually approve
    success = agent.approve_plan("Manual approval for testing")
    assert success is True
    assert agent.current_plan.approved is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
