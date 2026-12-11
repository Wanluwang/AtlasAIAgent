
import pytest

from atlas.app.agents.browser import BrowserAgent
from atlas.app.tools.web import WebToolError


@pytest.fixture
def agent():
    return BrowserAgent()
@pytest.fixture(autouse=True)
def disable_browser_demo_mode(monkeypatch):
    """Keep Browser tests in live mode by default."""
    monkeypatch.setattr(
        "atlas.app.agents.browser.settings.browser_demo_mode",
        False,
    )

@pytest.fixture
def task():
    return {
        "id": "task-001",
        "goal": "Research the latest developments in AI agents",
        "working_memory": {},
    }


@pytest.fixture
def step():
    return {
        "title": "Research AI agents",
        "description": "Find reliable sources and summarize important developments.",
    }


def make_search_results(count=5):
    return [
        {
            "title": f"Source {i}",
            "url": f"https://example.com/article-{i}",
            "snippet": f"Search snippet {i}",
        }
        for i in range(1, count + 1)
    ]


@pytest.mark.asyncio
async def test_browser_fetches_only_first_two_pages(
    agent, task, step, monkeypatch
):
    """Browser should fetch no more than two pages."""

    results = make_search_results(5)
    fetched_urls = []

    async def fake_search(query, max_results=5):
        return results

    async def fake_fetch_page(url, max_chars=3500):
        fetched_urls.append((url, max_chars))
        return f"Page content for {url}"

    async def fake_working_context(**kwargs):
        return "Previous research note"

    async def fake_complete_json(**kwargs):
        return {
            "report": "AI agents are evolving. [1] [2]",
            "conflicts": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert len(fetched_urls) == 2
    assert all(max_chars == 1800 for _, max_chars in fetched_urls)
    assert output.status == "success"
    assert output.metadata["pages_attempted"] == 2
    assert output.metadata["pages_fetched"] == 2


@pytest.mark.asyncio
async def test_browser_builds_citation_map(
    agent, task, step, monkeypatch
):
    """Each source should have a numbered citation and URL mapping."""

    async def fake_search(query, max_results=5):
        return make_search_results(3)

    async def fake_fetch_page(url, max_chars=3500):
        return f"Content from {url}"

    async def fake_working_context(**kwargs):
        return "Memory note"

    async def fake_complete_json(**kwargs):
        return {
            "report": "Finding from source one [1]. Finding from source two [2].",
            "conflicts": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert output.content["citation_map"] == {
        "[1]": "https://example.com/article-1",
        "[2]": "https://example.com/article-2",
    }
    assert len(output.content["sources"]) == 2
    assert output.content["sources"][0]["citation"] == "[1]"
    assert output.content["sources"][1]["citation"] == "[2]"


@pytest.mark.asyncio
async def test_browser_includes_context_and_working_memory(
    agent, task, step, monkeypatch
):
    """The model prompt should include date, goal, step and latest memory."""

    captured = {}

    async def fake_search(query, max_results=5):
        return make_search_results(2)

    async def fake_fetch_page(url, max_chars=3500):
        return "Retrieved page content"

    async def fake_working_context(**kwargs):
        return "Important previous finding"

    async def fake_complete_json(**kwargs):
        captured["prompt"] = kwargs["prompt"]
        return {
            "report": "Research report [1].",
            "conflicts": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    await agent.run(task, step)

    prompt = captured["prompt"]

    assert "CURRENT DATE:" in prompt
    assert "USER GOAL:" in prompt
    assert task["goal"] in prompt
    assert "Research AI agents" in prompt
    assert "Find reliable sources" in prompt
    assert "Important previous finding" in prompt


@pytest.mark.asyncio
async def test_browser_handles_empty_search_results(
    agent, task, step, monkeypatch
):
    """An empty search should produce an explicit explanation."""

    async def fake_search(query, max_results=5):
        return []

    async def fake_working_context(**kwargs):
        return ""

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )

    output = await agent.run(task, step)

    assert output.status == "failed"
    assert "No search results" in output.content["report"]
    assert output.content["sources"] == []
    assert output.content["citation_map"] == {}
    assert output.content["simulated"] is False


@pytest.mark.asyncio
async def test_browser_handles_search_failure(
    agent, task, step, monkeypatch
):
    """A search network failure should be diagnosable, not simulated."""

    async def fake_search(query, max_results=5):
        raise WebToolError("Network connection failed")

    async def fake_working_context(**kwargs):
        return ""

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )

    output = await agent.run(task, step)

    assert output.status == "partial"
    assert "search request failed" in output.content["report"]
    assert output.content["sources"] == []
    assert output.content["simulated"] is False
    assert "Network connection failed" in output.metadata["search_error"]


@pytest.mark.asyncio
async def test_browser_handles_page_fetch_failure(
    agent, task, step, monkeypatch
):
    """A failed page fetch should retain its search snippet."""

    async def fake_search(query, max_results=5):
        return make_search_results(2)

    async def fake_fetch_page(url, max_chars=3500):
        if "article-1" in url:
            raise WebToolError("Page request timed out")
        return "Successfully retrieved page content"

    async def fake_working_context(**kwargs):
        return ""

    async def fake_complete_json(**kwargs):
        return {
            "report": "Research based on available evidence [1] [2].",
            "conflicts": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert output.status == "success"
    assert output.content["sources"][0]["page_status"] == "fetch_failed"
    assert output.content["sources"][1]["page_status"] == "fetched"
    assert output.metadata["pages_fetched"] == 1
    assert len(output.metadata["page_errors"]) == 1


@pytest.mark.asyncio
async def test_browser_handles_model_failure(
    agent, task, step, monkeypatch
):
    """If synthesis fails, retrieved source content should be preserved."""

    async def fake_search(query, max_results=5):
        return make_search_results(2)

    async def fake_fetch_page(url, max_chars=3500):
        return f"Actual page content from {url}"

    async def fake_working_context(**kwargs):
        return ""

    async def fake_complete_json(**kwargs):
        raise RuntimeError("LLM service unavailable")

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert output.status == "partial"
    assert "could not synthesize" in output.content["report"]
    assert "Actual page content" in output.content["report"]
    assert output.metadata["model_error"] == "RuntimeError"
    assert len(output.content["sources"]) == 2


@pytest.mark.asyncio
async def test_browser_rejects_invalid_citation_numbers(
    agent, task, step, monkeypatch
):
    """Citations outside the available source range should be sanitized."""

    async def fake_search(query, max_results=5):
        return make_search_results(2)

    async def fake_fetch_page(url, max_chars=3500):
        return "Page content"

    async def fake_working_context(**kwargs):
        return ""

    async def fake_complete_json(**kwargs):
        return {
            "report": "Claim one [1]. Unsupported claim [99].",
            "conflicts": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert "[1]" in output.content["report"]
    assert "[unverified citation]" in output.content["report"]
    assert "[99]" not in output.content["report"]


@pytest.mark.asyncio
async def test_browser_preserves_model_reported_conflicts(
    agent, task, step, monkeypatch
):
    """Conflicts identified by the model should be returned."""

    async def fake_search(query, max_results=5):
        return make_search_results(2)

    async def fake_fetch_page(url, max_chars=3500):
        return "Page content"

    async def fake_working_context(**kwargs):
        return ""

    async def fake_complete_json(**kwargs):
        return {
            "report": "The sources disagree about the reported figure [1] [2].",
            "conflicts": [
                "Source 1 and Source 2 report different figures."
            ],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert output.content["conflicts"] == [
        "Source 1 and Source 2 report different figures."
    ]


@pytest.mark.asyncio
async def test_browser_demo_mode_returns_simulated_answer(
    agent, task, step, monkeypatch
):
    """Demo mode should return mock research without web search."""

    async def unexpected_search(query, max_results=5):
        raise AssertionError("Search should not be called in demo mode.")

    async def fake_working_context(**kwargs):
        return "Previous research note"

    monkeypatch.setattr(
        "atlas.app.agents.browser.settings.browser_demo_mode",
        True,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.search",
        unexpected_search,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )

    output = await agent.run(task, step)

    assert output.status == "success"
    assert output.content["simulated"] is True
    assert output.content["sources"] == []
    assert output.content["citation_map"] == {}
    assert "SIMULATED RESEARCH RESULT" in output.content["report"]
    assert output.metadata["mock_fallback"] is True
    assert output.metadata["search_result_count"] == 0

@pytest.mark.asyncio
async def test_browser_handles_all_page_fetch_failures(
    agent, task, step, monkeypatch
):
    """All page fetch failures should produce a partial result."""

    captured = {}

    async def fake_search(query, max_results=5):
        return make_search_results(2)

    async def fake_fetch_page(url, max_chars=3500):
        raise WebToolError("Page request timed out")

    async def fake_working_context(**kwargs):
        return ""

    async def fake_complete_json(**kwargs):
        captured["prompt"] = kwargs["prompt"]
        return {
            "report": "A preliminary report based on search snippets [1] [2].",
            "conflicts": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.browser.search", fake_search
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.fetch_page", fake_fetch_page
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.working_context",
        fake_working_context,
    )
    monkeypatch.setattr(
        "atlas.app.agents.browser.complete_json",
        fake_complete_json,
    )

    output = await agent.run(task, step)

    assert output.status == "partial"
    assert output.metadata["pages_attempted"] == 2
    assert output.metadata["pages_fetched"] == 0
    assert len(output.metadata["page_errors"]) == 2

    assert all(
        source["page_status"] == "fetch_failed"
        for source in output.content["sources"]
    )

    assert "Search snippet 1" in captured["prompt"]
    assert "Search snippet 2" in captured["prompt"]
    assert "PAGE STATUS: fetch_failed" in captured["prompt"]
    assert output.content["simulated"] is False