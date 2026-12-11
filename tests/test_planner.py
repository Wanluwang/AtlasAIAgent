
import pytest

from atlas.app.agents.planner import PlannerAgent


@pytest.fixture
def planner():
    return PlannerAgent()


def make_valid_plan():
    return {
        "summary": "Compare FastAPI and Flask.",
        "steps": [
            {
                "role": "browser",
                "title": "Research FastAPI",
                "detail": "Research FastAPI features and advantages.",
            },
            {
                "role": "browser",
                "title": "Research Flask",
                "detail": "Research Flask features and advantages.",
            },
            {
                "role": "verifier",
                "title": "Verify findings",
                "detail": "Check the accuracy of the comparison.",
            },
        ],
    }


@pytest.mark.asyncio
async def test_planner_returns_valid_plan(planner, monkeypatch):
    async def mock_complete_json(**kwargs):
        return make_valid_plan()

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        mock_complete_json,
    )

    result = await planner.run(
        task={"goal": "Compare FastAPI and Flask."},
        step={"title": "Create plan", "detail": "Break down the goal."},
    )

    assert result.agent == "planner"
    assert result.status == "success"
    assert result.content["summary"] == "Compare FastAPI and Flask."
    assert len(result.content["steps"]) == 3
    assert result.metadata["fallback"] is False


@pytest.mark.asyncio
async def test_planner_allows_only_execution_roles(planner):
    plan = make_valid_plan()

    plan["steps"][0]["role"] = "safety"

    with pytest.raises(ValueError, match="Invalid execution role"):
        planner._validate_plan(plan)


@pytest.mark.asyncio
async def test_planner_requires_one_to_five_execution_steps(planner):
    plan = make_valid_plan()

    # Only one execution step followed by Verifier.
    plan["steps"] = [
        plan["steps"][0],
        plan["steps"][-1],
    ]

    validated = planner._validate_plan(plan)
    assert len(validated["steps"]) == 2


@pytest.mark.asyncio
async def test_planner_requires_exactly_one_final_verifier(planner):
    plan = make_valid_plan()

    # Add a second Verifier.
    plan["steps"].insert(
        -1,
        {
            "role": "verifier",
            "title": "Extra verification",
            "detail": "Perform another verification.",
        },
    )

    with pytest.raises(ValueError):
        planner._validate_plan(plan)


def test_planner_rejects_planner_execution_step(planner):
    plan = make_valid_plan()

    plan["steps"].insert(
        1,
        {
            "role": "planner",
            "title": "Compare frameworks",
            "detail": "Organize findings into a comparison.",
        },
    )

    with pytest.raises(
        ValueError,
        match="Invalid execution role",
    ):
        planner._validate_plan(plan)


@pytest.mark.asyncio
async def test_planner_fallback_for_empty_steps(planner, monkeypatch):
    async def mock_complete_json(**kwargs):
        return {
            "summary": "Empty plan",
            "steps": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        mock_complete_json,
    )

    result = await planner.run(
        task={"goal": "Test"},
        step={"title": "Plan", "detail": "Create a plan."},
    )

    assert result.metadata["fallback"] is True
    assert result.metadata["fallback_reason"]

    steps = result.content["steps"]

    assert len(steps) == 2
    assert steps[0]["role"] == "browser"
    assert steps[1]["role"] == "verifier"


@pytest.mark.asyncio
async def test_planner_fallback_for_unknown_role(planner, monkeypatch):
    async def mock_complete_json(**kwargs):
        return {
            "summary": "Invalid plan",
            "steps": [
                {
                    "role": "database",
                    "title": "Query database",
                    "detail": "Read database records.",
                },
                {
                    "role": "browser",
                    "title": "Research database",
                    "detail": "Research database information.",
                },
                {
                    "role": "verifier",
                    "title": "Verify result",
                    "detail": "Check the result.",
                },
            ],
        }

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        mock_complete_json,
    )

    result = await planner.run(
        task={"goal": "Test"},
        step={"title": "Plan", "detail": "Create a plan."},
    )

    assert result.metadata["fallback"] is True
    assert "Invalid execution role" in result.metadata["fallback_reason"]

@pytest.mark.asyncio
async def test_planner_fallback_for_missing_required_fields(
    planner,
    monkeypatch,
):
    async def mock_complete_json(**kwargs):
        raise ValueError("Missing required JSON keys: steps")

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        mock_complete_json,
    )

    result = await planner.run(
        task={"goal": "Test"},
        step={"title": "Plan", "detail": "Create a plan."},
    )

    assert result.metadata["fallback"] is True
    assert "Missing required JSON keys" in result.metadata["fallback_reason"]


def test_planner_truncates_long_titles_and_details(planner):
    plan = make_valid_plan()

    plan["steps"][0]["title"] = "T" * 200
    plan["steps"][0]["detail"] = "D" * 800

    validated = planner._validate_plan(plan)

    assert len(validated["steps"][0]["title"]) == 120
    assert len(validated["steps"][0]["detail"]) == 500
    

@pytest.mark.asyncio
async def test_planner_research_task_does_not_require_coder(
    planner,
    monkeypatch,
):
    async def mock_complete_json(**kwargs):
        return {
            "summary": "Research Python backend development benefits.",
            "steps": [
                {
                    "role": "browser",
                    "title": "Research Python backend",
                    "detail": "Gather information about Python backend development.",
                },
                {
                    "role": "verifier",
                    "title": "Verify research findings",
                    "detail": "Check the accuracy and completeness of the findings.",
                },
            ],
        }

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        mock_complete_json,
    )

    result = await planner.run(
        task={
            "goal": "Research Python backend development benefits"
        },
        step={
            "title": "Create plan",
            "detail": "Break down the research task.",
        },
    )

    assert result.status == "success"
    assert result.metadata["fallback"] is False

    roles = [
        item["role"]
        for item in result.content["steps"]
    ]

    assert "browser" in roles
    assert "coder" not in roles
    assert roles[-1] == "verifier"


@pytest.mark.asyncio
async def test_demo_planner_routes_computation_to_coder(
    planner,
    monkeypatch,
):
    monkeypatch.setattr(
        "atlas.app.agents.planner.is_demo",
        lambda: True,
    )

    async def fail_llm(**kwargs):
        pytest.fail("Demo planning must not call the LLM.")

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        fail_llm,
    )

    result = await planner.run(
        task={
            "goal": (
                "Calculate the mean and median of "
                "[10, 20, 20, 30, 40, 15, 20] using Python statistics."
            )
        },
        step={
            "title": "Create plan",
            "detail": "Plan the computation.",
        },
    )

    assert result.status == "success"
    assert result.metadata["demo"] is True
    assert result.metadata["simulated"] is False

    roles = [
        item["role"]
        for item in result.content["steps"]
    ]

    assert roles == ["coder", "verifier"]


@pytest.mark.asyncio
async def test_demo_planner_keeps_research_on_browser(
    planner,
    monkeypatch,
):
    monkeypatch.setattr(
        "atlas.app.agents.planner.is_demo",
        lambda: True,
    )

    async def fail_llm(**kwargs):
        pytest.fail("Demo planning must not call the LLM.")

    monkeypatch.setattr(
        "atlas.app.agents.planner.complete_json",
        fail_llm,
    )

    result = await planner.run(
        task={
            "goal": "Research the benefits of Python for backend development."
        },
        step={
            "title": "Create plan",
            "detail": "Plan the research.",
        },
    )

    assert result.status == "success"
    assert result.metadata["demo"] is True
    assert result.metadata["simulated"] is True

    roles = [
        item["role"]
        for item in result.content["steps"]
    ]

    assert roles == ["browser", "verifier"]
