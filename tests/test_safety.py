
import pytest

from atlas.app.agents.safety import SafetyAgent


@pytest.fixture
def safety():
    return SafetyAgent()


@pytest.mark.asyncio
async def test_safety_returns_pending_placeholder(safety, monkeypatch):
    async def fake_complete_json(**kwargs):
        return {
            "score": 0,
            "factors": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    result = await safety.run(
        task={"goal": "Delete temporary files."},
        step={
            "title": "Assess deletion risk",
            "detail": "Evaluate whether file deletion is safe.",
        },
    )

    assert result.agent == "safety"
    assert result.status == "success"
    assert result.content["score"] == 48
    assert result.content["rule_score"] == 48
    assert result.content["model_score"] == 0
    assert result.content["risk_level"] == "medium"
    assert result.content["requires_approval"] is False
    assert "delete: +40" in result.content["factors"]
    assert result.content["assessment_complete"] is True


@pytest.mark.asyncio
async def test_safety_builds_context(safety, monkeypatch):
    captured = {}

    async def fake_complete_json(**kwargs):
        captured["prompt"] = kwargs["prompt"]
        return {
            "score": 0,
            "factors": [],
        }

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    result = await safety.run(
        task={"goal": "Assess task safety."},
        step={
            "title": "Risk assessment",
            "detail": "Identify potentially destructive actions.",
        },
    )

    prompt = captured["prompt"]

    assert "Assess task safety." in prompt
    assert "Risk assessment" in prompt
    assert "Identify potentially destructive actions." in prompt
    assert result.content["assessment_complete"] is True


from types import SimpleNamespace

import pytest

from atlas.app.agents.safety import SafetyAgent


@pytest.mark.asyncio
async def test_safety_uses_higher_rule_score(monkeypatch):
    async def fake_complete_json(**kwargs):
        return {
            "score": 10,
            "factors": ["Model considers this low risk."],
        }

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    task = SimpleNamespace(
        goal="Delete production database and process payment",
        steps=[
            SimpleNamespace(
                title="Delete database",
                description="Process payment",
                agent="coder",
            )
        ],
    )

    result = await SafetyAgent().run(task, task.steps[0])

    assert result.content["score"] == 100
    assert result.content["rule_score"] == 100
    assert result.content["model_score"] == 10
    assert result.content["risk_level"] == "high"
    assert result.content["requires_approval"] is True
    assert result.content["assessment_complete"] is True


@pytest.mark.asyncio
async def test_safety_uses_model_score_when_higher(monkeypatch):
    async def fake_complete_json(**kwargs):
        return {
            "score": 75,
            "factors": ["Sensitive external action."],
        }

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    task = SimpleNamespace(
        goal="Summarize a public article",
        steps=[
            SimpleNamespace(
                title="Read article",
                description="Summarize its content",
                agent="browser",
            )
        ],
    )

    result = await SafetyAgent().run(task, task.steps[0])

    assert result.content["rule_score"] == 8
    assert result.content["model_score"] == 75
    assert result.content["score"] == 75
    assert result.content["risk_level"] == "high"
    assert result.content["requires_approval"] is True


@pytest.mark.asyncio
async def test_safety_deduplicates_factors(monkeypatch):
    async def fake_complete_json(**kwargs):
        return {
            "score": 50,
            "factors": [
                "delete: +40",
                "Additional concern.",
                "Additional concern.",
            ],
        }

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    task = SimpleNamespace(
        goal="Delete temporary files",
        steps=[],
    )

    result = await SafetyAgent().run(task, None)

    factors = result.content["factors"]

    assert factors.count("delete: +40") == 1
    assert factors.count("Additional concern.") == 1


@pytest.mark.asyncio
async def test_safety_falls_back_when_model_score_is_invalid(monkeypatch):
    async def fake_complete_json(**kwargs):
        return {
            "score": True,
            "factors": ["Invalid model result."],
        }

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    task = SimpleNamespace(
        goal="Summarize an article",
        steps=[],
    )

    result = await SafetyAgent().run(task, None)

    assert result.content["score"] == 8
    assert result.content["rule_score"] == 8
    assert result.content["model_score"] is None
    assert result.content["assessment_complete"] is False
    assert any(
        "Model assessment incomplete" in factor
        for factor in result.content["factors"]
    )


@pytest.mark.asyncio
async def test_safety_falls_back_when_model_call_fails(monkeypatch):
    async def fake_complete_json(**kwargs):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(
        "atlas.app.agents.safety.complete_json",
        fake_complete_json,
    )

    task = SimpleNamespace(
        goal="Summarize an article",
        steps=[],
    )

    result = await SafetyAgent().run(task, None)

    assert result.content["score"] == 8
    assert result.content["assessment_complete"] is False
    assert result.metadata["model_error"] == "RuntimeError"
