
import pytest

from atlas.app.agents.verifier import (
    VerificationError,
    VerifierAgent,
)
from atlas.app.models import PlanStep, Task


@pytest.fixture
def agent():
    return VerifierAgent()


@pytest.fixture
def task():
    return Task(
        goal="Calculate the mean of [10, 20, 30].",
        steps=[
            PlanStep(
                title="Calculate mean",
                description="Use Python to calculate the mean.",
                agent="coder",
                output={
                    "ok": True,
                    "stdout": "Mean: 20",
                    "stderr": "",
                },
            )
        ],
    )


@pytest.fixture
def verify_step():
    return PlanStep(
        title="Verify results",
        description="Check whether the task goal was satisfied.",
        agent="verifier",
    )


def valid_result():
    return {
        "passed": True,
        "confidence": 0.95,
        "notes": "The mean is 20, which satisfies the goal.",
    }


def mock_memory(monkeypatch):
    written_notes = []

    async def fake_read(task_id, limit=None):
        return [
            {
                "timestamp": "2026-12-10T12:00:00+00:00",
                "agent": "coder",
                "content": "Latest calculation completed.",
            }
        ]

    async def fake_write(task_id, agent, content):
        note = {
            "task_id": task_id,
            "agent": agent,
            "content": content,
        }
        written_notes.append(note)
        return note

    monkeypatch.setattr(
        "atlas.app.agents.verifier.working_read",
        fake_read,
    )
    monkeypatch.setattr(
        "atlas.app.agents.verifier.working_write",
        fake_write,
    )

    return written_notes


def mock_llm(monkeypatch, result):
    async def fake_complete_json(**kwargs):
        return result

    monkeypatch.setattr(
        "atlas.app.agents.verifier.complete_json",
        fake_complete_json,
    )

# ==================================
# 1. Strict Structure Validation
# ==================================

def test_validate_valid_result(agent):
    result = agent._validate_result(valid_result())

    assert result["passed"] is True
    assert result["confidence"] == 0.95
    assert result["notes"] == "The mean is 20, which satisfies the goal."


@pytest.mark.parametrize(
    "passed",
    [
        "false",
        "true",
        0,
        1,
        None,
    ],
)
def test_validate_rejects_non_boolean_passed(agent, passed):
    result = valid_result()
    result["passed"] = passed

    with pytest.raises(VerificationError):
        agent._validate_result(result)


@pytest.mark.parametrize(
    "confidence",
    [
        True,
        False,
        "0.95",
        -0.1,
        1.1,
        None,
    ],
)
def test_validate_rejects_invalid_confidence(agent, confidence):
    result = valid_result()
    result["confidence"] = confidence

    with pytest.raises(VerificationError):
        agent._validate_result(result)


def test_validate_rejects_empty_notes(agent):
    result = valid_result()
    result["notes"] = "   "

    with pytest.raises(VerificationError):
        agent._validate_result(result)


def test_validate_rejects_missing_fields(agent):
    with pytest.raises(VerificationError):
        agent._validate_result({
            "passed": True,
            "confidence": 0.9,
        })


def test_validate_rejects_non_dictionary(agent):
    with pytest.raises(VerificationError):
        agent._validate_result("not JSON")


# ==================================
# 2. Successful Verification
# ==================================

@pytest.mark.asyncio
async def test_verifier_success(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    written_notes = mock_memory(monkeypatch)
    mock_llm(monkeypatch, valid_result())

    output = await agent.run(task, verify_step)

    assert output.agent == "verifier"
    assert output.status == "success"

    assert output.content["passed"] is True
    assert output.content["confidence"] == 0.95

    assert task.verified is True
    assert task.verification["passed"] is True

    assert len(written_notes) == 1
    assert written_notes[0]["agent"] == "verifier"
    assert "passed=True" in written_notes[0]["content"]


# ==================================
# 3. Quality Checks
# ==================================

@pytest.mark.asyncio
async def test_verifier_rejects_placeholder_output(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)
    mock_llm(monkeypatch, valid_result())

    task.steps[0].output = {
        "message": "Implementation will be added later."
    }

    output = await agent.run(task, verify_step)

    assert output.status == "rework_required"
    assert output.content["passed"] is False
    assert output.content["quality_issues"]
    assert task.verified is False


@pytest.mark.asyncio
async def test_verifier_rejects_failed_execution(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)
    mock_llm(monkeypatch, valid_result())

    task.steps[0].status = "failed"
    task.steps[0].error = "Python execution failed."

    output = await agent.run(task, verify_step)

    assert output.content["passed"] is False
    assert task.verified is False
    assert any(
        "failed" in issue.lower()
        for issue in output.content["quality_issues"]
    )


# ==================================
# 4. Latest Output and Memory
# ==================================

@pytest.mark.asyncio
async def test_verifier_uses_latest_step_output(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)

    captured = {}

    async def fake_complete_json(**kwargs):
        captured["prompt"] = kwargs["prompt"]
        return valid_result()

    monkeypatch.setattr(
        "atlas.app.agents.verifier.complete_json",
        fake_complete_json,
    )

    # Simulate a rework that replaces the previous output.
    task.steps[0].output = {
        "ok": True,
        "stdout": "New calculation result: Mean = 20",
        "stderr": "",
    }

    output = await agent.run(task, verify_step)

    assert output.content["passed"] is True
    assert "New calculation result: Mean = 20" in captured["prompt"]
    assert "Latest calculation completed." in captured["prompt"]


# ==================================
# 5. Invalid Model Output
# ==================================

@pytest.mark.asyncio
async def test_verifier_fails_when_model_returns_string_false(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)

    mock_llm(
        monkeypatch,
        {
            "passed": "false",
            "confidence": 0.95,
            "notes": "The task passed.",
        },
    )

    output = await agent.run(task, verify_step)

    assert output.status == "error"
    assert output.content["passed"] is False
    assert task.verified is False
    assert "VerificationError" in output.content["notes"]


@pytest.mark.asyncio
async def test_verifier_fails_when_json_generation_fails(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)

    async def fail_complete_json(**kwargs):
        raise RuntimeError("Invalid JSON response")

    monkeypatch.setattr(
        "atlas.app.agents.verifier.complete_json",
        fail_complete_json,
    )

    output = await agent.run(task, verify_step)

    assert output.status == "error"
    assert output.content["passed"] is False
    assert task.verified is False
    assert output.content["verification_error"] == "RuntimeError"


# ==================================
# 6. Demo Mode
# ==================================

@pytest.mark.asyncio
async def test_verifier_uses_llm_when_no_simulated_output(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)
    mock_llm(monkeypatch, valid_result())

    output = await agent.run(task, verify_step)

    assert output.status == "success"
    assert output.content["passed"] is True
    assert "verification_mode" not in output.content
@pytest.mark.asyncio
async def test_verifier_accepts_simulated_browser_output_in_demo_mode(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)

    async def unexpected_llm_call(**kwargs):
        pytest.fail("Demo mode must not call the LLM.")

    monkeypatch.setattr(
        "atlas.app.agents.verifier.complete_json",
        unexpected_llm_call,
    )

    task.steps[0].agent = "browser"
    task.steps[0].output = {
        "agent": "browser",
        "status": "success",
        "content": {
            "report": (
                "DEMO MODE — SIMULATED RESEARCH RESULT\n"
                "No external sources were retrieved."
            ),
            "sources": [],
            "citation_map": {},
            "simulated": True,
        },
    }

    output = await agent.run(task, verify_step)

    assert output.status == "success"
    assert output.content["passed"] is True
    assert output.content["simulated"] is True
    assert output.content["verification_mode"] == "demo_rule_based"
    assert "not fact-checked" in output.content["notes"].lower()
    
@pytest.mark.asyncio
async def test_verifier_checks_real_python_statistics_execution(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)

    async def unexpected_llm_call(**kwargs):
        pytest.fail("Python execution verification must not call the LLM.")

    monkeypatch.setattr(
        "atlas.app.agents.verifier.complete_json",
        unexpected_llm_call,
    )

    task.goal = (
        "Calculate the mean and median of "
        "[10, 20, 20, 30, 40, 15, 20] using Python statistics."
    )

    task.steps[0].output = {
        "ok": True,
        "simulated": False,
        "returncode": 0,
        "timed_out": False,
        "code": (
            "import statistics\n"
            "data = [10, 20, 20, 30, 40, 15, 20]\n"
            "print('Count:', len(data))\n"
            "print('Mean:', statistics.mean(data))\n"
            "print('Median:', statistics.median(data))\n"
        ),
        "stdout": (
            "Count: 7\n"
            "Mean: 22.142857142857142\n"
            "Median: 20\n"
        ),
        "stderr": "",
    }

    output = await agent.run(task, verify_step)

    assert output.status == "success"
    assert output.content["passed"] is True
    assert output.content["simulated"] is False
    assert (
        output.content["verification_mode"]
        == "python_execution_rule_based"
    )
    assert "Count, Mean, and Median match" in output.content["notes"]


@pytest.mark.asyncio
async def test_verifier_rejects_incorrect_python_statistics_result(
    agent,
    task,
    verify_step,
    monkeypatch,
):
    mock_memory(monkeypatch)

    async def unexpected_llm_call(**kwargs):
        pytest.fail("Python execution verification must not call the LLM.")

    monkeypatch.setattr(
        "atlas.app.agents.verifier.complete_json",
        unexpected_llm_call,
    )

    task.goal = "Calculate the mean and median of [10, 20, 30]."

    task.steps[0].output = {
        "ok": True,
        "simulated": False,
        "returncode": 0,
        "timed_out": False,
        "code": "print('Mean:', 999)\nprint('Median:', 20)",
        "stdout": "Count: 3\nMean: 999\nMedian: 20\n",
        "stderr": "",
    }

    output = await agent.run(task, verify_step)

    assert output.status == "rework_required"
    assert output.content["passed"] is False
    assert output.content["verification_mode"] == (
        "python_execution_rule_based"
    )
    assert any(
        "Mean" in issue
        for issue in output.content["quality_issues"]
    )