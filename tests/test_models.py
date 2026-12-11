
import pytest
from pydantic import ValidationError

from atlas.app.models import (
    TaskStatus,
    StepStatus,
    RiskLevel,
    PlanStep,
    RiskAssessment,
    Task,
    CreateTaskRequest,
    Event,
)


def test_task_status_values():
    assert [s.value for s in TaskStatus] == [
        "queued", "planning", "awaiting_approval", "running",
        "verifying", "completed", "failed", "denied",
    ]


def test_step_status_values():
    assert [s.value for s in StepStatus] == [
        "pending", "running", "done", "failed", "skipped",
    ]


def test_risk_level_values():
    assert [s.value for s in RiskLevel] == [
        "low", "medium", "high",
    ]


def test_task_defaults():
    task = Task(goal="Build an AI agent")

    assert task.status == TaskStatus.QUEUED
    assert task.steps == []
    assert task.context == {}
    assert task.requires_approval is False
    assert task.approved is None


def test_default_factories_are_independent():
    task1 = Task(goal="Task 1")
    task2 = Task(goal="Task 2")

    task1.steps.append(PlanStep(
        title="Step 1",
        description="Test step",
        agent="coder",
    ))
    task1.context["key"] = "value"

    assert task2.steps == []
    assert task2.context == {}


@pytest.mark.parametrize("goal", ["", " ", "   ", "\t\n"])
def test_reject_empty_goal(goal):
    with pytest.raises(ValidationError):
        CreateTaskRequest(goal=goal)


@pytest.mark.parametrize("value", ["true", "false", 1, 0])
def test_approval_requires_strict_boolean(value):
    with pytest.raises(ValidationError):
        CreateTaskRequest(
            goal="Test",
            requires_approval=value,
        )


def test_approval_accepts_boolean():
    request = CreateTaskRequest(
        goal="Test",
        requires_approval=True,
    )
    assert request.requires_approval is True


def test_json_serialization():
    task = Task(goal="Test serialization")

    json_data = task.model_dump_json()
    restored = Task.model_validate_json(json_data)

    assert restored.id == task.id
    assert restored.goal == task.goal
    assert restored.status == TaskStatus.QUEUED


def test_ids_are_unique():
    task1 = Task(goal="Task 1")
    task2 = Task(goal="Task 2")

    assert task1.id != task2.id


def test_event_defaults():
    event = Event(
        task_id="task-123",
        event_type="task_created",
        message="Task created",
    )

    assert event.id
    assert event.data == {}
    assert event.timestamp is not None


def test_risk_assessment_defaults():
    risk = RiskAssessment()

    assert risk.level == RiskLevel.LOW
    assert risk.score == 0.0
    assert risk.reasons == []
    assert risk.requires_approval is False
