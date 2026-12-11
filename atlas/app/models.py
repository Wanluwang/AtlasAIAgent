
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def generate_id() -> str:
    """Generate a unique identifier."""
    return str(uuid4())


# -------------------------
# Enums
# -------------------------

class TaskStatus(str, Enum):
    QUEUED = "queued"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    DENIED = "denied"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# -------------------------
# Shared model configuration
# -------------------------

class AtlasBaseModel(BaseModel):
    model_config = ConfigDict(
        validate_assignment=True,
    )


# -------------------------
# Core models
# -------------------------

class PlanStep(AtlasBaseModel):
    id: str = Field(default_factory=generate_id)
    title: str
    description: str
    agent: str

    status: StepStatus = StepStatus.PENDING

    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None



class RiskAssessment(AtlasBaseModel):
    level: RiskLevel = RiskLevel.LOW
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    requires_approval: StrictBool = False

    # Detailed assessment information
    rule_score: float | None = Field(default=None, ge=0.0, le=100.0)
    model_score: float | None = Field(default=None, ge=0.0, le=100.0)
    assessment_complete: StrictBool = True
    model_error: str | None = None

    assessed_at: datetime = Field(default_factory=utc_now)



class CreateTaskRequest(AtlasBaseModel):
    goal: str
    context: dict[str, Any] = Field(default_factory=dict)
    requires_approval: StrictBool = False

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Goal cannot be empty or whitespace.")
        return value.strip()


class Task(AtlasBaseModel):
    id: str = Field(default_factory=generate_id)
    goal: str
    context: dict[str, Any] = Field(default_factory=dict)

    status: TaskStatus = TaskStatus.QUEUED
    steps: list[PlanStep] = Field(default_factory=list)
    planner_metadata: dict[str, Any] = Field(default_factory=dict)

    risk_assessment: RiskAssessment | None = None
    requires_approval: StrictBool = False
    approved: StrictBool | None = None

    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    
    # Verification
    verified: StrictBool | None = None
    workflow_check_passed: StrictBool | None = None
    verification: dict[str, Any] = Field(default_factory=dict)

    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Goal cannot be empty or whitespace.")
        return value.strip()



class Event(AtlasBaseModel):
    """A structured, auditable event produced by a task."""

    id: str = Field(default_factory=generate_id)
    task_id: str
    ts: datetime = Field(
        default_factory=utc_now,
        validation_alias=AliasChoices("ts", "timestamp"),
    )
    type: str = Field(
        validation_alias=AliasChoices("type", "event_type"),
    )
    agent: str | None = None
    message: str
    data: dict[str, Any] = Field(default_factory=dict)

    @property
    def event_type(self) -> str:
        """Backward-compatible access to the event type."""
        return self.type

    @property
    def timestamp(self) -> datetime:
        """Backward-compatible access to the event timestamp."""
        return self.ts

