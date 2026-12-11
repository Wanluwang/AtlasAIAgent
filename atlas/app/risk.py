
from dataclasses import dataclass
from typing import Any


# ==========================================
# Risk Scoring Configuration
# ==========================================

BASE_SCORE = 8
CODER_STEP_BONUS = 7

RISK_RULES: dict[str, int] = {
    "delete": 40,
    "drop table": 60,
    "rm -rf": 60,
    "payment": 50,
    "purchase": 45,
    "transfer": 40,
    "password": 50,
    "api key": 45,
    "send email": 30,
    "deploy": 30,
    "production": 25,
    "sudo": 35,
}


@dataclass(frozen=True)
class RuleAssessment:
    """Result of deterministic rule-based risk assessment."""

    score: int
    factors: list[str]


# ==========================================
# Input Normalization
# ==========================================

def _validate_text(value: Any, field_name: str) -> str:
    """Validate text fields used for risk assessment."""

    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")

    return value



def _collect_plan_text(goal: str, steps: list[Any]) -> str:
    """Combine the goal, step titles, and step details."""

    parts = [goal]

    for index, step in enumerate(steps):
        if isinstance(step, dict):
            title = step.get("title", "")
            detail = step.get("detail", step.get("description", ""))
            role = step.get("role", step.get("agent", ""))
        else:
            title = getattr(step, "title", "")
            detail = getattr(
                step,
                "detail",
                getattr(step, "description", ""),
            )
            role = getattr(
                step,
                "role",
                getattr(step, "agent", ""),
            )

        title = _validate_text(title, f"steps[{index}].title")
        detail = _validate_text(detail, f"steps[{index}].detail")

        if not isinstance(role, str):
            raise TypeError(f"steps[{index}].role must be a string.")

        parts.extend([title, detail])

    return "\n".join(parts).lower()




def _has_coder_step(steps: list[Any]) -> bool:
    """Check whether the plan contains a Coder step."""

    for step in steps:
        if isinstance(step, dict):
            role = step.get("role", step.get("agent", ""))
        else:
            role = getattr(
                step,
                "role",
                getattr(step, "agent", ""),
            )

        if not isinstance(role, str):
            raise TypeError("Step role must be a string.")

        if role.lower() == "coder":
            return True

    return False



# ==========================================
# Rule-Based Risk Scoring
# ==========================================

def assess_rule_risk(
    goal: str,
    steps: list[Any],
) -> RuleAssessment:
    """
    Calculate deterministic risk score.

    The goal, step titles, and step details are assessed together.
    Each keyword rule can contribute at most once.
    """

    goal = _validate_text(goal, "goal")

    if not isinstance(steps, list):
        raise TypeError("steps must be a list.")

    combined_text = _collect_plan_text(goal, steps)

    score = BASE_SCORE
    factors: list[str] = []

    if _has_coder_step(steps):
        score += CODER_STEP_BONUS
        factors.append("Coder step: +7")

    for keyword, increment in RISK_RULES.items():
        if keyword in combined_text:
            score += increment
            factors.append(f"{keyword}: +{increment}")

    score = max(0, min(100, score))

    return RuleAssessment(
        score=score,
        factors=factors,
    )


# ==========================================
# Risk Classification
# ==========================================

def classify_risk(
    score: int,
    threshold: int,
) -> str:
    """Classify risk using the configured approval threshold."""

    if isinstance(score, bool) or not isinstance(score, int):
        raise TypeError("score must be an integer.")

    if not 0 <= score <= 100:
        raise ValueError("score must be between 0 and 100.")

    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise TypeError("threshold must be an integer.")

    if not 0 <= threshold <= 100:
        raise ValueError("threshold must be between 0 and 100.")

    if score < 35:
        return "low"

    if score < threshold:
        return "medium"

    return "high"


def requires_approval(
    score: int,
    threshold: int,
) -> bool:
    """Return whether the risk score requires human approval."""

    return classify_risk(score, threshold) == "high"


# ==========================================
# Rule Limitations
# ==========================================

RULE_LIMITATIONS = (
    "Keyword-based risk scoring only detects configured English phrases. "
    "It does not understand semantic intent, negation, indirect instructions, "
    "or context. For example, mentioning 'delete' in a discussion does not "
    "necessarily mean a deletion will occur. Chinese keywords and multilingual "
    "detection are not currently supported. Future improvements should add "
    "Chinese keyword dictionaries, multilingual normalization, semantic "
    "classification, and context-aware validation."
)
