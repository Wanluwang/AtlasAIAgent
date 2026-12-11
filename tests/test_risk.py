
import pytest

from atlas.app.risk import (
    assess_rule_risk,
    classify_risk,
    requires_approval,
)


def test_base_score():
    result = assess_rule_risk(
        goal="Explain Python",
        steps=[],
    )
    assert result.score == 8
    assert result.factors == []


def test_coder_step_bonus():
    result = assess_rule_risk(
        goal="Calculate data",
        steps=[
            {"role": "coder", "title": "Calculate", "detail": "Run code"}
        ],
    )
    assert result.score == 15
    assert "Coder step: +7" in result.factors


@pytest.mark.parametrize(
    ("keyword", "increment"),
    [
        ("delete", 40),
        ("drop table", 60),
        ("rm -rf", 60),
        ("payment", 50),
        ("purchase", 45),
        ("transfer", 40),
        ("password", 50),
        ("api key", 45),
        ("send email", 30),
        ("deploy", 30),
        ("production", 25),
        ("sudo", 35),
    ],
)
def test_keyword_rule_scores(keyword, increment):
    result = assess_rule_risk(
        goal=f"Please {keyword}",
        steps=[],
    )
    assert result.score == min(100, 8 + increment)
    assert len(result.factors) == 1


def test_each_keyword_rule_applies_only_once():
    result = assess_rule_risk(
        goal="delete delete DELETE",
        steps=[
            {
                "role": "planner",
                "title": "delete",
                "detail": "delete something",
            }
        ],
    )
    assert result.score == 48
    assert result.factors == ["delete: +40"]


def test_all_text_fields_are_scored_together():
    result = assess_rule_risk(
        goal="Explain a deployment",
        steps=[
            {
                "role": "coder",
                "title": "Use api key",
                "detail": "deploy to production",
            }
        ],
    )
    assert result.score == 100


def test_score_is_clamped_to_100():
    result = assess_rule_risk(
        goal=(
            "delete drop table rm -rf payment purchase transfer "
            "password api key send email deploy production sudo"
        ),
        steps=[
            {"role": "coder", "title": "Execute", "detail": "Run"}
        ],
    )
    assert result.score == 100


def test_low_risk_boundary():
    assert classify_risk(34, 70) == "low"


def test_medium_risk_boundary():
    assert classify_risk(35, 70) == "medium"
    assert classify_risk(69, 70) == "medium"


def test_high_risk_boundary():
    assert classify_risk(70, 70) == "high"
    assert classify_risk(100, 70) == "high"


def test_approval_required_only_for_high_risk():
    assert requires_approval(69, 70) is False
    assert requires_approval(70, 70) is True


@pytest.mark.parametrize("score", [-1, 101])
def test_invalid_score(score):
    with pytest.raises(ValueError):
        classify_risk(score, 70)


def test_invalid_score_type():
    with pytest.raises(TypeError):
        classify_risk("70", 70)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        classify_risk(50, 101)


def test_invalid_steps_type():
    with pytest.raises(TypeError):
        assess_rule_risk("test", "not a list")
        
from atlas.app.models import PlanStep


def test_risk_scoring_with_real_plan_step():
    step = PlanStep(
        title="Delete temporary files",
        description="Execute cleanup",
        agent="coder",
    )

    result = assess_rule_risk(
        goal="Clean up temporary data",
        steps=[step],
    )

    assert result.score == 55
    assert "Coder step: +7" in result.factors
    assert "delete: +40" in result.factors
