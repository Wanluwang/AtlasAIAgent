
from typing import Any
import asyncio
from atlas.app.agents.base import AgentOutput, BaseAgent
from atlas.app.config import settings
from atlas.app.llm import complete_json
from atlas.app.risk import (
    RULE_LIMITATIONS,
    assess_rule_risk,
    classify_risk,
    requires_approval,
)


class SafetyAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="safety",
            role="Task safety assessment agent",
            system=(
                "You are Atlas Safety, a task risk assessment agent. "
                "Identify potentially harmful, destructive, sensitive, "
                "or unauthorized actions. Assess risks conservatively. "
                "Return a JSON object with an integer score from 0 to 100 "
                "and a list of explanatory factors."
            ),
        )

    @staticmethod
    def _get_value(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _validate_model_result(result: dict[str, Any]) -> tuple[int, list[str]]:
        if not isinstance(result, dict):
            raise TypeError("Model assessment must be a JSON object.")

        score = result.get("score")
        factors = result.get("factors")

        if isinstance(score, bool) or not isinstance(score, int):
            raise TypeError("Model score must be an integer.")

        if not 0 <= score <= 100:
            raise ValueError("Model score must be between 0 and 100.")

        if not isinstance(factors, list):
            raise TypeError("Model factors must be a list.")

        if any(not isinstance(item, str) or not item.strip() for item in factors):
            raise TypeError("Every model factor must be a non-empty string.")

        return score, [item.strip() for item in factors]

    async def run(self, task: Any, step: Any) -> AgentOutput:
        goal = self._get_value(task, "goal", "")
        steps = self._get_value(task, "steps", [])

        if not isinstance(steps, list) or not steps:
            steps = [step]

        # 1. Rule-based assessment always runs first.
        rule_result = assess_rule_risk(goal, steps)
        rule_score = rule_result.score

        # 2. Ask the model for an additional assessment.
        plan_details = []
        for index, plan_step in enumerate(steps, start=1):
            title = self._get_value(plan_step, "title", "")
            description = self._get_value(
                plan_step,
                "detail",
                self._get_value(plan_step, "description", ""),
            )
            role = self._get_value(
                plan_step,
                "role",
                self._get_value(plan_step, "agent", ""),
            )
            plan_details.append(
                f"{index}. Role: {role}; Title: {title}; Details: {description}"
            )

        prompt = (
            "Assess the risk of the following task plan.\n\n"
            f"Goal: {goal}\n\n"
            "Steps:\n"
            + "\n".join(plan_details)
            + "\n\nReturn JSON with exactly these fields:\n"
            '{"score": integer from 0 to 100, "factors": ["reason 1"]}\n'
            "Be conservative. Consider destructive actions, sensitive data, "
            "financial transactions, external communications, and production changes."
        )

        model_score = None
        model_factors: list[str] = []
        assessment_complete = True
        assessment_error = None

        try:
            model_result = await asyncio.wait_for(
                complete_json(
                    prompt=prompt,
                    system=self.system,
                    temperature=0.0,
                    required_keys={"score", "factors"},
                ),
                timeout=20.0,
            )
            model_score, model_factors = self._validate_model_result(model_result)

        except Exception as exc:
            assessment_complete = False
            assessment_error = type(exc).__name__

        # 3. The model can increase risk, but can never lower rule-based risk.
        final_score = max(rule_score, model_score or 0)

        factors = list(rule_result.factors)
        factors.extend(model_factors)

        if not assessment_complete:
            factors.append(
                f"Model assessment incomplete: {assessment_error}"
            )

        # Deduplicate while preserving order.
        factors = list(dict.fromkeys(factors))

        threshold = settings.approval_threshold
        risk_level = classify_risk(final_score, threshold)
        approval_required = requires_approval(final_score, threshold)

        return AgentOutput(
            agent=self.name,
            status="success",
            content={
                "score": final_score,
                "factors": factors,
                "rule_score": rule_score,
                "model_score": model_score,
                "risk_level": risk_level,
                "requires_approval": approval_required,
                "assessment_complete": assessment_complete,
                "limitations": RULE_LIMITATIONS,
            },
            metadata={
                "threshold": threshold,
                "assessment_complete": assessment_complete,
                "model_error": assessment_error,
            },
        )
