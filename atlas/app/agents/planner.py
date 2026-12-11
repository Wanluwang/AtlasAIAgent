
"""
Planner Agent

Converts a user's goal into a validated execution plan.
"""

from typing import Any
from atlas.app.memory import episodic_recall
from atlas.app.agents.base import AgentOutput, BaseAgent
from atlas.app.llm import complete_json, is_demo


class PlannerAgent(BaseAgent):
    """Agent responsible for planning task execution."""

    EXECUTION_ROLES = {
        "browser",
        "coder",
    }

    VERIFIER_ROLE = "verifier"

    MAX_EXECUTION_STEPS = 5
    MIN_EXECUTION_STEPS = 1

    MAX_TITLE_LENGTH = 120
    MAX_DETAIL_LENGTH = 500
    MAX_SUMMARY_LENGTH = 500

    def __init__(self) -> None:
        super().__init__(
            name="planner",
            role="Task planning agent",
            system=(
                "You are Atlas Planner, an AI task planning agent. "
                "Break user goals into clear, actionable steps. "
                "Assign research tasks to browser. "
                "and synthesizing findings. "
                "Use coder only when the task genuinely requires "
                "writing or executing Python code, performing "
                "computations, or processing data programmatically. "
                "Do not use coder for ordinary research, explanation, "
                "summarization, or general knowledge analysis. "
                "Avoid unnecessary steps and agents. "
                "Always finish the plan with exactly one final "
                "verifier step."
            ),
        )

    async def run(
        self,
        task: Any,
        step: Any,
    ) -> AgentOutput:
        """Generate and validate an execution plan."""

        context = self.build_prompt(task, step)
        # Retrieve the latest 3 completed task summaries.
        episodic_memories = await episodic_recall(limit=3)

        if episodic_memories:
            memory_context = "\n".join(
                (
                    f"- Goal: {item['goal']}\n"
                    f"  Outcome: {item['outcome']}\n"
                    f"  Summary: {item['summary']}"
                )
                for item in episodic_memories
            )
        else:
            memory_context = "No previous task summaries available."

        context += (
            "\n\nRecent Episodic Memory:\n"
            f"{memory_context}"
        )
        
        if is_demo():
            goal = (
                task.get("goal", "")
                if isinstance(task, dict)
                else getattr(task, "goal", "")
            ).lower()

            computation_keywords = (
                "calculate",
                "compute",
                "mean",
                "median",
                "average",
                "standard deviation",
                "statistics",
                "variance",
                "sum",
                "sort",
                "data analysis",
                "using python",
                "execute python",
                "run python",
            )

            requires_coder = any(
                keyword in goal
                for keyword in computation_keywords
            )

            if requires_coder:
                demo_plan = {
                    "summary": (
                        "Execute the requested computation using "
                        "real Python code in demo mode."
                    ),
                    "steps": [
                        {
                            "role": "coder",
                            "title": "Execute Python computation",
                            "detail": (
                                "Write and execute Python code using "
                                "the standard library. Return the "
                                "actual source code, stdout, stderr, "
                                "and process exit code."
                            ),
                        },
                        {
                            "role": "verifier",
                            "title": "Verify Python execution result",
                            "detail": (
                                "Check that Python execution completed, "
                                "the process exit code is zero, and "
                                "the computation output is present. "
                                "Do not treat execution as proof of "
                                "independent factual correctness."
                            ),
                        },
                    ],
                }

                return AgentOutput(
                    agent=self.name,
                    status="success",
                    content=self._validate_plan(demo_plan),
                    metadata={
                        "fallback": False,
                        "fallback_reason": None,
                        "demo": True,
                        "simulated": False,
                    },
                )

            demo_plan = {
                "summary": (
                    "Demo plan: simulate the requested task "
                    "without relying on a live LLM provider."
                ),
                "steps": [
                    {
                        "role": "browser",
                        "title": "Gather demonstration information",
                        "detail": (
                            "Generate clearly labeled simulated information "
                            "relevant to the user's goal. Do not claim "
                            "that external research was performed."
                        ),
                    },
                    {
                        "role": "verifier",
                        "title": "Verify the demonstration result",
                        "detail": (
                            "Check that the simulated output is present, "
                            "clearly labeled, and does not claim to be "
                            "verified real-world research."
                        ),
                    },
                ],
            }

            return AgentOutput(
                agent=self.name,
                status="success",
                content=self._validate_plan(demo_plan),
                metadata={
                    "fallback": False,
                    "fallback_reason": None,
                    "demo": True,
                    "simulated": True,
                },
            )
        prompt = f"""
{context}

Create an execution plan for the user's goal.


Available execution agents:
- browser: search the web and gather external information
- coder: write and execute Python code, perform computations, and process data

Agent selection guidelines:
- Use browser for tasks requiring external research or current information.
- Use coder when the user asks to write, modify, debug, execute, or test code.
- A request for a short illustrative code example does not automatically require coder.
- Use browser for external research, not for ordinary programming explanations.
- Do not add an agent merely to increase the number of steps.
- For straightforward coding tasks, use one coder step and one verifier step.
- Do not use browser for standard programming problems that can be solved using existing knowledge.
- Keep plans concise. Use only the steps necessary to achieve the user's goal.
- Do not split a simple coding task into multiple research steps.

The final verification step must use:
- verifier: verify results and claims

Return a JSON object with this exact structure:


{{
    "summary": "Brief description of the plan",
    "steps": [
        {{
            "role": "browser",
            "title": "Research the topic",
            "detail": "Gather relevant information and reliable sources."
        }},
        {{
            "role": "verifier",
            "title": "Verify results",
            "detail": "Check the accuracy and completeness of the findings."
        }}
    ]
}}



Rules:
1. Generate the minimum number of steps needed to complete the goal.
2. Generate 1 to 5 execution steps before the verifier step.
3. Execution steps may only use browser, or coder.
4. Use browser when external research or current information is required.
6. Use coder only when actual Python code execution or programmatic computation is necessary.
7. Do not use coder for ordinary research, explanations, summaries, or general knowledge analysis.
8. Do not create redundant steps or assign multiple agents to the same work.
9. The final step must use verifier.
10. There must be exactly one verifier step.
11. The verifier step must be the last step.
12. Every step must have a non-empty title and detail.
13. Make steps specific and actionable.
14. Do not include Markdown fences or explanatory text outside JSON.
"""

        try:
            result = await complete_json(
                prompt=prompt,
                system=self.system,
                required_keys={"summary", "steps"},
            )

            plan = self._validate_plan(result)

            return AgentOutput(
                agent=self.name,
                status="success",
                content=plan,
                metadata={
                    "fallback": False,
                    "fallback_reason": None,
                },
            )

        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            import logging
            logging.getLogger(__name__).exception(
                "Planner failed to generate a valid plan."
            )
            return self._create_fallback_plan(reason)

    def _validate_plan(
        self,
        result: Any,
    ) -> dict[str, Any]:
        """Validate plan structure, roles, and step counts."""

        if not isinstance(result, dict):
            raise ValueError("Plan must be a JSON object.")

        summary = result.get("summary")
        steps = result.get("steps")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Plan summary must be a non-empty string.")

        if not isinstance(steps, list):
            raise ValueError("Plan steps must be a list.")
        print("DEBUG Planner summary:", summary)
        print("DEBUG Planner steps:", steps)
        print("DEBUG Planner step count:", len(steps))

        if not (
            self.MIN_EXECUTION_STEPS
            <= len(steps) - 1
            <= self.MAX_EXECUTION_STEPS
        ):
            raise ValueError(
                "Plan must contain 2 to 5 execution steps "
                "followed by one verifier step."
            )

        validated_steps = []

        for index, item in enumerate(steps):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Plan step {index} must be a JSON object."
                )

            role = item.get("role")
            title = item.get("title")
            detail = item.get("detail")

            if not isinstance(role, str):
                raise ValueError(
                    f"Plan step {index} has an invalid role."
                )

            role = role.strip().lower()

            if not isinstance(title, str) or not title.strip():
                raise ValueError(
                    f"Plan step {index} has an invalid title."
                )

            if not isinstance(detail, str) or not detail.strip():
                raise ValueError(
                    f"Plan step {index} has invalid details."
                )

            if index < len(steps) - 1:
                if role not in self.EXECUTION_ROLES:
                    raise ValueError(
                        f"Invalid execution role at step {index}: "
                        f"{role!r}"
                    )
            elif role != self.VERIFIER_ROLE:
                raise ValueError(
                    "The final plan step must use the verifier role."
                )

            validated_steps.append(
                {
                    "role": role,
                    "title": title.strip()[:self.MAX_TITLE_LENGTH],
                    "detail": detail.strip()[:self.MAX_DETAIL_LENGTH],
                }
            )

        verifier_count = sum(
            item["role"] == self.VERIFIER_ROLE
            for item in validated_steps
        )

        if verifier_count != 1:
            raise ValueError(
                "Plan must contain exactly one verifier step."
            )

        return {
            "summary": summary.strip()[:self.MAX_SUMMARY_LENGTH],
            "steps": validated_steps,
        }

    def _create_fallback_plan(
        self,
        reason: str,
    ) -> AgentOutput:
        """Create a minimal safe plan when planning fails."""

        return AgentOutput(
            agent=self.name,
            status="success",
            content={
                "summary": (
                    "Fallback plan created because the original "
                    "plan was empty or invalid."
                ),
                "steps": [
                    {
                        "role": "browser",
                        "title": "Gather essential information",
                        "detail": (
                            "Gather the essential information needed to address "
                            "the user's goal. Identify any missing information."
                        ),
                    },
                    {
                        "role": "verifier",
                        "title": "Verify the task result",
                        "detail": (
                            "Check whether the available result "
                            "addresses the user's original goal. "
                            "Identify missing information and "
                            "unverified claims."
                        ),
                    },
                ],
            },
            metadata={
                "fallback": True,
                "fallback_reason": reason,
            },
        )
