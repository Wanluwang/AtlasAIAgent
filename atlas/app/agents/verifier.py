
"""
Verifier Agent

Responsible for checking task execution results and deciding
whether the task output satisfies the user's goal.
"""
import ast
import math
import re
import statistics
import json
from typing import Any
from datetime import datetime, timezone

from atlas.app.agents.base import AgentOutput, BaseAgent
from atlas.app.llm import complete_json
from atlas.app.memory import working_read, working_write


class VerificationError(ValueError):
    """Raised when the model returns an invalid verification result."""


class VerifierAgent(BaseAgent):
    """Agent responsible for verifying execution results."""

    def __init__(self) -> None:
        super().__init__(
            name="verifier",
            role="Result verification agent",
            system=(
                "You are Atlas Verifier, a strict result verification agent. "
                "Evaluate whether the execution results satisfy the user's "
                "goal. Never assume success without sufficient evidence. "
                "Distinguish verified facts from assumptions and failures."
            ),
        )

    @staticmethod
    def _get_value(obj: Any, key: str, default: Any = None) -> Any:
        """Read a value from either a dictionary or an object."""
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _validate_result(result: Any) -> dict[str, Any]:
        """Strictly validate the model's verification response."""

        if not isinstance(result, dict):
            raise VerificationError(
                "Verification response must be a JSON object."
            )

        required = {"passed", "confidence", "notes"}
        missing = required - result.keys()

        if missing:
            raise VerificationError(
                f"Missing verification fields: {', '.join(sorted(missing))}"
            )

        passed = result["passed"]
        confidence = result["confidence"]
        notes = result["notes"]

        # bool is a subclass of int in Python, so check exact type.
        if type(passed) is not bool:
            raise VerificationError(
                "'passed' must be a boolean, not a string or number."
            )

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
        ):
            raise VerificationError(
                "'confidence' must be a number between 0 and 1."
            )

        if not 0.0 <= confidence <= 1.0:
            raise VerificationError(
                "'confidence' must be between 0 and 1."
            )

        if not isinstance(notes, str) or not notes.strip():
            raise VerificationError(
                "'notes' must be a non-empty string."
            )

        missing_information = result.get("missing_information", [])

        if not isinstance(missing_information, list):
            raise VerificationError(
                "'missing_information' must be a list of strings."
            )

        if not all(
            isinstance(item, str) and item.strip()
            for item in missing_information
        ):
            raise VerificationError(
                "'missing_information' must contain non-empty strings only."
            )

        return {
            "passed": passed,
            "confidence": float(confidence),
            "notes": notes.strip(),
            "missing_information": [
                item.strip() for item in missing_information
            ],
        }

    @staticmethod
    def _collect_latest_outputs(task: Any) -> list[dict[str, Any]]:
        """
        Collect the latest output stored on each plan step.

        PlanStep.output is treated as the current version. A newer
        rework result must replace the previous output before verification.
        """

        steps = VerifierAgent._get_value(task, "steps", []) or []
        outputs = []

        for index, step in enumerate(steps, start=1):
            output = VerifierAgent._get_value(step, "output", {})
            error = VerifierAgent._get_value(step, "error")
            status = VerifierAgent._get_value(step, "status", "unknown")

            outputs.append({
                "step_number": index,
                "title": VerifierAgent._get_value(step, "title", ""),
                "agent": VerifierAgent._get_value(step, "agent", ""),
                "status": (
                    status.value
                    if hasattr(status, "value")
                    else str(status)
                ),
                "output": output if isinstance(output, dict) else {},
                "error": error,
            })

        return outputs

    @staticmethod
    def _check_obvious_quality_issues(
        outputs: list[dict[str, Any]],
    ) -> list[str]:
        """Detect obvious execution failures and placeholder outputs."""

        issues = []

        placeholder_terms = (
            "placeholder",
            "not implemented",
            "implementation will be added",
            "todo",
            "coming soon",
        )

        for item in outputs:
            status = item["status"].lower()
            output = item["output"]
            error = item["error"]

            if status in {"failed", "error"}:
                issues.append(
                    f"Step {item['step_number']} failed: {error or 'No error details provided.'}"
                )

            if error:
                issues.append(
                    f"Step {item['step_number']} contains an execution error: {error}"
                )

            content = output.get("content", output)
            text = json.dumps(
                content,
                ensure_ascii=False,
                default=str,
            ).lower()

            if any(term in text for term in placeholder_terms):
                issues.append(
                    f"Step {item['step_number']} contains placeholder or unfinished content."
                )

            if output.get("ok") is False:
                issues.append(
                    f"Step {item['step_number']} reports unsuccessful execution."
                )

            if output.get("status") == "error":
                issues.append(
                    f"Step {item['step_number']} reports an error status."
                )

        return issues
    def _verify_demo_outputs(
        self,
        outputs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Check demo workflow without claiming factual verification."""

        issues = self._check_obvious_quality_issues(outputs)

        simulated_outputs = []

        for item in outputs:
            content = item["output"].get("content", item["output"])

            if (
                isinstance(content, dict)
                and content.get("simulated") is True
            ):
                simulated_outputs.append(content)

        if not simulated_outputs:
            raise VerificationError(
                "Demo mode cannot verify factual results. "
                "No explicitly simulated output was found."
            )

        for content in simulated_outputs:
            report = content.get("report")

            if not isinstance(report, str) or not report.strip():
                issues.append(
                    "Simulated output contains an empty research report."
                )

        passed = not issues

        return {
            "passed": passed,
            "confidence": 1.0 if passed else 0.0,
            "notes": (
                "Demo workflow check passed. The simulated output was "
                "checked for completeness and execution errors, "
                "but it was not fact-checked."
                if passed
                else (
                    "Demo workflow check failed:\n"
                    + "\n".join(issues)
                )
            ),
            "missing_information": [
                "Live web sources were not retrieved.",
                "Research claims were not fact-checked.",
            ],
            "simulated": True,
            "verification_mode": "demo_rule_based",
            "quality_issues": issues,
        }
    
    def _verify_python_execution(
        self,
        task: Any,
        outputs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Verify actual Python execution using deterministic checks."""

        issues = self._check_obvious_quality_issues(outputs)

        coder_outputs = [
            item
            for item in outputs
            if item["agent"] == "coder"
        ]

        if not coder_outputs:
            issues.append("No Python execution output was found.")
            content = {}
        else:
            content = coder_outputs[-1]["output"].get(
                "content",
                coder_outputs[-1]["output"],
            )

        if not isinstance(content, dict):
            content = {}
            issues.append("Python execution output is invalid.")

        goal = self._get_value(task, "goal", "")

        match = re.search(r"\[[^\]]*\]", goal)

        if not match:
            issues.append(
                "Could not find a numeric list in the task goal."
            )
            expected = None
        else:
            try:
                data = ast.literal_eval(match.group(0))

                if (
                    not isinstance(data, list)
                    or not data
                    or not all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        for value in data
                    )
                ):
                    raise ValueError("Invalid numeric list.")

                expected = {
                    "count": len(data),
                    "mean": statistics.mean(data),
                    "median": statistics.median(data),
                }

            except (ValueError, SyntaxError, TypeError) as exc:
                expected = None
                issues.append(
                    f"Could not calculate expected results: {exc}"
                )

        returncode = content.get("returncode")
        timed_out = content.get("timed_out", False)
        stdout = content.get("stdout", "")

        if returncode != 0:
            issues.append(
                f"Python process did not exit successfully. "
                f"Return code: {returncode!r}."
            )

        if timed_out:
            issues.append("Python execution timed out.")

        if content.get("ok") is not True:
            issues.append("Coder did not report successful execution.")

        if content.get("simulated") is not False:
            issues.append(
                "Execution is not explicitly identified as real Python execution."
            )

        if not isinstance(content.get("code"), str) or not content["code"].strip():
            issues.append("Executed Python source code is missing.")

        if not isinstance(stdout, str) or not stdout.strip():
            issues.append("Python stdout is empty.")

        if expected is not None and isinstance(stdout, str):
            count_match = re.search(
                r"Count:\s*(\d+)",
                stdout,
                re.IGNORECASE,
            )
            mean_match = re.search(
                r"Mean:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
                stdout,
                re.IGNORECASE,
            )
            median_match = re.search(
                r"Median:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
                stdout,
                re.IGNORECASE,
            )

            if not count_match:
                issues.append("Python stdout is missing Count.")
            elif int(count_match.group(1)) != expected["count"]:
                issues.append("Count does not match the task input.")

            for label, result_match in (
                ("Mean", mean_match),
                ("Median", median_match),
            ):
                if not result_match:
                    issues.append(
                        f"Python stdout is missing {label}."
                    )
                    continue

                actual = float(result_match.group(1))
                expected_value = expected[label.lower()]

                if not math.isclose(
                    actual,
                    expected_value,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                ):
                    issues.append(
                        f"{label} mismatch: expected "
                        f"{expected_value}, got {actual}."
                    )

        passed = not issues

        return {
            "passed": passed,
            "confidence": 1.0 if passed else 0.0,
            "notes": (
                "Python execution checks passed. The process exited "
                "successfully, and Count, Mean, and Median match "
                "independent calculations from the task input. "
                "This is deterministic execution verification, "
                "not an external factual assessment."
                if passed
                else (
                    "Python execution verification failed:\n"
                    + "\n".join(issues)
                )
            ),
            "missing_information": [],
            "simulated": False,
            "verification_mode": "python_execution_rule_based",
            "quality_issues": issues,
        }
    async def _build_verification_prompt(
        self,
        task: Any,
        step: Any,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Build a prompt using the latest execution results and memory."""

        task_id = self._get_value(task, "id", "")
        goal = self._get_value(task, "goal", "")
        outputs = self._collect_latest_outputs(task)

        memory_notes = await working_read(task_id)
        # Keep only the newest memory note from each agent.
        latest_notes_by_agent = {}

        for note in memory_notes:
            agent_name = note.get("agent", "unknown")
            latest_notes_by_agent[agent_name] = note

        latest_memory_notes = list(latest_notes_by_agent.values())

        context = self.build_prompt(task, step)

        prompt = f"""
{context}

USER GOAL:
{goal}

LATEST EXECUTION OUTPUTS:
{json.dumps(outputs, ensure_ascii=False, default=str, indent=2)}

LATEST WORKING MEMORY (newest note per agent):
{json.dumps(latest_memory_notes, ensure_ascii=False, default=str, indent=2)}

IMPORTANT:
- The latest note from each agent supersedes its older notes.
- Do not use outdated notes as the basis for the current verification.
- Use the latest step outputs as the primary evidence.

OBVIOUS QUALITY ISSUES:
{json.dumps(self._check_obvious_quality_issues(outputs), ensure_ascii=False)}

YOUR TASK:
Evaluate whether the latest execution results satisfy the user's goal.

Check all of the following:

1. Placeholder or unfinished output.
2. Whether the core question or requested task was actually answered.
3. Unsupported factual claims or conclusions.
4. Fabricated or unexplained numbers.
5. Contradictions between execution steps.
6. Whether failed execution results are incorrectly presented as successful.
7. Whether the available information is sufficient.

INSUFFICIENT INFORMATION:
An answer that honestly explains what information is missing may pass
if it appropriately addresses the user's goal and does not pretend
to know unavailable facts. If it passes, explicitly identify the missing information
in the missing_information field. If no information is missing, return an empty list.

CONFIDENCE:
Confidence is only your own subjective assessment of this verification.
It is not a statistical probability or a measured accuracy score.

DECISION:
Set passed=false if important requirements are unmet, evidence is
insufficient without an honest disclosure, or material contradictions
remain. Notes must provide concrete corrections that another agent
can perform.

Return exactly one JSON object with:
- passed: boolean
- confidence: number between 0 and 1
- notes: non-empty string
- missing_information: list of strings; use an empty list if nothing is missing

Never return "true" or "false" as strings.
"""

        return prompt, outputs, latest_memory_notes

    async def run(
        self,
        task: Any,
        step: Any,
    ) -> AgentOutput:
        """Verify the latest execution results."""

        task_id = self._get_value(task, "id", "")
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            # Use rule-based verification when execution contains
            # explicitly simulated output, regardless of LLM provider.
            outputs = self._collect_latest_outputs(task)

            has_simulated_output = any(
                isinstance(
                    item["output"].get("content", item["output"]),
                    dict,
                )
                and item["output"].get(
                    "content",
                    item["output"],
                ).get("simulated") is True
                for item in outputs
            )
            goal = self._get_value(task, "goal", "").lower()

            is_python_statistics_task = (
                any(
                    keyword in goal
                    for keyword in ("mean", "median", "average")
                )
                and re.search(r"\[[^\]]*\]", goal) is not None
            )

            has_python_execution = any(
                item["agent"] == "coder"
                and isinstance(item["output"], dict)
                and (
                    "returncode" in item["output"]
                    or "returncode" in item["output"].get(
                        "content", {}
                    )
                )
                for item in outputs
            )
            if has_simulated_output:
                verification = self._verify_demo_outputs(outputs)
                verification.update({
                    "verified_at": timestamp,
                    "confidence_disclosure": (
                        "This score reflects rule-based workflow checks only. "
                        "It is not a factual accuracy assessment."
                    ),
                })

                status = (
                    "success"
                    if verification["passed"]
                    else "rework_required"
                )

                message = (
                    "Demo workflow check passed. "
                    "Research content was not fact-checked."
                    if verification["passed"]
                    else "Demo workflow check failed."
                )
            elif (
                is_python_statistics_task
                and has_python_execution
            ):
                verification = self._verify_python_execution(
                    task,
                    outputs,
                )

                verification.update({
                    "verified_at": timestamp,
                    "confidence_disclosure": (
                        "This score reflects deterministic Python "
                        "execution checks and independent calculation "
                        "from the task input. It is not an external "
                        "factual accuracy assessment."
                    ),
                })

                status = (
                    "success"
                    if verification["passed"]
                    else "rework_required"
                )

                message = (
                    "Python execution verification passed."
                    if verification["passed"]
                    else "Python execution verification failed."
                )    
            
            else:
                prompt, outputs, memory_notes = (
                    await self._build_verification_prompt(task, step)
                )

                result = await complete_json(
                    prompt=prompt,
                    system=self.system,
                    temperature=0.0,
                    max_tokens=1200,
                    required_keys={"passed", "confidence", "notes"},
                )

                verification = self._validate_result(result)

                obvious_issues = self._check_obvious_quality_issues(outputs)

                if obvious_issues and verification["passed"]:
                    verification["passed"] = False
                    verification["notes"] = (
                        "Automatic quality checks found issues:\n"
                        + "\n".join(obvious_issues)
                        + "\n\nModel assessment:\n"
                        + verification["notes"]
                    )

                verification.update({
                    "verified_at": timestamp,
                    "confidence_disclosure": (
                        "Confidence is the model's self-assessment, "
                        "not a statistically calibrated probability."
                    ),
                    "quality_issues": obvious_issues,
                })

                status = (
                    "success"
                    if verification["passed"]
                    else "rework_required"
                )

                message = (
                    "Verification passed."
                    if verification["passed"]
                    else "Verification failed. Rework is required."
                )

        except Exception as exc:
            verification = {
                "passed": False,
                "confidence": 0.0,
                "notes": (
                    "Verification could not be completed. "
                    "Do not treat this task as verified. "
                    f"Reason: {type(exc).__name__}: {exc}"
                ),
                "verified_at": timestamp,
                "missing_information": [],
                "confidence_disclosure": (
                    "No model confidence assessment was available."
                ),
                "quality_issues": [],
                "verification_error": type(exc).__name__,
            }

            status = "error"
            message = "Verification failed or could not be completed."

        # Persist the newest verification decision on the task.
        try:
            self._get_value(task, "verification")
            task.verification = verification
            task.verified = verification["passed"]
        except (AttributeError, TypeError, ValueError):
            # The result is still returned in AgentOutput if the supplied
            # task object does not support assignment.
            pass

        memory_content = (
            f"Verification result: passed={verification['passed']}; "
            f"confidence={verification['confidence']}; "
            f"notes={verification['notes']}"
        )

        try:
            await working_write(
                task_id=task_id,
                agent=self.name,
                content=memory_content,
            )
        except (ValueError, TypeError):
            # A memory write failure must not erase the verification result.
            verification["memory_write_error"] = True

        return AgentOutput(
            agent=self.name,
            status=status,
            content={
                "message": message,
                **verification,
            },
            metadata={
                "implementation": "task_4.3",
                "output_count": len(
                    self._collect_latest_outputs(task)
                ),
                "memory_notes_read": len(
                    locals().get("memory_notes", [])
                ),
            },
        )
