
"""
Coder Agent

Responsible for generating and executing Python code.
"""

import re
from typing import Any

from atlas.app.agents.base import AgentOutput, BaseAgent
from atlas.app.llm import complete_json, is_demo
from atlas.app.tools.code_exec import run_python


MAX_CORRECTIONS = 1


class CoderAgent(BaseAgent):
    """Agent responsible for Python computation."""

    def __init__(self) -> None:
        super().__init__(
            name="coder",
            role="Python code execution agent",
            system=(
                "You are Atlas Coder, a Python programming agent. "
                "Generate self-contained Python scripts using only "
                "the Python standard library. "
                "Never claim code executed successfully unless it did. "
                "Do not use network access, external packages, or "
                "environment secrets."
            ),
        )

    @staticmethod
    def _clean_code(code: str) -> str:
        """Remove Markdown code fences from model output."""

        code = code.strip()

        match = re.fullmatch(
            r"```(?:python|py)?\s*(.*?)```",
            code,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            code = match.group(1).strip()

        return code

    @staticmethod
    def _validate_code(code: Any) -> str:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Model must return a non-empty Python script.")

        return CoderAgent._clean_code(code)

    @staticmethod
    def _demo_code() -> str:
        """Return a real, deterministic statistics demonstration."""

        return '''
import statistics

# Demonstration data only; not real user or external data.
data = [12, 15, 18, 20, 25, 30, 35]

print("Data source: demo sample")
print("Count:", len(data))
print("Mean:", statistics.mean(data))
print("Median:", statistics.median(data))
print("Minimum:", min(data))
print("Maximum:", max(data))
'''

    
    async def _generate_code(
        self,
        context: str,
        previous_code: str | None = None,
        previous_error: str | None = None,
    ) -> str:
        """Ask the model to generate or correct a Python script."""

        prompt = (
            f"{context}\n\n"
            "Generate a complete, self-contained Python script "
            "that solves the computational task. "
            "Use only the Python standard library. "
            "Print the important results to stdout. "
            "Ensure the script is syntactically valid, complete, "
            "and correctly indented. "
        )

        if previous_error:
            prompt += (
                "\nThe previous Python script failed during execution.\n"
                f"Previous code:\n{previous_code}\n\n"
                f"Execution error:\n{previous_error}\n\n"
                "Fix the error. Return the entire corrected script, "
                "not just the changed lines.\n"
            )

        prompt += (
            "\nReturn exactly one valid JSON object with one field named code. "
            "The code field must contain the entire Python script as a JSON string. "
            "Use valid JSON escaping for newlines and double quotes. "
            "Do not use triple-quoted strings to wrap the script. "
            "Do not put Python code outside the JSON object."
        )

        result = await complete_json(
            prompt=prompt,
            system=self.system,
            temperature=0.0,
            max_tokens=4096,
            required_keys={"code"},
        )

        return self._validate_code(result["code"])

    async def run(
        self,
        task: Any,
        step: Any,
    ) -> AgentOutput:
        """Generate, execute, and optionally correct Python code."""

        context = self.build_prompt(task, step)

        execution_records = []
        code = None
        correction_count = 0

        # Demo mode must execute real code without calling the LLM.
        try:
            demo_mode = is_demo()
        except Exception as exc:
            return AgentOutput(
                agent=self.name,
                status="error",
                content={
                    "message": (
                        "LLM provider initialization failed. "
                        "Code was not executed."
                    ),
                    "code": None,
                    "stdout": "",
                    "stderr": str(exc),
                    "ok": False,
                    "execution_records": [],
                },
                metadata={
                    "error": type(exc).__name__,
                    "demo": False,
                },
            )

        if demo_mode:
            code = self._demo_code()
        else:
            try:
                code = await self._generate_code(context)
            except Exception as exc:
                return AgentOutput(
                    agent=self.name,
                    status="error",
                    content={
                        "message": (
                            "Code generation failed. "
                            "No Python code was executed."
                        ),
                        "code": None,
                        "stdout": "",
                        "stderr": str(exc),
                        "ok": False,
                        "execution_records": [],
                    },
                    metadata={
                        "generation_error": type(exc).__name__,
                        "demo": False,
                    },
                )

        # Initial execution plus at most one correction.
        for attempt in range(MAX_CORRECTIONS + 1):
            result = await run_python(code)

            record = {
                "attempt": attempt + 1,
                "code": code,
                "ok": result["ok"],
                "stdout": result["stdout"],
                "stderr": result["stderr"],
            }
            execution_records.append(record)

            if result["ok"]:
                message = (
                    "Demo statistics script executed successfully. "
                    "The input data is a demo sample."
                    if demo_mode
                    else "Python code executed successfully."
                )

                return AgentOutput(
                    agent=self.name,
                    status="success",
                    content={
                        "message": message,
                        "code": code,
                        "stdout": result["stdout"],
                        "stderr": result["stderr"],
                        "ok": True,
                        "execution_records": execution_records,
                        "simulated": False,
                    },
                    metadata={
                        "demo": demo_mode,
                        "correction_count": correction_count,
                        "execution_attempts": len(execution_records),
                    },
                )

            # Do not attempt LLM correction in demo mode.
            if demo_mode or attempt >= MAX_CORRECTIONS:
                break

            correction_count += 1

            try:
                code = await self._generate_code(
                    context=context,
                    previous_code=code,
                    previous_error=result["stderr"],
                )
            except Exception as exc:
                execution_records.append({
                    "attempt": "correction_generation",
                    "ok": False,
                    "error": str(exc),
                })
                break

        last_record = execution_records[-1]

        # Preserve the actual failed execution information.
        last_stdout = last_record.get("stdout", "")
        last_stderr = last_record.get("stderr", "")

        return AgentOutput(
            agent=self.name,
            status="error",
            content={
                "message": (
                    "Code execution failed; the following is a written "
                    "answer. No successful computation is available."
                ),
                "code": code,
                "stdout": last_stdout,
                "stderr": last_stderr,
                "ok": False,
                "execution_records": execution_records,
                "simulated": False,
            },
            metadata={
                "demo": demo_mode,
                "correction_count": correction_count,
                "execution_attempts": sum(
                    isinstance(item.get("attempt"), int)
                    for item in execution_records
                ),
            },
        )
