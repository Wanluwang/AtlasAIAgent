
"""
Python code execution tool.

Executes self-contained Python scripts in a temporary directory
using an isolated Python interpreter.
"""

import ast
import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


# ==================================
# Execution Limits
# ==================================

DEFAULT_TIMEOUT = 10
MAX_TIMEOUT = 30

MAX_STDOUT_CHARS = 4000
MAX_STDERR_CHARS = 2000

SCRIPT_FILENAME = "script.py"

MINIMAL_ENV = {
    "PATH": os.defpath,
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
}

# These modules provide direct access to process, network,
# or low-level operating-system capabilities.
BLOCKED_IMPORTS = {
    "os",
    "subprocess",
    "socket",
    "ctypes",
    "multiprocessing",
    "pty",
    "signal",
}

BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "breakpoint",
}


# ==================================
# Exceptions
# ==================================

class CodeExecutionError(Exception):
    """Raised when code cannot be safely executed."""


# ==================================
# Static Safety Check
# ==================================

def _get_attribute_name(node: ast.AST) -> str:
    """Convert an attribute chain into a dotted name."""

    parts = []

    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value

    if isinstance(node, ast.Name):
        parts.append(node.id)

    return ".".join(reversed(parts))


def _check_code_safety(code: str) -> None:
    """
    Block clearly dangerous imports and calls.

    This is a basic static check, not a complete security sandbox.
    """

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise CodeExecutionError(
            f"Invalid Python syntax: {exc}"
        ) from exc

    for node in ast.walk(tree):

        # Check: import os
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_module = alias.name.split(".")[0]

                if root_module in BLOCKED_IMPORTS:
                    raise CodeExecutionError(
                        f"Import of '{root_module}' is blocked."
                    )

        # Check: from os import system
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root_module = module.split(".")[0]

            if root_module in BLOCKED_IMPORTS:
                raise CodeExecutionError(
                    f"Import from '{root_module}' is blocked."
                )

        # Check dangerous built-in calls and OS functions.
        elif isinstance(node, ast.Call):

            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALLS:
                    raise CodeExecutionError(
                        f"Call to '{node.func.id}' is blocked."
                    )

            attribute_name = _get_attribute_name(node.func)

            blocked_attributes = {
                "os.system",
                "os.popen",
                "os.remove",
                "os.unlink",
                "os.rmdir",
                "os.removedirs",
                "os.rename",
                "os.replace",
                "os.exec",
                "os.spawn",
                "os.fork",
                "subprocess.run",
                "subprocess.Popen",
                "subprocess.call",
                "subprocess.check_call",
                "subprocess.check_output",
                "socket.socket",
            }

            if any(
                attribute_name == blocked
                or attribute_name.startswith(blocked + ".")
                for blocked in blocked_attributes
            ):
                raise CodeExecutionError(
                    f"Call to '{attribute_name}' is blocked."
                )


# ==================================
# Output Helpers
# ==================================

def _truncate(text: str, limit: int) -> str:
    """Bound returned output length."""

    if len(text) <= limit:
        return text

    return (
        text[:limit]
        + f"\n...[truncated; limit={limit} characters]"
    )


def _decode_output(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


# ==================================
# Subprocess Execution
# ==================================

async def _terminate_and_reap(
    process: asyncio.subprocess.Process,
) -> None:
    """Terminate a process and wait until it has been reaped."""

    if process.returncode is not None:
        return

    try:
        process.terminate()
    except ProcessLookupError:
        pass

    try:
        await asyncio.wait_for(process.wait(), timeout=2)
    except asyncio.TimeoutError:
        try:
            process.kill()
        except ProcessLookupError:
            pass

        await process.wait()


async def run_python(
    code: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """
    Execute Python code and return a structured result.

    Returns:
        {
            "ok": bool,
            "stdout": str,
            "stderr": str,
            "returncode": int | None,
            "timed_out": bool,
        }
    """

    if not isinstance(code, str) or not code.strip():
        return {
            "ok": False,
            "stdout": "",
            "stderr": "Python code must be a non-empty string.",
            "returncode": None,
            "timed_out": False,
        }

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int)
        or timeout < 1
        or timeout > MAX_TIMEOUT
    ):
        return {
            "ok": False,
            "stdout": "",
            "stderr": (
                f"Timeout must be an integer between 1 and "
                f"{MAX_TIMEOUT} seconds."
            ),
            "returncode": None,
            "timed_out": False,
        }

    try:
        _check_code_safety(code)
    except CodeExecutionError as exc:
        return {
            "ok": False,
            "stdout": "",
            "stderr": str(exc),
            "returncode": None,
            "timed_out": False,
        }

    process = None

    try:
        with tempfile.TemporaryDirectory(
            prefix="atlas_python_"
        ) as temp_dir:

            script_path = Path(temp_dir) / SCRIPT_FILENAME
            script_path.write_text(
                code,
                encoding="utf-8",
            )

            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                str(script_path),
                cwd=temp_dir,
                env=MINIMAL_ENV,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout,
                )

            except asyncio.TimeoutError:
                await _terminate_and_reap(process)

                return {
                    "ok": False,
                    "stdout": "",
                    "stderr": (
                        f"Execution timed out after {timeout} seconds. "
                        "The process was terminated."
                    ),
                    "returncode": None,
                    "timed_out": True,
                }

            stdout = _truncate(
                _decode_output(stdout_bytes),
                MAX_STDOUT_CHARS,
            )

            stderr = _truncate(
                _decode_output(stderr_bytes),
                MAX_STDERR_CHARS,
            )

            return {
                "ok": process.returncode == 0,
                "stdout": stdout,
                "stderr": stderr,
                "returncode": process.returncode,
                "timed_out": False,
            }

    except Exception as exc:
        if process is not None:
            await _terminate_and_reap(process)

        return {
            "ok": False,
            "stdout": "",
            "stderr": (
                f"Execution infrastructure error: "
                f"{type(exc).__name__}: {exc}"
            ),
            "returncode": None,
            "timed_out": False,
        }
