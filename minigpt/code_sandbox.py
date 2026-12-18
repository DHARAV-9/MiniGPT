"""Run generated Python code with OS network isolation and resource limits."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _limits(cpu_seconds: int, memory_mb: int, file_mb: int) -> None:
    """Set child resource ceilings before executing untrusted generated code."""
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb * 1024 * 1024, file_mb * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    if hasattr(resource, "RLIMIT_AS"):
        memory = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def _sandbox_command(script_path: Path, work_dir: Path) -> list[str] | None:
    """Return an OS sandbox command that denies networking, or None if unavailable."""
    bwrap = shutil.which("bwrap")
    if bwrap:
        return [
            bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(work_dir),
            "/work",
            "--chdir",
            "/work",
            sys.executable,
            "-I",
            str(script_path),
        ]
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec:
        profile = (
            "(version 1) (deny default) (allow process*) (allow sysctl-read) "
            "(allow file-read*) "
            f"(allow file-write* (subpath {shlex.quote(str(work_dir))})) "
            "(deny network*)"
        )
        return [sandbox_exec, "-p", profile, sys.executable, "-I", str(script_path)]
    return None


def run_python_source(
    source: str,
    *,
    stdin: str = "",
    timeout_seconds: int = 5,
    cpu_seconds: int = 3,
    memory_mb: int = 512,
    file_mb: int = 1,
) -> dict[str, Any]:
    """Execute source in a no-network subprocess and return status and bounded output."""
    with tempfile.TemporaryDirectory(prefix="minigpt-code-") as temp_name:
        work_dir = Path(temp_name).resolve()
        script_path = work_dir / "candidate.py"
        script_path.write_text(source, encoding="utf-8")
        command = _sandbox_command(script_path, work_dir)
        if command is None:
            return {"status": "sandbox_unavailable", "stdout": "", "stderr": ""}
        try:
            process = subprocess.run(
                command,
                input=stdin,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                cwd=work_dir,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
                preexec_fn=lambda: _limits(cpu_seconds, memory_mb, file_mb),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "stdout": str(exc.stdout or "")[:4096],
                "stderr": str(exc.stderr or "")[:4096],
            }
        if process.returncode == 71 and "sandbox_apply" in process.stderr:
            return {"status": "sandbox_unavailable", "stdout": "", "stderr": ""}
        return {
            "status": "passed" if process.returncode == 0 else "failed",
            "stdout": process.stdout[:4096],
            "stderr": process.stderr[:4096],
        }
