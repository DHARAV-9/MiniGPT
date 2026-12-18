"""Run generated Python code with OS network isolation and resource limits."""

from __future__ import annotations

import json
import os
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
    if hasattr(resource, "RLIMIT_NPROC"):
        resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if hasattr(resource, "RLIMIT_AS"):
        memory = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def _sandbox_command(script_path: Path, work_dir: Path) -> list[str] | None:
    """Return an OS sandbox command that denies networking, or None if unavailable."""
    bwrap = shutil.which("bwrap")
    if bwrap:
        command = [bwrap, "--unshare-all", "--die-with-parent", "--tmpfs", "/"]
        read_paths = {"/usr", "/lib", "/lib64", "/bin", "/sbin"}
        prefix = Path(sys.prefix).resolve()
        for path in (prefix, Path(sys.base_prefix).resolve()):
            if path.exists() and path != Path("/"):
                read_paths.add(str(path))
        # Bind only runtime directories and Python prefixes; the host home and repo stay hidden.
        mounted_paths: list[Path] = []
        for path_name in sorted(read_paths, key=lambda value: value.count("/")):
            path = Path(path_name)
            if not path.exists():
                continue
            if not any(path.is_relative_to(mount) for mount in mounted_paths):
                ancestors: list[Path] = []
                parent = path.parent
                while parent != Path("/"):
                    ancestors.append(parent)
                    parent = parent.parent
                for directory in reversed(ancestors):
                    if not any(directory.is_relative_to(mount) for mount in mounted_paths):
                        command.extend(["--dir", str(directory)])
                command.extend(["--dir", str(path)])
            command.extend(["--ro-bind", str(path), str(path)])
            mounted_paths.append(path)
        command.extend(
            [
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--dir",
                "/tmp",
                "--dir",
                "/work",
                "--bind",
                str(work_dir),
                "/work",
                "--chdir",
                "/work",
                sys.executable,
                "-I",
                str(script_path),
            ]
        )
        return command
    sandbox_exec = shutil.which("sandbox-exec")
    if sandbox_exec:
        readable_paths = {
            str(Path(sys.prefix).resolve()),
            str(Path(sys.base_prefix).resolve()),
            "/System/Library",
            "/usr/lib",
            "/bin",
            "/usr/bin",
            "/dev/null",
            "/dev/urandom",
        }
        reads = " ".join(
            f"(allow file-read* (subpath {json.dumps(path)}))"
            for path in sorted(readable_paths)
            if Path(path).exists()
        )
        profile = (
            "(version 1) (deny default) (allow process*) (allow sysctl-read) "
            f"{reads} "
            f"(allow file-write* (subpath {json.dumps(str(work_dir))})) "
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
        with (
            tempfile.TemporaryFile(dir=work_dir) as stdout_file,
            tempfile.TemporaryFile(dir=work_dir) as stderr_file,
        ):
            try:
                process = subprocess.run(
                    command,
                    input=stdin,
                    text=True,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    timeout=timeout_seconds,
                    cwd=work_dir,
                    env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
                    preexec_fn=lambda: _limits(cpu_seconds, memory_mb, file_mb),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                stdout_file.seek(0)
                stderr_file.seek(0)
                return {
                    "status": "timeout",
                    "stdout": stdout_file.read(4096).decode("utf-8", errors="replace"),
                    "stderr": stderr_file.read(4096).decode("utf-8", errors="replace"),
                }
            except (OSError, subprocess.SubprocessError):
                return {"status": "sandbox_unavailable", "stdout": "", "stderr": ""}
            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read(4096).decode("utf-8", errors="replace")
            stderr = stderr_file.read(4096).decode("utf-8", errors="replace")
        if process.returncode == 71 and "sandbox_apply" in stderr:
            return {"status": "sandbox_unavailable", "stdout": "", "stderr": ""}
        return {
            "status": "passed" if process.returncode == 0 else "failed",
            "stdout": stdout,
            "stderr": stderr,
        }
