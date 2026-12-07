"""Safety helpers: path confinement, secret redaction, live launch guards.

History: this project began while ``train.exe`` owned both V100s, so the original
guards refused to launch Strata/llama-server at all. Training is finished and GPU
work is authorized, so the guard is now *live*: a launch is refused only while a
``train.exe`` process actually exists, and every launch must name exactly one GPU
(``CUDA_VISIBLE_DEVICES`` 0 or 1) so GPU0 and GPU1 stay pinned to their owners.

Invariants that survive unchanged: never touch the Downloads tree, never print a
credential, never write outside the project root.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATH_ROOTS = ("downloads",)
GPU_FORBIDDEN_MODULES = (
    "torch",
    "cupy",
    "pycuda",
    "numba.cuda",
    "tensorflow",
    "jax",
    "vllm",
    "transformers",
)

# Kept for callers that want to reason about them; no longer blanket-refused.
KNOWN_SERVER_EXECUTABLES = ("strata", "strata.exe", "llama-server", "llama-server.exe")
ALLOWED_GPU_PINS = ("0", "1")

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\b[MN][A-Za-z\d]{23}\.[\w\-]{6}\.[\w\-]{27,}\b"),  # Discord bot token
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{10,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),  # Google API key
)


def redact(text: str | None) -> str:
    """Mask anything that looks like a credential. Never logs raw secrets."""
    if text is None:
        return ""
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


class UnsafePathError(PermissionError):
    pass


class UnsafeLaunchError(RuntimeError):
    pass


def is_forbidden_path(path: str | Path) -> bool:
    s = str(path).replace("\\", "/").lower()
    return "/downloads" in s or s.startswith("downloads")


def guard_path(path: str | Path) -> Path:
    """Resolve a path, refusing the Downloads tree and any escape via '..'."""
    if is_forbidden_path(path):
        raise UnsafePathError("access to Downloads is forbidden by project policy")
    return Path(path).resolve()


def guard_output_path(path: str | Path, root: str | Path) -> Path:
    """Writes must stay inside the project root."""
    p = guard_path(path)
    r = Path(root).resolve()
    if r not in p.parents and p != r:
        raise UnsafePathError(f"refusing to write outside project root: {p}")
    return p


def _default_tasklist() -> str:
    """Return the live process table text (empty when it cannot be read)."""
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["tasklist", "/NH"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return out.stdout or ""
        out = subprocess.run(
            ["ps", "-eo", "comm"], capture_output=True, text=True, timeout=15, check=False
        )
        return out.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def train_exe_running(runner=None) -> bool:
    """Live check: is ``train.exe`` (or ``train``) actually running right now?

    ``runner`` is injectable so tests never depend on the host's process table.
    """
    table = _default_tasklist() if runner is None else str(runner())
    for line in table.splitlines():
        name = line.strip().split()
        if not name:
            continue
        base = os.path.basename(name[0]).lower()
        if base in ("train.exe", "train"):
            return True
    return False


def assert_gpu_pin(visible: str | None) -> str:
    """A launch must name exactly one GPU: '0' or '1'. Never both."""
    if visible is None or str(visible).strip() == "":
        raise UnsafeLaunchError(
            "CUDA_VISIBLE_DEVICES must be set to exactly '0' or '1' for this launch"
        )
    val = str(visible).strip()
    if val not in ALLOWED_GPU_PINS:
        raise UnsafeLaunchError(
            f"CUDA_VISIBLE_DEVICES={val!r} is not allowed; pin exactly one GPU ('0' or '1')"
        )
    return val


def assert_safe_command(cmd: list[str], *, train_running: bool | None = None) -> None:
    """Refuse GPU server launches only while train.exe is actually running.

    ``train_running`` lets a caller pass an already-taken reading; when omitted the
    process table is read live, so a stopped trainer immediately unblocks launches.
    """
    if not cmd:
        raise UnsafeLaunchError("empty command")
    running = train_exe_running() if train_running is None else bool(train_running)
    if not running:
        return
    targets = [str(cmd[0])] + [str(part) for part in cmd[1:]]
    for part in targets:
        base = os.path.basename(part.strip().strip('"').replace("\\", "/")).lower()
        if base in KNOWN_SERVER_EXECUTABLES:
            raise UnsafeLaunchError(
                f"train.exe is running; refusing to launch {base} on the GPUs it owns"
            )


def assert_gpu_env(env: dict[str, str] | None, expected: str) -> None:
    """Check a prepared environment dict pins the GPU the caller intends."""
    if env is None:
        raise UnsafeLaunchError("no environment supplied for a GPU launch")
    got = env.get("CUDA_VISIBLE_DEVICES")
    if str(got).strip() != str(expected):
        raise UnsafeLaunchError(
            f"CUDA_VISIBLE_DEVICES={got!r} but this launch is the GPU{expected} one"
        )


def find_forbidden_python_imports(source: str) -> list[str]:
    """Very small import scanner used by the safety test (no imports executed)."""
    hits: list[str] = []
    for mod in GPU_FORBIDDEN_MODULES:
        root = mod.split(".")[0]
        if re.search(rf"(?m)^\s*(?:import|from)\s+{re.escape(root)}\b", source):
            hits.append(mod)
    return hits


def describe_host_gpus() -> str:
    """Small diagnostic used by the launchers' preflight (never a hard failure)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return (out.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


if __name__ == "__main__":  # tiny preflight when run directly
    print(f"python={sys.version.split()[0]} train_exe_running={train_exe_running()}")
    print(describe_host_gpus())
