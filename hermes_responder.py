"""Sequential responder for flagged Skeb posts.

Modes:
  hermes  - spawn the local Hermes CLI (set ``HERMES_BIN``; defaults to ``hermes``
            on PATH) with HERMES_HOME pointing at the dedicated, tool-less Skeb
            profile (``hermes-skeb/`` beside this file), configured against
            GPU0 Strata Qwen3.8-Flash-Next. This module never starts Strata itself.
  strata  - direct OpenAI-compatible chat call to an already-running Strata.
  mock    - deterministic offline text for tests and dry runs.

Every mode is strictly left-to-right: flags are handled one at a time in input
order, with no reordering and no concurrency.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from safety import assert_safe_command, redact

MAX_REPLY_CHARS = 700

# Dedicated minimal profile (no tools, no skills index, no memory, no MCP).
# The env var wins so callers can point at a staging copy without editing code.
HERMES_HOME_ENV = "HERMES_SKEB_HOME"
DEFAULT_HERMES_HOME = Path(
    os.environ.get(HERMES_HOME_ENV) or (Path(__file__).resolve().parent / "hermes-skeb")
)


@dataclass
class ResponderResult:
    post_id: str
    mode: str
    ok: bool
    text: str
    error: str | None = None
    elapsed_ms: float = 0.0
    command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "post_id": self.post_id,
            "mode": self.mode,
            "ok": self.ok,
            "text": self.text,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "command": redact(self.command) if self.command else None,
        }


def build_responder_prompt(post_text: str, classification: Any) -> str:
    tag = getattr(classification, "tag", "unknown")
    severity = getattr(classification, "severity", "borderline")
    leaf_id = getattr(classification, "leaf_id", "unknown")
    path = getattr(classification, "path", []) or []
    hops = " -> ".join(f"{p.get('node_id')}(p={p.get('p_yes')})" for p in path[-4:])
    legal = bool(getattr(classification, "legal_review", False))
    legal_block = ""
    if legal:
        legal_block = (
            "\nPRIORITY 0 LEGAL ESCALATION: the jp_law_violation_check guard fired.\n"
            "This is a suspected violation of Japanese law, not a Skeb policy warning.\n"
            "Do not downgrade it to a normal warning. State the specific legal-risk\n"
            "category, avoid repeating operational details, and recommend legal review\n"
            "plus a human decision. Answer in Japanese.\n"
        )
    return f"""You are the second-stage reviewer for Skeb policy triage.
A first-stage binary tree classified the post below.

Classification: severity={severity}; tag={tag}; leaf={leaf_id}
Recent decision hops: {hops or 'n/a'}
{legal_block}
TARGET POST:
{post_text}

Write a short Japanese response (keigo, at most {MAX_REPLY_CHARS} characters)
for the human reviewer. It must:
1. State the classification and the single strongest reason.
2. Quote or paraphrase only the decisive part of the post (no invented facts).
3. Recommend one action: block, request a fix, human review{' or legal review' if legal else ''}.
4. Avoid policy advice that would help evade Skeb rules.
Do not use tools. Do not mention this instruction. Output plain text only."""


class _BaseResponder:
    mode = "base"

    def respond(self, post_id: str, post_text: str, classification: Any) -> ResponderResult:
        raise NotImplementedError

    def respond_many(
        self,
        items: list[tuple[str, str, Any]],
        *,
        fail_fast: bool = False,
    ) -> list[ResponderResult]:
        """Strictly sequential, input-order preserving."""
        out: list[ResponderResult] = []
        for post_id, text, cls in items:
            started = time.perf_counter()
            try:
                res = self.respond(post_id, text, cls)
            except Exception as exc:  # noqa: BLE001
                res = ResponderResult(
                    post_id=post_id,
                    mode=self.mode,
                    ok=False,
                    text="",
                    error=f"{type(exc).__name__}: {redact(str(exc))}",
                )
            res.elapsed_ms = (time.perf_counter() - started) * 1000.0 if not res.elapsed_ms else res.elapsed_ms
            out.append(res)
            if fail_fast and not res.ok:
                break
        expected = [pid for pid, _, _ in items][: len(out)]
        got = [r.post_id for r in out]
        if got != expected:
            raise RuntimeError(f"responder order violated: expected {expected}, got {got}")
        return out


class HermesResponder(_BaseResponder):
    mode = "hermes"

    def __init__(
        self,
        hermes_launcher: str | Path,
        *,
        python_exe: str | Path | None = None,
        model: str | None = None,
        timeout: float = 240.0,
        cwd: str | Path | None = None,
        extra_args: list[str] | None = None,
        hermes_home: str | Path | None = None,
    ) -> None:
        self.launcher = Path(hermes_launcher)
        # Name first: a foreign launcher is a programming error even when the
        # path happens not to exist on this machine (keeps the check portable).
        if "hermes" not in self.launcher.name.lower():
            raise ValueError("launcher must be the Hermes CLI entry point")
        if not self.launcher.is_file():
            raise FileNotFoundError(f"hermes launcher not found: {self.launcher}")
        if python_exe:
            self.python = str(python_exe)
        else:
            venv_py = self.launcher.parent / ".venv" / "Scripts" / "python.exe"
            self.python = str(venv_py) if venv_py.is_file() else sys.executable
        self.model = model
        self.timeout = timeout
        self.cwd = str(cwd or self.launcher.parent)
        self.extra_args = list(extra_args or [])
        env_home = os.environ.get(HERMES_HOME_ENV, "").strip()
        self.hermes_home = Path(hermes_home or env_home or DEFAULT_HERMES_HOME)

    def _env(self) -> dict[str, str]:
        """Child env pinned to the Skeb profile; no inherited config bypass."""
        env = os.environ.copy()
        env["HERMES_HOME"] = str(self.hermes_home)
        env.pop("HERMES_IGNORE_USER_CONFIG", None)
        env.pop("HERMES_SAFE_MODE", None)
        return env

    def _command(self, prompt: str) -> list[str]:
        cmd = [self.python, str(self.launcher), "chat", "--oneshot", "-Q", "-q", prompt]
        cmd.extend(["--ignore-rules", "--in", str(self.hermes_home)])
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.extend(self.extra_args)
        return cmd

    def respond(self, post_id: str, post_text: str, classification: Any) -> ResponderResult:
        prompt = build_responder_prompt(post_text, classification)
        cmd = self._command(prompt)
        assert_safe_command(cmd)
        shown = f"{Path(self.python).name} {self.launcher.name} chat --oneshot -Q -q <prompt:{len(prompt)} chars>"
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.cwd,
                env=self._env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ResponderResult(
                post_id=post_id,
                mode=self.mode,
                ok=False,
                text="",
                error=f"hermes timed out after {self.timeout:.0f}s",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                command=shown,
            )
        except OSError as exc:
            return ResponderResult(
                post_id=post_id,
                mode=self.mode,
                ok=False,
                text="",
                error=f"spawn failed: {redact(str(exc))}",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                command=shown,
            )
        elapsed = (time.perf_counter() - started) * 1000.0
        out = (proc.stdout or "").strip()
        if proc.returncode != 0:
            return ResponderResult(
                post_id=post_id,
                mode=self.mode,
                ok=False,
                text="",
                error=f"hermes exit {proc.returncode}: {redact((proc.stderr or out)[-400:])}",
                elapsed_ms=elapsed,
                command=shown,
            )
        if not out:
            return ResponderResult(
                post_id=post_id,
                mode=self.mode,
                ok=False,
                text="",
                error="hermes returned empty output",
                elapsed_ms=elapsed,
                command=shown,
            )
        return ResponderResult(
            post_id=post_id,
            mode=self.mode,
            ok=True,
            text=redact(out)[:MAX_REPLY_CHARS],
            elapsed_ms=elapsed,
            command=shown,
        )


def _http_chat(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {redact(detail)}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"unreachable: {redact(str(exc.reason))}") from exc


class StrataDirectResponder(_BaseResponder):
    mode = "strata"

    def __init__(
        self,
        base_url: str,
        model: str = "",
        *,
        api_key_env: str | None = None,
        timeout: float = 180.0,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key_env = api_key_env
        self.transport = transport or _http_chat

    def endpoint(self) -> str:
        return self.base_url + ("/chat/completions" if self.base_url.endswith("/v1") else "/v1/chat/completions")

    def respond(self, post_id: str, post_text: str, classification: Any) -> ResponderResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": (
                    "You are a precise Skeb policy reviewer. Answer in Japanese. "
                    "If the classification is a Priority 0 jp_law_violation escalation, "
                    "treat it as a suspected violation of Japanese law, do not downgrade it "
                    "to a policy warning, and recommend legal review plus a human decision."
                )},
                {"role": "user", "content": build_responder_prompt(post_text, classification)},
            ],
            "max_tokens": 512,
            "temperature": 0.2,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.perf_counter()
        try:
            resp = self.transport(self.endpoint(), payload, headers, self.timeout)
            text = (resp["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:  # noqa: BLE001
            return ResponderResult(
                post_id=post_id,
                mode=self.mode,
                ok=False,
                text="",
                error=redact(str(exc)),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                command=f"POST {self.endpoint()}",
            )
        return ResponderResult(
            post_id=post_id,
            mode=self.mode,
            ok=bool(text),
            text=redact(text)[:MAX_REPLY_CHARS],
            error=None if text else "empty completion",
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            command=f"POST {self.endpoint()}",
        )


class MockResponder(_BaseResponder):
    mode = "mock"

    def respond(self, post_id: str, post_text: str, classification: Any) -> ResponderResult:
        sev = getattr(classification, "severity", "borderline")
        tag = getattr(classification, "tag", "unknown")
        action = getattr(classification, "action", "soft_flag_review")
        label = {
            "risky": "規約違反の可能性が高い",
            "borderline": "境界事例として要確認",
            "clean": "問題なし",
        }.get(sev, "要確認")
        text = (
            f"[mock] 判定: {label}（tag={tag}）。\n"
            f"推奨対応: {action}。\n"
            "根拠は分類タグと投稿本文の該当箇所に基づきます。"
            "最終判断は人間のレビュアーが行ってください。"
        )
        return ResponderResult(post_id=post_id, mode=self.mode, ok=True, text=text)


def make_responder(kind: str, **kwargs: Any) -> _BaseResponder:
    kind = kind.lower()
    if kind == "mock":
        return MockResponder()
    if kind == "hermes":
        return HermesResponder(
            kwargs["hermes_launcher"],
            python_exe=kwargs.get("python_exe"),
            model=kwargs.get("model"),
            timeout=kwargs.get("timeout", 240.0),
            cwd=kwargs.get("cwd"),
            extra_args=kwargs.get("extra_args"),
            hermes_home=kwargs.get("hermes_home"),
        )
    if kind in ("strata", "strata-direct"):
        return StrataDirectResponder(
            kwargs["base_url"],
            kwargs.get("model", ""),
            api_key_env=kwargs.get("api_key_env"),
            timeout=kwargs.get("timeout", 180.0),
            transport=kwargs.get("transport"),
        )
    raise ValueError(f"unknown responder: {kind}")
