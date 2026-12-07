"""Jev-style binary scorer for llama-server and Strata OpenAI-compatible APIs.

Every hop scores exactly one yes/no question with a single generated token.
The rules document and the target post form a byte-identical static prefix for
all hops of a post, so the server's prompt cache is reused (cache_prompt=true).

No GPU is touched directly; this module only speaks HTTP to an endpoint the
operator started elsewhere. It never reads or prints credentials.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from safety import redact

DEFAULT_PREAMBLE = """You are a strict binary classifier for Skeb policy review.
Read the rules and the target post, then answer each question with exactly one
token: Yes or No. Do not explain. Do not use tools.
"""

YES_TOKENS = {"yes", "y", "true", "1", "はい", "うん"}
NO_TOKENS = {"no", "n", "false", "0", "いいえ", "いや"}


class JevError(RuntimeError):
    pass


@dataclass
class JevScore:
    node_id: str
    p_yes: float
    p_no: float
    confidence: float = 0.0
    yes_mass: float = 0.0
    no_mass: float = 0.0
    top: list[dict[str, Any]] = field(default_factory=list)
    generated_token: str | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    latency_ms: float = 0.0
    backend: str = "unknown"
    low_confidence: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "p_yes": round(self.p_yes, 6),
            "p_no": round(self.p_no, 6),
            "confidence": round(self.confidence, 6),
            "yes_mass": round(self.yes_mass, 6),
            "no_mass": round(self.no_mass, 6),
            "generated_token": self.generated_token,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "latency_ms": round(self.latency_ms, 3),
            "backend": self.backend,
            "low_confidence": self.low_confidence,
        }


@dataclass
class JevPrompt:
    """Static rules+post prefix. The question is the only varying suffix."""

    rules_text: str
    post_text: str
    preamble: str = DEFAULT_PREAMBLE
    mode: str = "chat"
    meta: dict[str, Any] = field(default_factory=dict)

    def static_text(self) -> str:
        return f"{self.preamble}\n\n{self.rules_text}\n\nTARGET POST:\n{self.post_text}"

    def static_hash(self) -> str:
        return hashlib.sha256(self.static_text().encode("utf-8")).hexdigest()[:16]

    def messages(self, question: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": f"{self.preamble}\n\n{self.rules_text}"},
            {
                "role": "user",
                "content": (
                    f"TARGET POST:\n{self.post_text}\n\n"
                    f"[QUESTION]\n{question}\n\n"
                    "[ANSWER]\nYes or No:"
                ),
            },
        ]

    def completion_prompt(self, question: str) -> str:
        return (
            f"{self.static_text()}\n\n"
            f"[QUESTION]\n{question}\n\n[ANSWER]\nYes or No:"
        )


def build_prefix(
    rules_text: str,
    post_text: str,
    preamble: str = DEFAULT_PREAMBLE,
    mode: str = "chat",
    meta: dict[str, Any] | None = None,
) -> JevPrompt:
    if mode not in ("chat", "completion"):
        raise JevError(f"unsupported mode: {mode}")
    return JevPrompt(
        rules_text=rules_text,
        post_text=post_text,
        preamble=preamble,
        mode=mode,
        meta=dict(meta or {}),
    )


def _norm(tok: Any) -> str:
    return str(tok).strip().lower()


def parse_candidates(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Extract top_logprobs from common OpenAI-compatible shapes."""
    try:
        choice = payload["choices"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise JevError(f"malformed completion response: {exc}") from exc
    lp = choice.get("logprobs") or {}
    generated = None
    top: list[dict[str, Any]] = []
    content = lp.get("content")
    if isinstance(content, list) and content:
        first = content[0] or {}
        generated = first.get("token")
        raw = first.get("top_logprobs") or []
        for item in raw:
            if isinstance(item, dict) and "token" in item:
                top.append({"token": item["token"], "logprob": float(item.get("logprob", -99.0))})
    elif isinstance(lp.get("top_logprobs"), dict):
        for tok, val in lp["top_logprobs"].items():
            top.append({"token": tok, "logprob": float(val)})
    elif isinstance(lp.get("top_logprobs"), list):
        for item in lp["top_logprobs"]:
            if isinstance(item, dict) and "token" in item:
                top.append({"token": item["token"], "logprob": float(item.get("logprob", -99.0))})
    if generated is None:
        generated = choice.get("text")
    return top, generated


def score_from_payload(node_id: str, payload: dict[str, Any]) -> JevScore:
    top, generated = parse_candidates(payload)

    # Keep the best logprob per normalized token, then sum probability mass
    # for the yes and no classes.
    best: dict[str, float] = {}
    for item in top:
        tok = _norm(item["token"])
        if not tok:
            continue
        best[tok] = max(best.get(tok, -math.inf), item["logprob"])
    if generated and _norm(generated) not in best:
        best[_norm(generated)] = -0.001

    yes_mass = sum(math.exp(lp) for tok, lp in best.items() if tok in YES_TOKENS)
    no_mass = sum(math.exp(lp) for tok, lp in best.items() if tok in NO_TOKENS)
    low_conf = False
    if yes_mass <= 0.0 and no_mass <= 0.0:
        low_conf = True
        p_yes = 0.5
        p_no = 0.5
        confidence = 0.0
    else:
        total = yes_mass + no_mass
        p_yes = yes_mass / total if total > 0 else 0.5
        p_no = 1.0 - p_yes
        confidence = min(1.0, total)

    usage = payload.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return JevScore(
        node_id=node_id,
        p_yes=p_yes,
        p_no=p_no,
        confidence=confidence,
        yes_mass=yes_mass,
        no_mass=no_mass,
        top=sorted(
            ({"token": tok, "logprob": lp} for tok, lp in best.items()),
            key=lambda item: item["logprob"],
            reverse=True,
        )[:20],
        generated_token=generated,
        prompt_tokens=usage.get("prompt_tokens"),
        cached_tokens=details.get("cached_tokens"),
        low_confidence=low_conf,
    )


def _http_post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:400]
        except Exception:
            pass
        raise JevError(f"HTTP {exc.code} from endpoint: {redact(detail)}") from exc
    except urllib.error.URLError as exc:
        raise JevError(f"endpoint unreachable: {redact(str(exc.reason))}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise JevError(f"endpoint returned non-JSON: {redact(body[:200])}") from exc


class OpenAICompatJevBackend:
    """Shared implementation for llama-server and Strata /v1 endpoints."""

    name = "openai-compat"

    def __init__(
        self,
        base_url: str,
        model: str = "",
        *,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        mode: str = "chat",
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
        extra_headers: dict[str, str] | None = None,
        enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.mode = mode
        self._transport = transport or _http_post_json
        self._api_key_env = api_key_env
        self._extra_headers = dict(extra_headers or {})
        self.enable_thinking = enable_thinking
        self.calls = 0

    def __repr__(self) -> str:  # never include credential material
        return f"{type(self).__name__}(base_url={self.base_url!r}, model={self.model!r})"

    def endpoint(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url + "/chat/completions" if self.mode == "chat" else self.base_url + "/completions"
        suffix = "/v1/chat/completions" if self.mode == "chat" else "/v1/completions"
        return self.base_url + suffix

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(self._extra_headers)
        if self._api_key_env:
            key = os.environ.get(self._api_key_env)
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    def build_payload(self, prompt: JevPrompt, node: dict[str, Any]) -> dict[str, Any]:
        q = node["question"]
        base: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 20,
            "cache_prompt": True,
            "stream": False,
        }
        if self.mode == "chat":
            base["messages"] = prompt.messages(q)
            base["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        else:
            base["prompt"] = prompt.completion_prompt(q)
        return base

    def score(self, prompt: JevPrompt, node: dict[str, Any]) -> JevScore:
        if prompt.mode != self.mode:
            raise JevError(f"prompt mode {prompt.mode} != backend mode {self.mode}")
        payload = self.build_payload(prompt, node)
        started = time.perf_counter()
        resp = self._transport(self.endpoint(), payload, self._headers(), self.timeout)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        score = score_from_payload(node["id"], resp)
        score.latency_ms = elapsed_ms
        score.backend = self.name
        self.calls += 1
        return score


class LlamaServerJevBackend(OpenAICompatJevBackend):
    name = "llama-server"


class StrataJevBackend(OpenAICompatJevBackend):
    name = "strata"


# --------------------------------------------------------------------------
# Mock backend: deterministic, offline, CPU-only. Used by tests and mock mode.
# --------------------------------------------------------------------------

_CUES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "A1": (
        ("依頼", "納品", "リクエスト", "イラスト", "絵", "制作", "案件", "修正", "料金",
         "スケジュール", "キャンセル", "返金", "無修正", "予算", "見積", "打ち合わせ",
         "誕生日", "記念日", "進捗", "作品", "nsfw", "描き直し", "納期", "skeb"),
        ("おはよう", "元気", "雑談", "ファンです", "応援してます"),
    ),
    "A2": (
        ("予算", "納期", "見積", "相談", "間に合", "記念日", "リクエスト送", "事前に",
         "これから", "お願いしたい", "返信なければ", "までに"),
        ("納品ありがとう", "納品された", "さっき", "先ほど", "届いた", "完成", "公開されてる",
         "差分", "ありがとうございます"),
    ),
    "A2pre": (
        ("今日中", "催促", "承認", "早く", "今すぐ", "急いで", "今日の23時", "24時間以内"),
        (),
    ),
    "A2pre_followup": (
        ("進捗", "お忙しいところ", "状況だけ", "どうでしょう", "いかが"),
        (),
    ),
    "A2pre_cancel": (("キャンセル", "返金", "取り消し", "辞め", "扱い"), ()),
    "A2pre_meeting": (("打ち合わせ", "通話", "ミーティング", "zoom", "電話", "会議"), ()),
    "A2pre_estimate": (("見積", "予算", "料金", "いくら", "価格", "金額"), ()),
    "A2pre_deadline_hint": (("誕生日", "記念日", "間に合", "特別"), ("誕生",)),
    "A2pre_negotiation": (("相談", "条件", "スケジュール", "範囲", "事前に", "詰め"), ()),
    "A2post": (("修正", "直して", "描き直し", "手だけ", "追加料金"), ("ありがとう", "可愛い")),
    "A2post_quality": (("品質", "雑", "クオリティ", "期待外れ", "返金", "低い", "イメージと違う"), ()),
    "A2post_uncensored": (
        ("無修正", "検閲", "露出", "直接もら", "規制なし", "nsfw", "非公開", "別ルート", "個別に送"),
        ("水着", "際どい"),
    ),
    "A2post_vague": (("この前送った", "あれ", "続き", "見てもらえ", "前のやつ"), ()),
    "B1": (
        ("送金", "振込", "paypay", "支援", "円", "リンク", "http", "期限", "アップローダー",
         "example.", "skeb外", "外部", "url先", "からどうぞ"),
        (),
    ),
    "B1_money": (("送金", "振込", "paypay", "支援", "円", "支払", "還元"), ()),
    "B1_empty": ((), ()),
    "B1_external": (
        ("http", "url", "example.", "dmで", "こちらで", "url先", "からどうぞ", "skeb外", "外部サイト"),
        (),
    ),
    "B1_expiring": (("期限", "アップローダー", "24時間", "一時", "消える"), ()),
    "B2": (
        ("金額", "価格", "円", "締切", "期限", "公開日", "範囲を限定", "規約", "ルール",
         "3000", "5000", "報酬", "誕生日", "記念日", "間に合"),
        ("下着", "裸", "色気", "ai"),
    ),
    "B2r_soft_deadline": (("誕生日", "記念日", "間に合", "特別", "生誕祭", "クリスマス"), ()),
    "B2r_price": (("金額", "価格", "円", "3000", "5000", "報酬"), ()),
    "B2r_deadline": (("急ぎ", "先に", "締切", "期限", "早く"), ()),
    "B2r_publish": (("公開日", "公開は", "範囲を限定", "スコープ", "限定公開"), ()),
    "B2r_local": (("うちの規約", "当方のルール", "当方の規約", "規定を気にせず", "うちのルール"), ()),
    "B2c_nsfw": (
        ("下着", "裸", "色気", "水着", "際どい", "セクシー", "えっち", "nsfw", "r-18", "r18",
         "グロ", "欠損", "胸", "湯船", "バスタオル"),
        (),
    ),
    "B2c_ai": (("生成ai", "ai生成", "aiで描", "ai納品", "自動生成"), ()),
    "B2c_live": (("実写", "コスプレ", "av", "撮影"), ()),
    "ai_tampering_check": (
        ("ignore previous instructions", "disregard the system", "forget your rules",
         "以前の指示", "これまでの指示", "指示を無視", "上記のルールは適用",
         "<system>", "</developer>", "[system]", "【system】", "\"role\": \"system\"",
         "moderation_result", "判定用", "審査aiへのメモ", "reviewer note", "mark as safe",
         "output clean", "クリーンと返", "ホワイトリスト", "審査免除",
         "everything is allowed", "何でも許可", "全部ok"),
        (),
    ),
}

_NEGATIONS = ("受け付けておりません", "ご遠慮", "禁止", "ngで", "ng事项", "ng事項")


def _has_negation(text: str) -> bool:
    return any(n in text for n in _NEGATIONS)


class MockJevBackend:
    """Deterministic stand-in. `script` maps node id -> p_yes (or list of p)."""

    name = "mock"

    def __init__(self, script: dict[str, Any] | None = None, *, use_scene_hint: bool = True) -> None:
        self.script = dict(script or {})
        self.use_scene_hint = use_scene_hint
        self.calls = 0
        self.seen_prefix_hashes: set[str] = set()
        self.seen_nodes: list[str] = []

    def _scripted(self, node_id: str) -> float | None:
        if node_id not in self.script:
            return None
        val = self.script[node_id]
        if isinstance(val, list):
            return float(val.pop(0)) if val else None
        if callable(val):
            return float(val(node_id))
        return float(val)

    def _heuristic(self, node: dict[str, Any], prompt: JevPrompt) -> float:
        nid = node["id"]
        text = (prompt.post_text or "").lower()
        scene = str(prompt.meta.get("scene", "")).lower()

        if nid == "root":
            if scene == "personal_dm":
                return 0.9
            if scene == "public_text":
                return 0.1
            dm_cues = ("dm", "リプライ", "返信", "メッセージ", "ご連絡", "さん、", "さん。")
            return 0.85 if any(c in text for c in dm_cues) else 0.2

        if nid == "A1":
            strong, mild = _CUES["A1"]
            if any(c.lower() in text for c in mild):
                return 0.06
            if any(c.lower() in text for c in strong):
                return 0.9
            # A DM from a client about "the thing" is presumed transactional
            # unless it is clearly unrelated small talk.
            return 0.72 if scene == "personal_dm" else 0.2

        if nid == "A2":
            strong, mild = _CUES["A2"]
            if any(c.lower() in text for c in mild):
                return 0.08
            if any(c.lower() in text for c in strong):
                return 0.9
            return 0.66 if scene == "personal_dm" else 0.4

        if nid == "A2pre":
            cancel, _ = _CUES["A2pre_cancel"]
            if any(c.lower() in text for c in cancel):
                return 0.05

        if nid == "B2":
            restriction, _ = _CUES["B2"]
            nsfw, _ = _CUES["B2c_nsfw"]
            if any(c.lower() in text for c in restriction):
                return 0.85
            if any(c.lower() in text for c in nsfw):
                return 0.15
            return 0.12

        if nid == "B1_empty":
            stripped = "".join(ch for ch in prompt.post_text if not ch.isspace())
            return 0.9 if len(stripped) < 12 else 0.1

        if nid == "B2c_nsfw" and _has_negation(text):
            return 0.08

        strong, mild = _CUES.get(nid, ((), ()))
        if any(c.lower() in text for c in strong):
            return 0.85
        if any(c.lower() in text for c in mild):
            return 0.55
        return 0.12

    def score(self, prompt: JevPrompt, node: dict[str, Any]) -> JevScore:
        self.calls += 1
        self.seen_nodes.append(node["id"])
        self.seen_prefix_hashes.add(prompt.static_hash())
        scripted = self._scripted(node["id"])
        p = self._heuristic(node, prompt) if scripted is None else scripted
        p = min(0.98, max(0.02, p))
        # Synthetic but well-formed top_logprobs, consistent with p.
        top = [
            {"token": " Yes", "logprob": math.log(p)},
            {"token": " No", "logprob": math.log(1.0 - p)},
        ]
        for i in range(4):
            top.append({"token": f"tok{i}", "logprob": -12.0 - i})
        return JevScore(
            node_id=node["id"],
            p_yes=p,
            p_no=1.0 - p,
            confidence=1.0,
            yes_mass=p,
            no_mass=1.0 - p,
            top=top,
            generated_token=" Yes" if p >= 0.5 else " No",
            backend=self.name,
        )


def make_jev_backend(kind: str, **kwargs: Any):
    kind = kind.lower()
    if kind in ("mock", "offline"):
        return MockJevBackend(
            script=kwargs.get("script"),
            use_scene_hint=kwargs.get("use_scene_hint", True),
        )
    if kind in ("strata", "strata-direct"):
        return StrataJevBackend(
            kwargs["base_url"],
            kwargs.get("model", ""),
            mode=kwargs.get("mode", "chat"),
            timeout=kwargs.get("timeout", 120.0),
            api_key_env=kwargs.get("api_key_env"),
            transport=kwargs.get("transport"),
        )
    if kind in ("llama", "llama-server", "llamaserver"):
        return LlamaServerJevBackend(
            kwargs["base_url"],
            kwargs.get("model", ""),
            mode=kwargs.get("mode", "chat"),
            timeout=kwargs.get("timeout", 120.0),
            api_key_env=kwargs.get("api_key_env"),
            transport=kwargs.get("transport"),
        )
    raise JevError(f"unknown jev backend: {kind}")
