from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError

from qa_squad.config import Config, require_env
from qa_squad.models import Usage

log = logging.getLogger(__name__)

MAX_RETRIES = 5           # SDK retries 429 / 5xx / connection errors with backoff
EMBED_BATCH = 100
COST_HEADER = "x-litellm-response-cost"   # USD per call, set by a LiteLLM proxy; absent elsewhere → cost unknown
JSON_INSTRUCTION = "Respond with a single JSON object and nothing else."

SECRET_PATTERNS = [
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),   # GitHub tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),                      # OpenAI-style keys
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),  # emails
]


@dataclass
class ChatResult:
    data: dict[str, Any]       # parsed JSON, or {"_error": "..."}
    raw: str
    usage: Usage


def mask_secrets(text: str) -> tuple[str, int]:
    total = 0
    for pattern in SECRET_PATTERNS:
        text, n = pattern.subn("[REDACTED]", text)
        total += n
    return text, total


def response_cost(headers: Any) -> float | None:
    """Cost the proxy charged for one call, or None if it does not report it."""
    try:
        return float(headers[COST_HEADER]) if COST_HEADER in headers else None
    except ValueError:
        return None


def extract_json(text: str) -> dict[str, Any] | None:
    """First JSON object in text; tolerates ```json fences and prose around it."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


class _DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, kind: str, key: list[Any]) -> Path:
        digest = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
        return self.root / kind / f"{digest}.json"

    def get(self, kind: str, key: list[Any]) -> Any | None:
        path = self._path(kind, key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("Corrupted cache entry %s, ignoring", path.name)
            return None

    def put(self, kind: str, key: list[Any], value: Any) -> None:
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(tmp, path)


class LLMClient:
    def __init__(self, config: Config) -> None:
        require_env("OPENAI_API_KEY")
        require_env("OPENAI_BASE_URL")
        self.embeddings_model = config.models.embeddings
        self.cache = _DiskCache(config.data_dir / "llm_cache")
        self.client = OpenAI(max_retries=MAX_RETRIES)


    def chat(self, model: str, system: str, user: str, json_schema_hint: str | None = None) -> ChatResult:
        user, masked = mask_secrets(user)
        if masked:
            log.info("Masked %d secret(s) before sending to %s", masked, model)
        system = "\n\n".join(p for p in (system, json_schema_hint, JSON_INSTRUCTION) if p)

        key = [model, system, user]
        if (hit := self.cache.get("chat", key)) is not None:
            usage = Usage(model, hit["prompt_tokens"], hit["completion_tokens"], 0.0, cached=True, cost=0.0)
            return ChatResult(hit["data"], hit["raw"], usage)

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt_tokens = completion_tokens = 0
        cost: float | None = None
        raw = ""
        data: dict[str, Any] | None = None
        start = time.perf_counter()
        try:
            for attempt in (1, 2):                      # one retry on unparsable JSON
                http = self.client.chat.completions.with_raw_response.create(
                    model=model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=messages,
                )
                resp = http.parse()
                if (call_cost := response_cost(http.headers)) is not None:
                    cost = (cost or 0.0) + call_cost
                raw = resp.choices[0].message.content or ""
                if resp.usage:
                    prompt_tokens += resp.usage.prompt_tokens
                    completion_tokens += resp.usage.completion_tokens
                data = extract_json(raw)
                if data is not None:
                    break
                log.warning("Unparsable JSON from %s (attempt %d)", model, attempt)
                messages += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "That was not valid JSON. Return only the JSON object."},
                ]
        except OpenAIError as e:
            log.warning("Chat call to %s failed: %s", model, e)
            data = {"_error": f"api: {type(e).__name__}"}

        if data is None:
            data = {"_error": "json_parse"}
        usage = Usage(model, prompt_tokens, completion_tokens, time.perf_counter() - start, cached=False, cost=cost)
        if "_error" not in data:
            self.cache.put("chat", key, {"data": data, "raw": raw,
                                         "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens})
        log.debug("chat %s: %d+%d tokens, %.1fs", model, prompt_tokens, completion_tokens, usage.seconds)
        return ChatResult(data, raw, usage)


    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        model = self.embeddings_model
        prepared: list[str] = []
        masked_total = 0
        for text in texts:
            text, n = mask_secrets(text)
            masked_total += n
            prepared.append(text.strip() or " ")     # API rejects empty strings
        if masked_total:
            log.info("Masked %d secret(s) before embedding", masked_total)

        vectors: list[list[float] | None] = [self.cache.get("embed", [model, t]) for t in prepared]
        missing = [i for i, v in enumerate(vectors) if v is None]
        tokens = 0
        cost: float | None = 0.0 if not missing else None
        start = time.perf_counter()
        for b in range(0, len(missing), EMBED_BATCH):
            idx = missing[b:b + EMBED_BATCH]
            http = self.client.embeddings.with_raw_response.create(model=model, input=[prepared[i] for i in idx])
            resp = http.parse()
            if (call_cost := response_cost(http.headers)) is not None:
                cost = (cost or 0.0) + call_cost
            tokens += resp.usage.prompt_tokens if resp.usage else 0
            for i, item in zip(idx, sorted(resp.data, key=lambda d: d.index)):
                vectors[i] = item.embedding
                self.cache.put("embed", [model, prepared[i]], item.embedding)

        usage = Usage(model, tokens, 0, time.perf_counter() - start, cached=not missing, cost=cost)
        log.debug("embed %s: %d texts, %d from cache, %d tokens", model, len(texts), len(texts) - len(missing), tokens)
        return vectors, usage  # type: ignore[return-value]  # all filled above