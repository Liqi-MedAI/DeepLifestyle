"""Read caller-supplied model profiles and send requests using the selected API format."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, replace
from typing import Any
from urllib import error, request
from urllib.parse import urlsplit

RETRY_HTTP_CODES = {429, 500, 502, 503, 504}
DEFAULT_RETRIES = int(os.getenv("LLM_RETRIES", "4"))
DEFAULT_RETRY_SLEEP = float(os.getenv("LLM_RETRY_SLEEP", "10"))
DEFAULT_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "300"))


class LLMError(RuntimeError):
    pass


def _retry_after_seconds(headers: Any) -> float:
    retry_after = headers.get("Retry-After") if headers else None
    if not retry_after:
        return 0.0
    try:
        return float(retry_after)
    except ValueError:
        return 0.0


def _post(url: str, headers: dict[str, str], body: dict[str, object]) -> dict[str, object]:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last_error: LLMError | None = None

    for attempt in range(DEFAULT_RETRIES + 1):
        req = request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=DEFAULT_TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = LLMError(f"HTTP {exc.code}: {detail}")
            should_retry = exc.code in RETRY_HTTP_CODES and attempt < DEFAULT_RETRIES
            wait_seconds = _retry_after_seconds(exc.headers)
        except TimeoutError as exc:
            last_error = LLMError(f"Request timed out: {exc}")
            should_retry = attempt < DEFAULT_RETRIES
            wait_seconds = 0.0
        except (error.URLError, ConnectionError) as exc:
            raise LLMError(f"Network request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            last_error = LLMError(f"Invalid API JSON response: {exc}")
            should_retry = attempt < DEFAULT_RETRIES
            wait_seconds = 0.0

        if not should_retry:
            raise last_error

        if wait_seconds <= 0:
            wait_seconds = DEFAULT_RETRY_SLEEP * (2 ** attempt)
        print(
            f"LLM request failed ({last_error}); retrying in {wait_seconds:.0f}s "
            f"({attempt + 1}/{DEFAULT_RETRIES})"
        )
        time.sleep(wait_seconds)

    raise last_error or LLMError("Request failed")


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(filter(None, map(_text, value)))
    if isinstance(value, dict):
        return _text(value.get("text", value.get("content", value.get("parts", ""))))
    return ""


@dataclass(frozen=True, repr=False)
class LLMRunner:
    provider: str
    model: str
    api_key: str
    base: str
    kind: str

    def run(self, prompt: str, system_prompt: str | None = None) -> dict[str, object]:
        raw = PROTOCOLS[self.kind](self, prompt, system_prompt)
        return {"response_text": self._extract(raw), "raw_response": raw}

    def _chat_completions(self, prompt: str, system_prompt: str | None) -> dict[str, object]:
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
            {"role": "user", "content": prompt}
        ]
        return _post(
            f"{self.base}/chat/completions",
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            {"model": self.model, "messages": messages},
        )

    def _responses(self, prompt: str, system_prompt: str | None) -> dict[str, object]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "input_text", "text": system_prompt}]})
        messages.append({"role": "user", "content": [{"type": "input_text", "text": prompt}]})
        return _post(
            f"{self.base}/responses",
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            {"model": self.model, "input": messages},
        )

    def _generate_content(self, prompt: str, system_prompt: str | None) -> dict[str, object]:
        body: dict[str, object] = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system_prompt:
            body["system_instruction"] = {"parts": [{"text": system_prompt}]}
        return _post(
            f"{self.base}/models/{self.model}:generateContent",
            {
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            },
            body,
        )

    def _messages(self, prompt: str, system_prompt: str | None) -> dict[str, object]:
        body: dict[str, object] = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            body["system"] = system_prompt
        return _post(
            f"{self.base}/messages",
            {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            body,
        )

    def _extract(self, raw: dict[str, object]) -> str:
        if self.kind == "generate_content":
            candidates = raw.get("candidates", [{}])
            return _text(candidates[0].get("content", {}).get("parts", []))
        if self.kind == "messages":
            return _text(raw.get("content", []))
        if self.kind == "responses":
            output_text = raw.get("output_text")
            if isinstance(output_text, str):
                return output_text
            return _text(raw.get("output", []))
        choices = raw.get("choices", [{}])
        return _text(choices[0].get("message", {}).get("content", ""))


PROTOCOLS = {
    "chat_completions": LLMRunner._chat_completions,
    "responses": LLMRunner._responses,
    "generate_content": LLMRunner._generate_content,
    "messages": LLMRunner._messages,
}


def resolve_models(args: argparse.Namespace) -> tuple[LLMRunner, LLMRunner | None]:
    """Select the generator independently of the default used for dietary analysis."""
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or set(config) != {"default_model", "models"}:
        raise ValueError("Model config must contain only default_model and models.")
    models = config["models"]
    default = config["default_model"]
    if not isinstance(models, dict) or not isinstance(default, str) or default not in models:
        raise ValueError("default_model must name a profile in models.")
    default = args.default_provider or default
    selected = args.provider or default

    fields = {"protocol", "model", "base_url", "api_key_env"}
    for name, row in models.items():
        if not isinstance(row, dict) or set(row) != fields or not all(
            isinstance(value, str) and value.strip() for value in row.values()
        ):
            raise ValueError(f"Profile {name} requires exactly these non-empty fields: {', '.join(sorted(fields))}")
        if row["protocol"] not in PROTOCOLS:
            raise ValueError(f"Unsupported protocol for {name}. Choose from {', '.join(PROTOCOLS)}.")

    def connect(name: str, model: str | None, base_url: str | None = None, key: str | None = None) -> LLMRunner:
        if name not in models:
            raise ValueError(f"Unknown model profile: {name}")
        row = models[name]
        base = (base_url or row["base_url"]).strip().rstrip("/")
        url = urlsplit(base)
        if (url.scheme not in ("http", "https") or not url.hostname or
                url.username is not None or url.query or url.fragment):
            raise ValueError(f"Invalid base URL for {name}. Supply a base address without credentials or query.")
        env = row["api_key_env"]
        secret = (key or os.getenv(env, "")).strip()
        if not secret:
            raise ValueError(f"Set {env} for model profile {name}.")
        return LLMRunner(name, model or row["model"], secret, base, row["protocol"])

    if selected == default:
        shared = connect(default, args.default_model, args.base_url, args.api_key)
        generator = replace(shared, model=args.model) if args.model else shared
        return generator, None if args.generate_only else shared
    generator = connect(selected, args.model, args.base_url, args.api_key)
    return generator, None if args.generate_only else connect(default, args.default_model)
