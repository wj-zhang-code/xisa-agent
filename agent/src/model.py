"""Official Chat Completions transport: one request, bounded time, no retries."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx

MAX_REQUEST_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_ERROR_BYTES = 65536
PUBLIC_ERROR_CODES = frozenset({
    "invalid_request_error", "authentication_error", "permission_error", "rate_limit_error",
    "not_found_error", "context_length_exceeded", "invalid_api_key", "insufficient_quota",
    "unsupported_parameter", "upstream_error", "upstream_unavailable", "upstream_timeout",
    "usage_uncertain", "model_usage_uncertain", "upstream_response_incomplete", "internal_server_error",
})


class ModelError(RuntimeError):
    def __init__(self, code: str, *, http_status: int | None = None, request_sent: bool = False,
                 usage: dict | None = None, error_type: str | None = None, response_info: dict | None = None):
        super().__init__(code)
        self.code = code
        self.http_status = http_status
        self.request_sent = request_sent
        self.usage = usage
        self.error_type = error_type
        self.response_info = response_info or {}

    def diagnostic(self) -> dict:
        return {"stage": "model", "code": self.code, "http_status": self.http_status,
                "request_sent": self.request_sent, "usage_unknown": self.request_sent and self.usage is None,
                "usage": self.usage, "error_type": self.error_type, "response_info": self.response_info}


@dataclass
class OfficialModel:
    base_url: str
    model: str
    token: str = field(repr=False)
    max_completion_tokens: int = 32768
    request_seconds: float = 600

    def __post_init__(self):
        parts = urlsplit(self.base_url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                or parts.password or parts.query or parts.fragment
                or not parts.path.rstrip("/").endswith("/v1")):
            raise ModelError("invalid_model_base_url")
        self.base_url = self.base_url.rstrip("/")
        if not self.model.strip() or not self.token.strip() or "\n" in self.token or "\r" in self.token:
            raise ModelError("missing_or_invalid_model_configuration")
        if type(self.max_completion_tokens) is not int or not 1 <= self.max_completion_tokens <= 32768:
            raise ModelError("invalid_output_limit")
        if not 0 < self.request_seconds <= 600:
            raise ModelError("invalid_request_timeout")

    @classmethod
    def from_environment(cls, environment=None):
        env = os.environ if environment is None else environment
        keys = ("BB_MODEL_BASE_URL", "BB_MODEL_NAME", "BB_MODEL_TOKEN_FILE")
        if not all(env.get(key) for key in keys):
            raise ModelError("missing_platform_model_configuration")
        try:
            with Path(env[keys[2]]).open("rb") as stream:
                raw = stream.read(16385)
            if len(raw) > 16384:
                raise ModelError("invalid_task_credential")
            token = raw.decode("utf-8").strip()
        except (OSError, UnicodeError):
            raise ModelError("unreadable_task_credential") from None
        return cls(env[keys[0]], env[keys[1]], token)

    def redact(self, text: str) -> str:
        return text.replace(self.token, "[REDACTED]")

    def public_config(self) -> dict:
        return {"adapter": "official-chat-v1", "model_alias": self.model,
                "max_completion_tokens": self.max_completion_tokens,
                "request_seconds": self.request_seconds, "connect_seconds": 10, "automatic_retries": 0}

    def complete(self, messages: list[dict], tools: list[dict], *, deadline: float) -> dict:
        payload = {"model": self.model, "messages": messages, "tools": tools,
                   "tool_choice": "auto", "parallel_tool_calls": False, "stream": False,
                   "store": False, "n": 1, "max_completion_tokens": self.max_completion_tokens}
        # "replace": a non-UTF-8 file name in a tool result is sent as "?"; valid text is unchanged.
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8", "replace")
        if len(encoded) > MAX_REQUEST_BYTES:
            raise ModelError("request_body_too_large")
        remaining = min(self.request_seconds, deadline - time.monotonic())
        if remaining <= 0:
            raise ModelError("deadline_exhausted")
        started = time.monotonic()
        try:
            data = asyncio.run(asyncio.wait_for(self._request(encoded, remaining), remaining))
        except (TimeoutError, httpx.TimeoutException) as error:
            raise ModelError("request_timeout", request_sent=True, error_type=type(error).__name__,
                             response_info={"elapsed_seconds": round(time.monotonic() - started, 4)}) from None
        except httpx.HTTPError as error:
            raise ModelError("transport_error", request_sent=True, error_type=type(error).__name__,
                             response_info={"elapsed_seconds": round(time.monotonic() - started, 4)}) from None
        except ModelError as error:
            error.response_info["elapsed_seconds"] = round(time.monotonic() - started, 4)
            raise
        try:
            result = self._completion(data)
        except ModelError as error:
            error.response_info["elapsed_seconds"] = round(time.monotonic() - started, 4)
            raise
        result["elapsed_seconds"] = round(time.monotonic() - started, 4)
        return result

    async def _request(self, encoded: bytes, timeout: float) -> dict:
        transport = httpx.AsyncHTTPTransport(retries=0, trust_env=False)
        info = {"phase": "connect_or_headers", "received_bytes": 0, "body_complete": False}
        status = None
        body = bytearray()
        try:
            async with httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False,
                                       timeout=httpx.Timeout(timeout, connect=min(10.0, timeout))) as client:
                async with client.stream("POST", self.base_url + "/chat/completions", content=encoded,
                                         headers={"Authorization": "Bearer " + self.token,
                                                  "Content-Type": "application/json",
                                                  "Accept-Encoding": "identity"}) as response:
                    status = response.status_code
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    info.update(phase="read_body", content_type=content_type if content_type in {
                        "application/json", "text/event-stream", "text/html", "text/plain", ""} else "other")
                    limit = MAX_RESPONSE_BYTES if status == 200 else MAX_ERROR_BYTES
                    async for chunk in response.aiter_bytes():
                        info["received_bytes"] += len(chunk)
                        body.extend(chunk[:max(0, limit - len(body))])
                        if info["received_bytes"] > limit:
                            info["body_limit_exceeded"] = True
                            if status == 200:
                                raise ModelError("response_body_too_large", http_status=status,
                                                 request_sent=True, response_info=dict(info))
                            break
                    else:
                        info["body_complete"] = True
        except asyncio.CancelledError:
            raise ModelError("request_timeout", http_status=status, request_sent=True,
                             error_type="TimeoutError", response_info=dict(info)) from None
        except httpx.HTTPError as error:
            code = "request_timeout" if isinstance(error, httpx.TimeoutException) else "transport_error"
            raise ModelError(code, http_status=status, request_sent=True,
                             error_type=type(error).__name__, response_info=dict(info)) from None
        if status != 200:
            info["phase"] = "http_error_response"
            try:
                parsed = json.loads(body)
                detail = parsed.get("error") if isinstance(parsed, dict) else None
                info["json_error_object"] = isinstance(detail, dict)
                if isinstance(detail, dict):
                    for key in ("code", "type"):
                        value = detail.get(key)
                        if value is not None:
                            info["server_error_" + key] = value if isinstance(value, str) and value in PUBLIC_ERROR_CODES else "unrecognized"
            except (ValueError, UnicodeError):
                info["json_error_object"] = False
            raise ModelError("http_error", http_status=status, request_sent=True, response_info=info)
        try:
            return json.loads(body)
        except (ValueError, UnicodeError):
            info["phase"] = "parse_json"
            raise ModelError("invalid_response_json", http_status=status, request_sent=True, response_info=info) from None

    def _completion(self, data: dict) -> dict:
        def invalid(code="invalid_completion"):
            raw_usage = data.get("usage") if isinstance(data, dict) else None
            known = None
            keys = ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(raw_usage, dict) and all(type(raw_usage.get(key)) is int and raw_usage[key] >= 0 for key in keys):
                known = {key: raw_usage[key] for key in keys}
            choices = data.get("choices") if isinstance(data, dict) else None
            first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            reason = first.get("finish_reason")
            info = {"phase": "validate_completion", "choice_count": len(choices) if isinstance(choices, list) else None,
                    "finish_reason": reason if reason in ("stop", "tool_calls", "length", "content_filter", "function_call", None) else "unrecognized",
                    "usage_present": isinstance(raw_usage, dict),
                    "usage_fields_present": [key for key in keys if isinstance(raw_usage, dict) and key in raw_usage]}
            raise ModelError(code, http_status=200, request_sent=True, usage=known, response_info=info)
        if not isinstance(data, dict):
            invalid()
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            invalid()
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            invalid()
        if message.get("refusal"):
            invalid("model_refusal")
        reason = choice.get("finish_reason")
        if reason not in {"stop", "tool_calls"}:
            invalid("incomplete_completion")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            invalid()
        calls = message.get("tool_calls") or []
        # The engine runs at most 8 and answers the rest as not executed, keeping every id paired.
        if not isinstance(calls, list) or len(calls) > 64:
            invalid("unexpected_tool_batch")
        if (reason == "tool_calls") != bool(calls):
            invalid()
        if not calls and not content:
            invalid("empty_completion")
        identifiers = set()
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                invalid()
            function = call.get("function")
            if (not isinstance(call.get("id"), str) or not 1 <= len(call["id"]) <= 200
                    or not isinstance(function, dict) or not isinstance(function.get("name"), str)
                    or not isinstance(function.get("arguments"), str)
                    or len(function["arguments"]) > 64000):
                invalid()
            if call["id"] in identifiers:
                invalid("duplicate_tool_call_id")
            identifiers.add(call["id"])
        raw_usage = data.get("usage")
        if not isinstance(raw_usage, dict):
            invalid("missing_usage")
        usage = {key: raw_usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if not all(type(value) is int and value >= 0 for value in usage.values()):
            invalid("incomplete_usage")
        normalized = {"role": "assistant", "content": content}
        if calls:
            normalized["tool_calls"] = calls
        return {"message": normalized, "finish_reason": reason, "usage": usage,
                "response_model": data.get("model"), "id": data.get("id"), "attempts": 1}
