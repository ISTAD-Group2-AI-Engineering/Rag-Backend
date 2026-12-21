"""Anthropic Claude Messages API client (pure httpx, optional cloud LLM provider)."""
from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from app.config import SETTINGS
from app.core.review_tools import ToolCallSpec, ToolChatResponse


class AnthropicError(RuntimeError):
    """Raised when communicating with the Anthropic Claude API fails."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class AnthropicClient:
    """Lightweight HTTP client for Anthropic Messages API (sync + SSE streaming)."""

    def __init__(
        self,
        api_key: str = SETTINGS.anthropic_api_key,
        base_url: str = SETTINGS.anthropic_base_url,
        anthropic_version: str = SETTINGS.anthropic_version,
        default_model: str = SETTINGS.claude_default_model,
        timeout: int = SETTINGS.request_timeout,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version
        self.default_model = default_model
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise AnthropicError(
                "Anthropic Claude API key is not configured. Set the ANTHROPIC_API_KEY environment variable.",
                status_code=503,
            )
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }

    def _payload(
        self,
        prompt: str,
        model_name: str | None,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        stream: bool,
    ) -> dict:
        payload: dict = {
            "model": (model_name or self.default_model).strip(),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt
        return payload

    def generate(
        self,
        prompt: str,
        model_name: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> str:
        payload = self._payload(
            prompt=prompt,
            model_name=model_name,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/v1/messages",
                    headers=self._headers(),
                    json=payload,
                )
                if resp.status_code == 401:
                    raise AnthropicError(
                        "Anthropic API key is invalid or unauthorized.",
                        status_code=401,
                    )
                if resp.status_code == 429:
                    raise AnthropicError(
                        "Anthropic API rate limit reached. Please retry shortly.",
                        status_code=429,
                    )
                if resp.status_code >= 400:
                    detail = self._extract_error_detail(resp)
                    raise AnthropicError(
                        f"Anthropic API error (HTTP {resp.status_code}): {detail}",
                        status_code=502,
                    )
                data = resp.json()
                blocks = data.get("content", [])
                text = "".join(
                    block.get("text", "")
                    for block in blocks
                    if isinstance(block, dict) and block.get("type") == "text"
                ).strip()
                if not text:
                    raise AnthropicError("Claude returned an empty response.", status_code=502)
                return text
        except AnthropicError:
            raise
        except httpx.ConnectError as exc:
            raise AnthropicError(
                "Could not connect to the Anthropic API. Check network connectivity.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise AnthropicError(
                f"Claude did not respond within {self.timeout} seconds.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise AnthropicError("Unexpected HTTP error calling Anthropic API.", status_code=502) from exc

    def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_name: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> ToolChatResponse:
        """Call Anthropic Messages API with native JSON-schema tool definitions (`tool_use`)."""
        payload: dict[str, Any] = {
            "model": (model_name or self.default_model).strip(),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
            "tools": tools,
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/v1/messages",
                    headers=self._headers(),
                    json=payload,
                )
                if resp.status_code == 401:
                    raise AnthropicError("Anthropic API key is invalid or unauthorized.", status_code=401)
                if resp.status_code == 429:
                    raise AnthropicError("Anthropic API rate limit reached. Please retry shortly.", status_code=429)
                if resp.status_code >= 400:
                    detail = self._extract_error_detail(resp)
                    raise AnthropicError(
                        f"Anthropic API error (HTTP {resp.status_code}): {detail}",
                        status_code=502,
                    )
                data = resp.json()
                blocks = data.get("content") or []
                text_parts: list[str] = []
                tool_calls: list[ToolCallSpec] = []
                for idx, block in enumerate(blocks):
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        piece = str(block.get("text") or "")
                        if piece:
                            text_parts.append(piece)
                    elif btype == "tool_use":
                        raw_input = block.get("input")
                        args = raw_input if isinstance(raw_input, dict) else {}
                        tool_calls.append(
                            ToolCallSpec(
                                id=str(block.get("id") or f"toolu_{idx + 1}"),
                                name=str(block.get("name") or ""),
                                arguments=args,
                            )
                        )
                stop_reason = str(data.get("stop_reason") or ("tool_use" if tool_calls else "end_turn"))
                return ToolChatResponse(
                    text="\n".join(text_parts).strip(),
                    tool_calls=tool_calls,
                    stop_reason=stop_reason,
                    assistant_message={"role": "assistant", "content": blocks},
                )
        except AnthropicError:
            raise
        except httpx.ConnectError as exc:
            raise AnthropicError(
                "Could not connect to the Anthropic API. Check network connectivity.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise AnthropicError(
                f"Claude did not respond within {self.timeout} seconds.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise AnthropicError("Unexpected HTTP error calling Anthropic API.", status_code=502) from exc

    def stream_generate(
        self,
        prompt: str,
        model_name: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        payload = self._payload(
            prompt=prompt,
            model_name=model_name,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/v1/messages",
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code == 401:
                        raise AnthropicError(
                            "Anthropic API key is invalid or unauthorized.",
                            status_code=401,
                        )
                    if resp.status_code == 429:
                        raise AnthropicError(
                            "Anthropic API rate limit reached. Please retry shortly.",
                            status_code=429,
                        )
                    if resp.status_code >= 400:
                        resp.read()
                        detail = self._extract_error_detail(resp)
                        raise AnthropicError(
                            f"Anthropic API error (HTTP {resp.status_code}): {detail}",
                            status_code=502,
                        )

                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw_data = line[len("data:") :].strip()
                        if not raw_data or raw_data == "[DONE]":
                            continue
                        try:
                            event = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue
                        event_type = event.get("type")
                        if event_type == "content_block_delta":
                            delta = event.get("delta") or {}
                            if delta.get("type") == "text_delta":
                                text = delta.get("text", "")
                                if text:
                                    yield text
                        elif event_type == "error":
                            err = event.get("error") or {}
                            raise AnthropicError(
                                err.get("message", "Claude streaming error."),
                                status_code=502,
                            )
                        elif event_type == "message_stop":
                            break
        except AnthropicError:
            raise
        except httpx.ConnectError as exc:
            raise AnthropicError(
                "Could not connect to the Anthropic API. Check network connectivity.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise AnthropicError(
                "Claude timed out while streaming the review.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise AnthropicError("Unexpected HTTP error streaming from Anthropic API.", status_code=502) from exc

    @staticmethod
    def _extract_error_detail(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            return str(body)[:240]
        except Exception:
            return (resp.text or "Unknown error")[:240]
