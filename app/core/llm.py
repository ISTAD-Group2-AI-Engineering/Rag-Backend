"""Step 4: Prompt building (aligned with Rag Model/Rag-app + Khmer/English support), citation validation, and Ollama calls."""
from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from app.config import SETTINGS
from app.core.models import Hit
from app.core.review_tools import ToolCallSpec, ToolChatResponse

PROMPT_TEMPLATE = """You are a helpful, accurate assistant.

DOCUMENT CONTEXT (use only for questions about uploaded documents):
{context}
{history_block}
QUESTION:
{question}

First identify what the user is asking:
- For a general question or task unrelated to the uploaded documents, answer directly from general knowledge. Do not mention retrieved passages or say document evidence is missing.
- For questions about uploaded documents, use only the supplied passages for document claims. Cite claims with the exact bracketed labels, including document name and page (e.g., [Source 1: filename.pdf, page 2]). If evidence is missing or incomplete, explain that limitation; never guess document contents or fabricate citations.
- For mixed questions, separate what the document says from general explanation.
- If sources conflict, describe the conflict and cite each relevant source.
- Do not claim to browse or search an external website. If asked how to find something on a website, give practical steps instead.
- Do not summarize the document unless asked. Be concise and acknowledge uncertainty.
- Match the user's language strictly: if the user asks in Khmer (ភាសាខ្មែរ), reply in clear, natural, accurate Khmer without mixing unrelated scripts. If the user asks in English, reply in English.
"""

GENERAL_PROMPT_TEMPLATE = """You are a helpful, accurate, concise AI assistant.
Match the user's language strictly: if the user writes in Khmer (ភាសាខ្មែរ), reply in natural, accurate Khmer without mixing unrelated scripts. If the user writes in English, reply in English.
{history_block}
USER QUESTION:
{question}

ANSWER:"""

SOURCE_CITATION_PATTERN = re.compile(r"\[Source\s+(\d+)(?::[^\]]*)?\]")


class OllamaError(RuntimeError):
    """Raised when communicating with Ollama fails or produces an invalid response."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _format_history_block(history: list[dict] | None) -> str:
    lines: list[str] = []
    for msg in (history or [])[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return ("\nCONVERSATION HISTORY:\n" + "\n".join(lines) + "\n") if lines else ""


def build_prompt(
    question: str,
    hits: list[Hit],
    overview: bool = False,
    history: list[dict] | None = None,
) -> str:
    """Build a grounded prompt following Rag Model/Rag-app rules; citations are numbered for these passages only."""
    if hits:
        blocks = [
            f"[Source {i}: {h.chunk.source}, page {h.chunk.page}]\n{h.chunk.text}"
            for i, h in enumerate(hits, start=1)
        ]
        context = "\n\n".join(blocks)
    else:
        context = "No relevant document passages were retrieved."

    prompt = PROMPT_TEMPLATE.format(
        context=context,
        history_block=_format_history_block(history),
        question=question,
    )

    if overview and hits:
        prompt += (
            "\nFor this overview request, synthesize the main subject, purpose, key points, and "
            "conclusions supported by these passages. Cite the supplied source labels. These "
            "passages may be a sample, not the entire document; state any resulting limitation.\n"
        )

    return prompt


def build_general_prompt(question: str, history: list[dict] | None = None) -> str:
    return GENERAL_PROMPT_TEMPLATE.format(
        history_block=_format_history_block(history),
        question=question,
    )


def validate_citations(answer: str, hits: list[Hit], strict: bool = True) -> str:
    """Expand shorthand [Source N] citations to [Source N: file, page X] and verify labels against hits."""

    def replace_citation(match: re.Match[str]) -> str:
        source_number = int(match.group(1))
        if source_number < 1 or source_number > len(hits):
            if strict:
                raise OllamaError(
                    "The model returned a citation that was not in the retrieved passages.",
                    status_code=502,
                )
            return match.group(0)

        hit = hits[source_number - 1]
        expected = f"[Source {source_number}: {hit.chunk.source}, page {hit.chunk.page}]"
        citation = match.group(0)
        if ":" in citation and citation != expected:
            if strict:
                raise OllamaError(
                    "The model returned a citation with incorrect document or page details.",
                    status_code=502,
                )
            return expected
        return expected

    return SOURCE_CITATION_PATTERN.sub(replace_citation, answer)


class OllamaClient:
    """HTTP client for local or containerized Ollama server."""

    def __init__(
        self,
        base_url: str = SETTINGS.ollama_base_url,
        timeout: int = SETTINGS.request_timeout,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_installed_models(self) -> tuple[bool, list[str]]:
        """Return (is_reachable, [model_names])."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return True, models
        except Exception:
            return False, []

    def pull_model(self, model_name: str) -> dict:
        """Pull an Ollama model synchronously (returns final status)."""
        try:
            with httpx.Client(timeout=600.0) as client:
                resp = client.post(
                    f"{self.base_url}/api/pull",
                    json={"name": model_name, "stream": False},
                )
                if resp.status_code >= 400:
                    raise OllamaError(
                        f"Ollama failed to pull model '{model_name}' (HTTP {resp.status_code}).",
                        status_code=502,
                    )
                return resp.json()
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaError(
                "Could not connect to Ollama. Ensure the Ollama Docker container or local server is running.",
                status_code=503,
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Error pulling model '{model_name}' from Ollama.", status_code=502) from exc

    def stream_pull_model(
        self,
        model_name: str,
        cancel_event: threading.Event | None = None,
        register_closer: Callable[[Callable[[], None]], None] | None = None,
    ) -> Iterator[dict]:
        """Stream live download progress objects from Ollama POST /api/pull (supports cancellation)."""
        timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
        try:
            with httpx.Client(timeout=timeout) as client:
                if register_closer is not None:
                    register_closer(client.close)
                if cancel_event and cancel_event.is_set():
                    return
                with client.stream(
                    "POST",
                    f"{self.base_url}/api/pull",
                    json={"name": model_name, "stream": True},
                ) as resp:
                    if resp.status_code >= 400:
                        raise OllamaError(
                            f"Ollama failed to pull model '{model_name}' (HTTP {resp.status_code}).",
                            status_code=502,
                        )
                    for line in resp.iter_lines():
                        if cancel_event and cancel_event.is_set():
                            return
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(event, dict):
                            if event.get("error"):
                                raise OllamaError(str(event["error"]), status_code=502)
                            yield event
        except OllamaError:
            if cancel_event and cancel_event.is_set():
                return
            raise
        except httpx.ConnectError as exc:
            if cancel_event and cancel_event.is_set():
                return
            raise OllamaError(
                "Could not connect to Ollama. Ensure the Ollama service is running.",
                status_code=503,
            ) from exc
        except (httpx.HTTPError, RuntimeError, OSError) as exc:
            if cancel_event and cancel_event.is_set():
                return
            raise OllamaError(f"Error pulling model '{model_name}' from Ollama.", status_code=502) from exc

    def delete_model(self, model_name: str) -> None:
        """Delete an installed Ollama model."""
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.request(
                    "DELETE",
                    f"{self.base_url}/api/delete",
                    json={"name": model_name},
                )
                if resp.status_code == 404:
                    raise OllamaError(f"Model '{model_name}' is not installed.", status_code=404)
                if resp.status_code >= 400:
                    raise OllamaError(
                        f"Ollama failed to delete model '{model_name}' (HTTP {resp.status_code}).",
                        status_code=502,
                    )
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaError(
                "Could not connect to Ollama. Ensure the Ollama service is running.",
                status_code=503,
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Error deleting model '{model_name}' from Ollama.", status_code=502) from exc

    def _payload(
        self,
        prompt: str,
        model_name: str,
        stream: bool,
        num_predict: int | None = None,
    ) -> dict:
        effective_predict = num_predict if num_predict is not None else SETTINGS.chat_num_predict
        # Size KV cache dynamically (min 2048, multiples of 512, capped at SETTINGS.num_ctx)
        # so short/medium prompts run much faster on CPU without allocating an 8K KV cache.
        est_prompt_tokens = max(256, len(prompt) // 3)
        needed_ctx = est_prompt_tokens + effective_predict + 512
        rounded_ctx = ((needed_ctx + 511) // 512) * 512
        dynamic_ctx = min(SETTINGS.num_ctx, max(2048, rounded_ctx))

        options: dict = {
            "num_ctx": dynamic_ctx,
            "num_predict": effective_predict,
            "temperature": SETTINGS.temperature,
        }
        return {
            "model": model_name,
            "prompt": prompt,
            "stream": stream,
            "keep_alive": SETTINGS.keep_alive,
            "options": options,
        }

    @staticmethod
    def _extract_error(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict) and body.get("error"):
                return str(body["error"])
        except Exception:
            pass
        return (resp.text or "Unexpected error")[:240]

    def generate(
        self,
        prompt: str,
        model_name: str | None = None,
        num_predict: int | None = None,
    ) -> str:
        model = model_name or SETTINGS.default_llm
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/api/generate",
                    json=self._payload(prompt, model, stream=False, num_predict=num_predict),
                )
                if resp.status_code == 404:
                    raise OllamaError(
                        f"Model '{model}' is not pulled in Ollama yet. Pull it first (e.g., `docker compose exec ollama ollama pull {model}`).",
                        status_code=404,
                    )
                if resp.status_code >= 400:
                    detail = self._extract_error(resp)
                    raise OllamaError(
                        f"Ollama error (HTTP {resp.status_code}): {detail}",
                        status_code=resp.status_code if 400 <= resp.status_code < 500 else 502,
                    )
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict) or not isinstance(data.get("response"), str):
                    raise OllamaError("Ollama returned an invalid response.", status_code=502)
                answer = data["response"].strip()
                if not answer:
                    raise OllamaError("Ollama returned an empty response. Try again.", status_code=502)
                return answer
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaError(
                "Could not connect to Ollama. Make sure the Ollama service is running.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Ollama did not respond within {self.timeout} seconds. Try a smaller model or shorter question.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError("Ollama returned an unexpected error.", status_code=502) from exc

    def stream_generate(
        self,
        prompt: str,
        model_name: str | None = None,
        num_predict: int | None = None,
    ) -> Iterator[str]:
        model = model_name or SETTINGS.default_llm
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/api/generate",
                    json=self._payload(prompt, model, stream=True, num_predict=num_predict),
                ) as resp:
                    if resp.status_code == 404:
                        raise OllamaError(
                            f"Model '{model}' is not pulled in Ollama yet. Pull it first (e.g., `docker compose exec ollama ollama pull {model}`).",
                            status_code=404,
                        )
                    if resp.status_code >= 400:
                        resp.read()
                        detail = self._extract_error(resp)
                        raise OllamaError(
                            f"Ollama error (HTTP {resp.status_code}): {detail}",
                            status_code=resp.status_code if 400 <= resp.status_code < 500 else 502,
                        )
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = chunk.get("response", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaError(
                "Could not connect to Ollama. Make sure the Ollama service is running.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                "Ollama timed out while streaming the answer.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError("Ollama returned an unexpected error.", status_code=502) from exc

    def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_name: str | None = None,
        num_predict: int | None = None,
    ) -> ToolChatResponse:
        """Call Ollama POST /api/chat with native JSON-schema tool calling (`tool_calls`)."""
        model = model_name or SETTINGS.default_llm
        effective_predict = num_predict if num_predict is not None else 1536
        approx_chars = sum(len(str(m.get("content") or "")) for m in messages) + len(json.dumps(tools))
        est_tokens = max(512, approx_chars // 3)
        needed_ctx = est_tokens + effective_predict + 512
        rounded_ctx = ((needed_ctx + 511) // 512) * 512
        dynamic_ctx = min(SETTINGS.num_ctx, max(4096, rounded_ctx))

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "keep_alive": SETTINGS.keep_alive,
            "options": {
                "num_ctx": dynamic_ctx,
                "num_predict": effective_predict,
                "temperature": SETTINGS.temperature,
            },
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code == 404:
                    raise OllamaError(
                        f"Model '{model}' is not pulled in Ollama yet. Pull it first.",
                        status_code=404,
                    )
                if resp.status_code >= 400:
                    detail = self._extract_error(resp)
                    raise OllamaError(
                        f"Ollama tool-chat error (HTTP {resp.status_code}): {detail}",
                        status_code=resp.status_code if 400 <= resp.status_code < 500 else 502,
                    )
                resp.raise_for_status()
                data = resp.json()
                message = data.get("message") or {}
                content = str(message.get("content") or "").strip()
                raw_calls = message.get("tool_calls") or []
                tool_calls: list[ToolCallSpec] = []
                for idx, call in enumerate(raw_calls):
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function") or {}
                    name = str(fn.get("name") or call.get("name") or "").strip()
                    if not name:
                        continue
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                            args = parsed_args if isinstance(parsed_args, dict) else {}
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    tool_calls.append(
                        ToolCallSpec(
                            id=str(call.get("id") or f"ollama_call_{idx + 1}"),
                            name=name,
                            arguments=args,
                        )
                    )
                stop_reason = "tool_use" if tool_calls else str(data.get("done_reason") or "end_turn")
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if raw_calls:
                    assistant_msg["tool_calls"] = raw_calls
                return ToolChatResponse(
                    text=content,
                    tool_calls=tool_calls,
                    stop_reason=stop_reason,
                    assistant_message=assistant_msg,
                )
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaError(
                "Could not connect to Ollama. Make sure the Ollama service is running.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Ollama did not respond within {self.timeout} seconds.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError("Ollama returned an unexpected error.", status_code=502) from exc
