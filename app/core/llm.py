"""Step 4: Bilingual (Khmer & English) prompt building and Ollama HTTP client (sync + streaming)."""
from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from app.config import SETTINGS
from app.core.models import Hit

PROMPT_TEMPLATE = """You answer questions using ONLY the supplied document excerpts.
Rules:
1. If the excerpts do not contain enough information, clearly state that you cannot find the answer in the uploaded documents.
2. Do not invent facts or citations. Cite supporting excerpts as [Source 1], [Source 2], etc.
3. Match the user's language strictly: if the user asks in Khmer (ភាសាខ្មែរ), reply in clear, natural, accurate Khmer (do not mix Chinese or unrelated scripts). If the user asks in English, reply in English.

DOCUMENT EXCERPTS:
{context}

USER QUESTION:
{question}

Answer clearly and concisely with [Source N] citations:"""

GENERAL_PROMPT_TEMPLATE = """You are a helpful, accurate, concise AI assistant (like Claude or ChatGPT).
Match the user's language strictly: if the user writes in Khmer (ភាសាខ្មែរ), reply in natural, accurate Khmer without mixing unrelated scripts. If the user writes in English, reply in English.
{history_block}
USER QUESTION:
{question}

ANSWER:"""


class OllamaError(RuntimeError):
    """Raised when communicating with Ollama fails."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def build_prompt(question: str, hits: list[Hit], overview: bool = False) -> str:
    blocks = [
        f"[Source {i}: {h.chunk.source}, page {h.chunk.page}]\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    ]
    prompt = PROMPT_TEMPLATE.format(context="\n\n".join(blocks), question=question)
    if overview and hits:
        prompt += (
            "\n\nFor this overview/summary request, synthesize the main subject, purpose, key points, "
            "and conclusions supported by these passages. Cite the supplied [Source N] labels. "
            "If the excerpts are a sample of a larger document, briefly note that."
        )
    return prompt


def build_general_prompt(question: str, history: list[dict] | None = None) -> str:
    lines: list[str] = []
    for msg in (history or [])[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    history_block = ("\nCONVERSATION HISTORY:\n" + "\n".join(lines) + "\n") if lines else ""
    return GENERAL_PROMPT_TEMPLATE.format(history_block=history_block, question=question)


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

    def _payload(self, prompt: str, model_name: str, stream: bool) -> dict:
        return {
            "model": model_name,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "num_ctx": SETTINGS.num_ctx,
                "temperature": SETTINGS.temperature,
            },
        }

    def generate(self, prompt: str, model_name: str) -> str:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/api/generate",
                    json=self._payload(prompt, model_name, stream=False),
                )
                if resp.status_code == 404:
                    raise OllamaError(
                        f"Model '{model_name}' is not pulled in Ollama yet. Pull it first (e.g., `docker compose exec ollama ollama pull {model_name}`).",
                        status_code=404,
                    )
                resp.raise_for_status()
                return resp.json().get("response", "").strip()
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaError(
                "Could not connect to Ollama. Make sure the Ollama service is running.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                "Ollama timed out while generating the answer. Try a smaller model or shorter question.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError("Ollama returned an unexpected error.", status_code=502) from exc

    def stream_generate(self, prompt: str, model_name: str) -> Iterator[str]:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST",
                    f"{self.base_url}/api/generate",
                    json=self._payload(prompt, model_name, stream=True),
                ) as resp:
                    if resp.status_code == 404:
                        raise OllamaError(
                            f"Model '{model_name}' is not pulled in Ollama yet. Pull it first (e.g., `docker compose exec ollama ollama pull {model_name}`).",
                            status_code=404,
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
