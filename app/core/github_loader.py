"""Safe public GitHub repository, folder, and file fetcher for the RAG Code Reviewer Agent."""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from app.core.code_loader import (
    CodeExtractionError,
    decode_code_bytes,
    detect_language,
    is_supported_code_filename,
)

GITHUB_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

SKIP_DIRS = {
    ".git",
    ".github",
    ".idea",
    ".vscode",
    ".next",
    ".nuxt",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "out",
    "target",
    "vendor",
    "coverage",
    "__pycache__",
    ".gradle",
    "bin",
    "obj",
}

SKIP_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
    "pipfile.lock",
}


class GitHubFetchError(Exception):
    """Raised when a GitHub URL cannot be parsed or fetched."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ParsedGitHubUrl:
    owner: str
    repo: str
    kind: str  # "repo" | "tree" | "blob"
    branch: str | None
    path: str


def parse_github_url(url: str) -> ParsedGitHubUrl:
    """Strictly parse and validate a github.com repository, folder, or file URL."""
    raw = (url or "").strip()
    if not raw:
        raise GitHubFetchError("Please provide a GitHub repository or file URL.", status_code=400)

    if not raw.startswith(("http://", "https://")):
        raw = f"https://{raw}"

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        raise GitHubFetchError(
            "Only github.com URLs are supported (e.g., https://github.com/owner/repo).",
            status_code=400,
        )

    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        raise GitHubFetchError(
            "Invalid GitHub URL. Expected https://github.com/<owner>/<repo>.",
            status_code=400,
        )

    owner = parts[0]
    repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    if not GITHUB_OWNER_REPO_RE.match(owner) or not GITHUB_OWNER_REPO_RE.match(repo):
        raise GitHubFetchError("Invalid GitHub owner or repository name.", status_code=400)

    if len(parts) == 2:
        return ParsedGitHubUrl(owner=owner, repo=repo, kind="repo", branch=None, path="")

    mode = parts[2].lower()
    if mode in ("tree", "blob") and len(parts) >= 4:
        branch = parts[3]
        subpath = "/".join(parts[4:]).strip("/")
        return ParsedGitHubUrl(owner=owner, repo=repo, kind=mode, branch=branch, path=subpath)

    return ParsedGitHubUrl(owner=owner, repo=repo, kind="repo", branch=None, path="")


def _should_skip_repo_path(path: str) -> bool:
    parts = [p for p in path.split("/") if p]
    if not parts:
        return True
    for segment in parts[:-1]:
        if segment.lower() in SKIP_DIRS:
            return True
    filename = parts[-1]
    if filename.lower() in SKIP_FILENAMES:
        return True
    if filename.endswith(".min.js") or filename.endswith(".min.css"):
        return True
    return not is_supported_code_filename(filename)


def _priority_key(path: str) -> tuple[int, int, str]:
    lower = path.lower()
    is_config_or_md = 1 if lower.endswith((".md", ".json", ".yaml", ".yml", ".toml", ".txt")) else 0
    is_test = 1 if ("test" in lower or "spec" in lower) else 0
    return (is_config_or_md, is_test, path)


def _github_headers(token: str = "") -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Studio-Reviewer-Code-Agent/1.0",
    }
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _handle_github_status(resp: httpx.Response, context: str) -> None:
    if resp.status_code == 404:
        raise GitHubFetchError(
            f"{context} not found on GitHub. Make sure the repository is public and the URL/branch is correct.",
            status_code=404,
        )
    if resp.status_code == 403:
        detail = "GitHub API rate limit reached or access denied."
        try:
            msg = str(resp.json().get("message", ""))
            if msg:
                detail = f"GitHub API error: {msg}"
        except Exception:
            pass
        raise GitHubFetchError(detail, status_code=403)
    if resp.status_code >= 400:
        raise GitHubFetchError(
            f"GitHub API returned HTTP {resp.status_code} while fetching {context}.",
            status_code=502,
        )


def fetch_github_code(
    url: str,
    *,
    branch_override: str | None = None,
    subpath_override: str | None = None,
    max_files: int = 15,
    max_file_bytes: int = 120_000,
    max_total_bytes: int = 500_000,
    token: str = "",
    timeout: float = 20.0,
) -> dict:
    """Fetch source code files from a public GitHub repo, folder, or single file URL."""
    parsed = parse_github_url(url)
    max_files = max(1, min(max_files, 25))
    headers = _github_headers(token)
    repo_slug = f"{parsed.owner}/{parsed.repo}"

    effective_branch = (branch_override or parsed.branch or "").strip() or None
    effective_path = (
        subpath_override.strip("/") if subpath_override is not None else parsed.path
    )

    try:
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            if not effective_branch:
                meta_resp = client.get(f"https://api.github.com/repos/{repo_slug}")
                _handle_github_status(meta_resp, f"Repository '{repo_slug}'")
                effective_branch = str(meta_resp.json().get("default_branch") or "main")

            # Single file (blob)
            if parsed.kind == "blob" and effective_path:
                file_resp = client.get(
                    f"https://api.github.com/repos/{repo_slug}/contents/{effective_path}",
                    params={"ref": effective_branch},
                )
                _handle_github_status(file_resp, f"File '{effective_path}'")
                payload = file_resp.json()
                if not isinstance(payload, dict) or payload.get("type") != "file":
                    raise GitHubFetchError("Target GitHub path is not a readable file.", status_code=400)
                raw_bytes = _decode_github_content_item(client, payload, max_file_bytes)
                text = decode_code_bytes(raw_bytes, max_bytes=max_file_bytes)
                lang = detect_language(effective_path, text)
                return {
                    "repo": repo_slug,
                    "branch": effective_branch,
                    "subpath": effective_path,
                    "total_matched": 1,
                    "skipped_count": 0,
                    "files": [
                        {
                            "filename": effective_path,
                            "content": text,
                            "language": lang,
                            "line_count": max(1, len(text.splitlines())),
                            "size_bytes": len(raw_bytes),
                        }
                    ],
                }

            # Repository or folder tree
            tree_resp = client.get(
                f"https://api.github.com/repos/{repo_slug}/git/trees/{effective_branch}",
                params={"recursive": "1"},
            )
            _handle_github_status(tree_resp, f"Branch '{effective_branch}' of '{repo_slug}'")
            tree_items = tree_resp.json().get("tree") or []

            prefix = f"{effective_path}/" if effective_path else ""
            candidates: list[dict] = []
            for item in tree_items:
                if item.get("type") != "blob":
                    continue
                path = str(item.get("path") or "")
                if not path:
                    continue
                if prefix and not path.startswith(prefix) and path != effective_path:
                    continue
                size = int(item.get("size") or 0)
                if size <= 0 or size > max_file_bytes:
                    continue
                if _should_skip_repo_path(path):
                    continue
                candidates.append({"path": path, "size": size})

            if not candidates:
                raise GitHubFetchError(
                    "No supported source code files were found in that GitHub repository or folder.",
                    status_code=404,
                )

            candidates.sort(key=lambda c: _priority_key(c["path"]))
            total_matched = len(candidates)

            fetched_files: list[dict] = []
            total_bytes = 0
            for item in candidates:
                if len(fetched_files) >= max_files:
                    break
                if total_bytes + item["size"] > max_total_bytes and fetched_files:
                    continue

                raw_url = f"https://raw.githubusercontent.com/{repo_slug}/{effective_branch}/{item['path']}"
                raw_resp = client.get(raw_url)
                if raw_resp.status_code != 200:
                    continue
                raw_bytes = raw_resp.content
                try:
                    text = decode_code_bytes(raw_bytes, max_bytes=max_file_bytes)
                except CodeExtractionError:
                    continue

                total_bytes += len(raw_bytes)
                fetched_files.append(
                    {
                        "filename": item["path"],
                        "content": text,
                        "language": detect_language(item["path"], text),
                        "line_count": max(1, len(text.splitlines())),
                        "size_bytes": len(raw_bytes),
                    }
                )

            if not fetched_files:
                raise GitHubFetchError(
                    "Could not download readable source code files from that GitHub repository.",
                    status_code=400,
                )

            return {
                "repo": repo_slug,
                "branch": effective_branch,
                "subpath": effective_path,
                "total_matched": total_matched,
                "skipped_count": max(0, total_matched - len(fetched_files)),
                "files": fetched_files,
            }
    except GitHubFetchError:
        raise
    except httpx.TimeoutException as exc:
        raise GitHubFetchError("Timed out while contacting GitHub. Please try again.", status_code=504) from exc
    except httpx.HTTPError as exc:
        raise GitHubFetchError("Network error while fetching from GitHub.", status_code=502) from exc


def _decode_github_content_item(client: httpx.Client, payload: dict, max_file_bytes: int) -> bytes:
    if payload.get("encoding") == "base64" and payload.get("content"):
        raw = base64.b64decode(payload["content"])
        if len(raw) > max_file_bytes:
            raise GitHubFetchError(
                f"File exceeds maximum allowed size of {max_file_bytes // 1024} KB.",
                status_code=400,
            )
        return raw
    download_url = payload.get("download_url")
    if download_url:
        raw_resp = client.get(download_url)
        if raw_resp.status_code == 200:
            return raw_resp.content
    raise GitHubFetchError("Unable to read file content from GitHub.", status_code=502)
