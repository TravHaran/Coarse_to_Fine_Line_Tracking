"""Run the existing line tracker directly on two public GitHub file URLs.

Example::

    python -m src.main.github_demo \
        https://github.com/owner/repo/blob/main/old.py \
        https://github.com/owner/repo/blob/main/new.py

Use commit-pinned URLs for reproducible demonstrations. This module only
retrieves the two files; all mappings come from the repository's existing
majority or ML ensemble implementation.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .ensemble import EnsembleDiffEngine
from .ml_supervisor import MLReliabilitySupervisor
from .model_store import ModelCompatibilityError, load_reliability_bundle
from .movement import detect_moved_lines
from .normalize import normalize_line

MAX_BYTES = 120_000
MAX_LINES = 400
MAX_LINE_CHARS = 1_500
_ALLOWED_HOSTS = {"github.com", "raw.githubusercontent.com"}
_COMPONENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "reliability.joblib"


class GitHubDemoError(ValueError):
    """Invalid GitHub source link or a failed/unsafe file download."""


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def github_raw_url(url: str) -> str:
    """Validate supported GitHub file links and return a raw content URL.

    Supported forms are HTTPS ``github.com/owner/repo/blob/ref/path`` links
    and direct ``raw.githubusercontent.com/owner/repo/ref/path`` links. Refs
    containing slashes should be supplied as commit-pinned links instead.
    """
    if not isinstance(url, str) or not url.strip():
        raise GitHubDemoError("Enter a public GitHub source-file URL.")
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError as error:
        raise GitHubDemoError("Invalid GitHub URL.") from error

    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host not in _ALLOWED_HOSTS:
        raise GitHubDemoError(
            "Use an HTTPS github.com blob URL or raw.githubusercontent.com file URL."
        )
    if parsed.username is not None or parsed.password is not None or port not in (None, 443):
        raise GitHubDemoError("Credentials and non-HTTPS ports are not allowed in GitHub URLs.")
    if parsed.query:
        raise GitHubDemoError("Remove URL query parameters and use a direct file URL.")

    parts = [_decode_path_component(part) for part in parsed.path.strip("/").split("/")]
    if host == "github.com":
        if len(parts) < 5 or parts[2] != "blob":
            raise GitHubDemoError("Use a GitHub file link in the form /owner/repo/blob/ref/path.")
        owner, repository, revision = parts[0], parts[1], parts[3]
        file_parts = parts[4:]
    else:
        if len(parts) < 4:
            raise GitHubDemoError("Use a raw file link in the form /owner/repo/ref/path.")
        owner, repository, revision = parts[:3]
        file_parts = parts[3:]

    if not _COMPONENT_RE.fullmatch(owner) or not _COMPONENT_RE.fullmatch(repository):
        raise GitHubDemoError("Invalid GitHub owner or repository name.")
    if not _COMPONENT_RE.fullmatch(revision):
        raise GitHubDemoError("Use a commit SHA or a ref without slashes in this demo.")
    if not file_parts:
        raise GitHubDemoError("The URL must point to a source file, not a folder.")

    encoded_path = "/".join(
        quote(part, safe="") for part in (owner, repository, revision, *file_parts)
    )
    return f"https://raw.githubusercontent.com/{encoded_path}"


def _decode_path_component(component: str) -> str:
    try:
        decoded = unquote(component, errors="strict")
    except (UnicodeDecodeError, ValueError) as error:
        raise GitHubDemoError("The GitHub URL contains invalid encoded path data.") from error
    if (
        not decoded
        or decoded in {".", ".."}
        or "/" in decoded
        or "\\" in decoded
        or any(ord(char) < 32 or ord(char) == 127 for char in decoded)
    ):
        raise GitHubDemoError("The GitHub URL contains an invalid path component.")
    return decoded


def fetch_github_file(
    url: str,
    timeout_seconds: float = 12.0,
    max_bytes: int = MAX_BYTES,
    max_lines: int = MAX_LINES,
    max_line_chars: int = MAX_LINE_CHARS,
) -> list[str]:
    """Fetch one public UTF-8 text file with size and line-count limits."""
    raw_url = github_raw_url(url)
    request = Request(
        raw_url,
        headers={
            "User-Agent": "COMP-3110-GitHub-Line-Demo/1.0",
            "Accept": "text/plain, */*",
        },
    )
    try:
        opener = build_opener(_RejectRedirects())
        with opener.open(request, timeout=timeout_seconds) as response:
            data = response.read(max_bytes + 1)
    except HTTPError as error:
        if 300 <= error.code < 400:
            raise GitHubDemoError(
                "GitHub redirected the link; use a direct public file URL."
            ) from error
        raise GitHubDemoError(
            f"GitHub returned HTTP {error.code}. Confirm the file is public and the revision/path exists."
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise GitHubDemoError(
            "Could not reach GitHub. Check the URL and your network connection."
        ) from error

    if len(data) > max_bytes:
        raise GitHubDemoError(f"File exceeds the {max_bytes:,}-byte demo limit.")
    if b"\x00" in data:
        raise GitHubDemoError("Binary files are not supported.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise GitHubDemoError("Only UTF-8 source files are supported.") from error
    lines = text.splitlines()
    if len(lines) > max_lines:
        raise GitHubDemoError(f"File exceeds the {max_lines}-line demo limit.")
    if any(len(line) > max_line_chars for line in lines):
        raise GitHubDemoError(f"A line exceeds the {max_line_chars:,}-character demo limit.")
    return lines


def compare_lines(
    old_lines: list[str],
    new_lines: list[str],
    strategy: str = "ml",
    model_bundle: Mapping[str, Any] | None = None,
) -> dict[int, int]:
    """Run the repository's existing predictor and return 1-based mappings."""
    normalized_old = [normalize_line(line) for line in old_lines]
    normalized_new = [normalize_line(line) for line in new_lines]
    if strategy == "majority":
        return (
            EnsembleDiffEngine(movement_detector=detect_moved_lines)
            .analyze(
                normalized_old,
                normalized_new,
            )
            .voting.mapping
        )
    if strategy != "ml":
        raise ValueError("Strategy must be 'ml' or 'majority'.")
    if model_bundle is None:
        model_bundle = load_reliability_bundle(DEFAULT_MODEL, trusted=True)
    return (
        MLReliabilitySupervisor(model_bundle, use_movement=True)
        .analyze(
            normalized_old,
            normalized_new,
        )
        .voting.mapping
    )


def format_mapping(old_lines: list[str], mapping: Mapping[int, int]) -> str:
    """Format the public one-based mapping table; -1 means unresolved."""
    rows = ["Old file line    New file line"]
    rows.extend(
        f"{old_line:<17}{mapping.get(old_line, -1)}" for old_line in range(1, len(old_lines) + 1)
    )
    return "\n".join(rows)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two public GitHub source files using the COMP-3110 line tracker"
    )
    parser.add_argument("original_url", help="GitHub blob or raw URL for the original file")
    parser.add_argument("modified_url", help="GitHub blob or raw URL for the modified file")
    parser.add_argument(
        "--strategy",
        choices=("ml", "majority"),
        default="ml",
        help="mapping strategy (default: trained ML adaptive voting)",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="trusted local ML model path"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        old_lines = fetch_github_file(args.original_url)
        new_lines = fetch_github_file(args.modified_url)
        bundle = (
            load_reliability_bundle(args.model, trusted=True) if args.strategy == "ml" else None
        )
        started = perf_counter()
        mapping = compare_lines(old_lines, new_lines, args.strategy, bundle)
        elapsed_ms = (perf_counter() - started) * 1000
    except (
        GitHubDemoError,
        FileNotFoundError,
        ModelCompatibilityError,
        ValueError,
        RuntimeError,
    ) as error:
        print(f"Unable to map GitHub files: {error}", file=sys.stderr)
        return 2

    print(format_mapping(old_lines, mapping))
    accepted_count = sum(new_line > 0 for new_line in mapping.values())
    coverage = accepted_count / len(old_lines) if old_lines else 1.0
    print(
        f"\nCompared {len(old_lines)} original lines; accepted {accepted_count} mappings "
        f"({coverage:.1%} coverage) with strategy={args.strategy}; engine time={elapsed_ms:.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
