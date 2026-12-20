"""Shared lexical rules for token votes and line consolidations."""

import re

from .normalize import normalize_line

# Longest common operators are matched before their one-character prefixes.
_TOKEN_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*"
    r"|(?:\d+(?:\.\d+)?)"
    r"|(?:>>=|<<=|\*\*=|//=|\.\.\.|->|::|==|!=|<=|>=|&&|\|\||\+\+|--|"
    r"\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|\*\*)"
    r"|[^\s]"
)


def tokenize_line(line: str) -> list[str]:
    """Normalize and tokenize a source line without language-specific parsing."""
    return _TOKEN_PATTERN.findall(normalize_line(line))


def tokenize_lines(lines: list[str]) -> list[tuple[str, int]]:
    """Return ``(token, one-based source line)`` pairs in source order."""
    tokens: list[tuple[str, int]] = []
    for line_number, line in enumerate(lines, start=1):
        tokens.extend((token, line_number) for token in tokenize_line(line))
    return tokens
