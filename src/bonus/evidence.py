"""Shared lexical evidence. No filename, grammar or language dispatch."""

import re

LEX = re.compile(
    r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|//.*|\#.*|\w+|>=|<=|==|!=|\+\+|--|&&|\|\||\*\*|\S)"""
)


def sig(line):
    tokens = LEX.findall(line)
    if tokens and tokens[-1].startswith(("#", "//")):
        # A double slash can also denote division. Keep it when ambiguous.
        if (
            tokens[-1].startswith(("# ", "#\t"))
            or tokens[-1] == "#"
            or not line.split("//", 1)[0].strip()
            or line.split("//", 1)[0].rstrip().endswith((";", "}"))
        ):
            tokens.pop()
    return (line[: len(line) - len(line.lstrip())], *tokens) if tokens else ()
