import re


def normalize_file(file_path: str) -> list[str]:
    """normalizes every line in a source-code file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return [normalize_line(line) for line in file]


def normalize_line(line: str) -> str:
    """normalize a line for comparison."""

    literals = []

    def save_literal(match):
        literals.append(match.group(0))
        return f"LITERALPLACEHOLDER{len(literals) - 1}"

    # protects string literals and character literals
    line = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', save_literal, line)

    # normalizes whitespaces and uppercase characters
    line = re.sub(r"\s+", " ", line).strip().lower()

    # restore original literals
    for i, literal in enumerate(literals):
        line = line.replace(f"literalplaceholder{i}", literal)

    return line
