"""Run the course project's coarse-to-fine line tracker from the repository root."""

from src.main.main import main

if __name__ == "__main__":
    raise SystemExit(main(default_strategy="coarse-to-fine"))
