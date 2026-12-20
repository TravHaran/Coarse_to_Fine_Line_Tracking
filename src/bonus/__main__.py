"""Find the likely origin of a bug from a fix and its file path."""

import argparse
import subprocess
from .history import extract
from .voting import vote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Local Git repository")
    parser.add_argument("fix", help="Non-merge fixing commit")
    parser.add_argument("path", help="File modified by the fix, relative to the repository root")
    args = parser.parse_args()
    try:
        evidence = extract(args.repo, args.fix, args.path)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(vote(evidence) or "No unique candidate")


if __name__ == "__main__":
    main()
