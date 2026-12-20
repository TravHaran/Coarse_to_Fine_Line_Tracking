"""Download pinned Git histories for the optional live evaluation."""

import argparse
import csv
import subprocess
from pathlib import Path
from .benchmark import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--project")
    args = parser.parse_args()
    with DATA.open(encoding="utf8") as file:
        heads = {r["project"]: r["head"] for r in csv.DictReader(file)}
    if args.project and args.project not in heads:
        parser.error("Unknown project")
    for row in DATA.with_name("snapshots.txt").read_text().splitlines():
        tag, slug, depth = row.split()
        if args.project and tag != args.project:
            continue
        dest = args.folder / tag
        if dest.exists():
            raise FileExistsError(f"Choose a new destination. {dest} already exists.")
        subprocess.run(["git", "init", "--bare", dest], check=True)
        options = [] if depth == "full" else ["--depth=" + depth]
        subprocess.run(
            [
                "git",
                "-C",
                dest,
                "fetch",
                "--no-tags",
                *options,
                f"https://github.com/{slug}.git",
                heads[tag],
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", dest, "update-ref", "refs/heads/snapshot", heads[tag]], check=True
        )


if __name__ == "__main__":
    main()
