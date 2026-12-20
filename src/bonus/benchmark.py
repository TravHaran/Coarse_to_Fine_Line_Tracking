"""Score saved predictions or regenerate them from local repositories."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .history import extract
from .voting import pick, vote

DATA = Path(__file__).resolve().parents[2] / "results" / "bug_fixes.csv"


def predict(args):
    repo, fix, path = args
    evidence = extract(repo, fix, path, baseline=True)
    return vote(evidence) or "", pick(evidence["blame"]) or ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", type=Path, help="Folder containing one local clone per project")
    parser.add_argument("--project", help="Restrict to one project")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with DATA.open(encoding="utf8") as file:
        rows = [r for r in csv.DictReader(file) if not args.project or r["project"] == args.project]
    if not rows or args.jobs < 1:
        parser.error("Select a valid project and positive worker count")
    if args.repos:
        jobs = [(args.repos / r["project"], r["fix"], r["path"]) for r in rows]
        with ProcessPoolExecutor(args.jobs) as workers:
            for r, (region, blame) in zip(rows, workers.map(predict, jobs)):
                if (region, blame) != (r["region"], r["blame"]):
                    print("Changed prediction", r["project"], r["fix"], region, blame, flush=True)
                r.update(region=region, blame=blame)
    print("Live Git history" if args.repos else "Saved predictions")
    for method in ("region", "blame"):
        correct = sum(r[method] == r["truth"] for r in rows)
        print(f"{method}: {correct}/{len(rows)} ({correct / len(rows):.2%})")


if __name__ == "__main__":
    main()
