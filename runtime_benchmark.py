from pathlib import Path
from time import perf_counter
from statistics import median
import csv, platform, subprocess
from src.main.coarse_to_fine import CoarseToFineEngine
from src.main.combined_benchmark import instructor_pairs
from src.main.dataset_loader import load_dataset
from src.main.line_judges import GitLineJudge
from src.main.normalize import normalize_file


class TimedEngine(CoarseToFineEngine):
    def __init__(self):
        super().__init__()
        self.line_seconds = self.token_seconds = 0.0
        self.token_called = False

    def collect_line_predictions(self, old, new):
        start = perf_counter()
        result = super().collect_line_predictions(old, new)
        self.line_seconds = perf_counter() - start
        return result

    def collect_token_predictions(self, old, new):
        self.token_called = True
        start = perf_counter()
        result = super().collect_token_predictions(old, new)
        self.token_seconds = perf_counter() - start
        return result


pairs = [
    (g, p, normalize_file(str(p.old_file)), normalize_file(str(p.new_file)))
    for g, ps in [
        ("Group", load_dataset("dataset/mappings")),
        ("Eclipse", [p for p, _ in instructor_pairs(Path("eval_dataset/eclipseTest"))]),
    ]
    for p in ps
]
# Warm up both paths once, then alternate method order on each repetition.
for g, p, old, new in pairs:
    CoarseToFineEngine().diff(old, new)
    GitLineJudge("myers").predict(old, new)
rows = []
for run in range(5):
    for g, p, old, new in pairs:

        def v11():
            eng = TimedEngine()
            start = perf_counter()
            mapping, _, _ = eng.diff(old, new)
            elapsed = perf_counter() - start
            return elapsed, eng.line_seconds, eng.token_seconds, eng.token_called, mapping

        def myers():
            judge = GitLineJudge("myers")
            start = perf_counter()
            mapping = judge.predict(old, new)
            return perf_counter() - start, mapping

        if run % 2 == 0:
            res = v11()
            base = myers()
        else:
            base = myers()
            res = v11()
        labels = [(a, b) for a, b in p.ground_truth if a > 0]
        corr = lambda mp: sum(mp.get(a, -1) == b for a, b in labels)
        rows.append(
            [
                run + 1,
                g,
                p.name,
                len(old),
                len(new),
                len(labels),
                corr(res[4]),
                corr(base[1]),
                res[0],
                res[1],
                res[2],
                res[3],
                base[0],
            ]
        )
    print("Completed", run + 1, flush=True)
with open("results/runtime_local.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "run",
            "dataset",
            "pair",
            "old_lines",
            "new_lines",
            "labels",
            "v11_correct",
            "myers_correct",
            "v11_seconds",
            "line_seconds",
            "token_seconds",
            "token_called",
            "myers_seconds",
        ]
    )
    w.writerows(rows)
for g in ["Group", "Eclipse", "Combined"]:
    rr = [r for r in rows if g == "Combined" or r[1] == g]
    first = [r for r in rr if r[0] == 1]
    totals = lambda idx: [sum(r[idx] for r in rr if r[0] == k) for k in range(1, 6)]
    print(
        g,
        "pairs",
        len(first),
        "old/new",
        sum(r[3] for r in first),
        sum(r[4] for r in first),
        "correct",
        sum(r[6] for r in first),
        sum(r[7] for r in first),
        "tokens",
        sum(r[11] for r in first),
    )
    for idx in [8, 9, 10, 12]:
        print(
            {8: "V11", 9: "Line", 10: "Token", 12: "Myers"}[idx],
            "median",
            median(totals(idx)),
            "range",
            min(totals(idx)),
            max(totals(idx)),
        )
    medpairs = [(median([r[8] for r in rr if r[2] == p[2]]), p[2], p[3], p[4]) for p in first]
    print("median per pair", median(r[0] for r in medpairs), "slowest", max(medpairs))
