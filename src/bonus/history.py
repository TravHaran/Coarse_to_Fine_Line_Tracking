"""A fix plus a path are the only inputs to candidate extraction."""

import subprocess
from collections import Counter, defaultdict

from src.main.coarse_to_fine import CoarseToFineEngine
from src.main.normalize import normalize_line
from .evidence import sig


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, encoding="utf8")


def extract(repo, fix, path, baseline=False):
    fix = git(repo, "rev-parse", "--verify", "--end-of-options", fix + "^{commit}").strip()
    if len(git(repo, "rev-list", "--parents", "-1", fix).split()) != 2:
        raise ValueError("Use a non-merge fix with a parent")
    hist = git(repo, "rev-list", "--max-count=102", fix, "--", ":(literal)" + path).splitlines()
    if len(hist) < 2 or hist[0] != fix:
        raise ValueError("Expected fix to existing file")
    engine = CoarseToFineEngine()

    def read(r):
        return git(repo, "show", r + ":" + path).splitlines()

    def align(a, b):
        return engine.diff(list(map(normalize_line, a)), list(map(normalize_line, b)))[0]

    old, new = read(hist[1]), read(fix)
    m = align(old, new)

    def real(s):
        return any(any(ch.isalnum() for ch in t) for t in sig(s))

    seeds = {
        i for i, s in enumerate(old, 1) if real(s) and (i not in m or sig(s) != sig(new[m[i] - 1]))
    }
    # Fixed-file insertions and modifications define the neighborhood.
    inv = {j: i for i, j in m.items()}
    edits = {j for j, s in enumerate(new, 1) if real(s) and (j not in inv or inv[j] in seeds)}
    near = {}
    for i, s in enumerate(old, 1):
        if i in seeds or not real(s):
            continue
        dist = min([abs(i - k) for k in seeds] + [abs(m[i] - k) for k in edits if i in m] + [7])
        if dist <= 6:
            near[i] = dist
    blame = Counter()
    if seeds and baseline:
        for row in git(repo, "blame", "--porcelain", fix + "^", "--", path).splitlines():
            w = row.split()
            if (
                not row.startswith("\t")
                and len(w) in (3, 4)
                and len(w[0]) == 40
                and w[2].isdigit()
                and int(w[2]) in seeds
            ):
                blame[w[0]] += 1
    active = {i: i for i in seeds | near.keys()}
    candidates = {}
    for depth, r in enumerate(hist[1:101], 1):
        if not active:
            break
        if depth + 1 == len(hist):
            if not git(repo, "log", "-1", "--format=%P", r).strip():
                break
            prev = []
        else:
            try:
                prev = read(hist[depth + 1])
            except subprocess.CalledProcessError:
                break
        back = defaultdict(list)
        if prev:
            for a, b in align(prev, old).items():
                back[b].append(a)
        hits = []
        for i, j in list(active.items()):
            if len(back[j]) > 1:
                del active[i]
                continue
            a = back[j][0] if back[j] else None
            if a and sig(prev[a - 1]) == sig(old[j - 1]):
                active[i] = a
                continue
            hits.append([i, near.get(i, 0), int(a is None)])
            del active[i]
        if hits:
            candidates[r] = dict(depth=depth, hits=hits)
        old = prev
    return dict(
        fix=fix,
        path=path,
        seeds=sorted(seeds),
        near=near,
        blame=blame,
        candidates=candidates,
        history=hist[1:101],
    )
