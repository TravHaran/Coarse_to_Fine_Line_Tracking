# Comp 3110 Project: Coarse-to-Fine Line Tracker
Source Code Line Tracking Across File Versions

A Language-Independent Approach for Tracking Source Code Lines.
Given two UTF-8 files, the tracker prints the new line number for every original line.
Numbering starts at 1. A result of `-1` means no match was found. A line may have
been deleted, or the available evidence may have been insufficient.

For further details refer to project report: [ProjectReport.pdf](https://github.com/user-attachments/files/36626506/ProjectReport.pdf)



## Run the tracker

Use Python 3.10 or newer and Git on your PATH. The default tracker only needs
the Python standard library. Run these commands from the repository root.

```sh
python3 main.py dataset/original/counter_v1.java dataset/modified/counter_v2.java
```

Replace the paths with your own files, original first. Add `--verbose` for
unmatched lines and timing. In the Counter example the method moves and the
increment changes from `count++` to `count += 1`. These are three rows of the output.

```text
Old file line    New file line
6                10
7                11
8                12
```

Both `python3 main.py` and `python3 -m src.main.main` run **coarse-to-fine (V11)**.
No model, training step or third-party Python package is required.

## How it works

Start with [CoarseToFineEngine.diff](src/main/coarse_to_fine.py). Each pass
returns additional matches. Later passes use the accepted pairs as anchors.

1. Normalize each line while preserving line numbers and quoted literals.
   Compare lines with Git's Myers, Minimal, Patience and Histogram modes.
2. [Accept unambiguous matches](src/main/matching/candidates.py) and search
   for unique lines that moved. If anything remains unresolved, run the
   four modes on the full token sequences and refine only unresolved lines.
3. [Compare neighbors](src/main/matching/context.py) for repeated text.
   Four votes and four abstentions can resolve a line. A 4–4 tie needs
   [character and token similarity](src/main/matching/similarity.py).
   Project nearby anchors onto edited lines, then check duplicates again.
4. [Recover blocks and joined lines](src/main/matching/blocks.py). A target
   may be shared only when consecutive source lines reproduce its tokens
   exactly. Validate the final assignments and report unmatched lines.

For a Python caller, normalize each file and pass the lists to
`CoarseToFineEngine().diff(old_lines, new_lines)`. The result contains
the mapping dictionary, unmatched old lines and unmatched new lines.
Use `mapping.get(old_line, -1)` to reproduce the displayed convention.

## Reproduce the evaluation

```sh
python3 -m src.main.combined_benchmark --detailed
python3 -m src.main.combined_benchmark --csv results/my_run.csv
```

Choose an unused CSV filename. The benchmark scores each annotated original
line once, including expected deletions. It ignores new-only lines. The XML
labels are read separately from the source files.

| Dataset | Pairs | Correct | Incorrect | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| [Group](dataset/mappings) | 5 | 75/77 | 2 | 97.40% |
| [Eclipse](eval_dataset/eclipseTest) | 28 | 269/298 | 29 | 90.27% |
| Eclipse checked subset | 27 | 257/286 | 29 | 89.86% |
| Group + all Eclipse | 33 | 344/375 | 31 | 91.73% |

The checked subset excludes DoubleCache and is already included in Eclipse.
We used these examples during development. Repeated braces, changes to case
or indentation and extensive rewrites can still lead to incorrect mappings.

To repeat the timing comparison between Myers and V11, run
`python3 runtime_benchmark.py`. It reports median times over five runs
after a warm-up. Times vary by machine.

## Identification of Bug-Introducing Changes

Given a fix and a file, the [bonus tool](src/bonus) predicts which earlier
commit introduced the bug. It uses the same Python and Git setup as V11.

### Run the bonus tool

This example downloads the pinned rdma-core history into a new folder.
Run the fetch command once.

```sh
python3 -m src.bonus.fetch ../histories --project rdma-core
python3 -m src.bonus ../histories/rdma-core 5698909d340f2418d1774280b33ed86af70e7714 libibverbs/cmd_srq.c
```

Expected output:

```text
9a09dd8fa5a23e8e97a4219f452331c33b181f76
```

For your own example, supply a local Git repository, a non-merge fixing
commit and the repository-relative path of a file modified by that commit.

### How region voting works

1. [Trace the lines](src/bonus/history.py). V11 compares the fix with its parent,
   then follows modified and deleted lines back through up to 100 file revisions.
   The first change or lost match on each trace identifies a candidate commit.
2. [Vote by region](src/bonus/voting.py). Consecutive affected lines form one
   region. A five-line edit gets the same influence as a separate one-line edit.
   Each region votes for the commit supported by the most lines and abstains on
   a tie. The commit with the most region votes wins.
3. If there is no clear winner, count individual lines and include neighbors
   up to six lines away, halving their weight at each step. This also helps
   when a fix only adds lines. An unresolved vote returns `No unique candidate`.

### Reproduce the bonus evaluation

To score the [saved predictions](results/bug_fixes.csv) without downloading
any repositories, run:

```sh
python3 -m src.bonus.benchmark
```

| Method | Fixes | Correct | Incorrect | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Git blame | 520 | 280 | 240 | 53.85% |
| V11 region voting | 520 | 318 | 202 | 61.15% |

We compared each prediction with the commit the developer cited in the
`Fixes:` trailer. The baseline selects the most common Git blame commit on
directly affected lines. Unresolved predictions count as errors. Both methods
can miss a cause in a different file.

To regenerate predictions for the example repository, run:

```sh
python3 -m src.bonus.benchmark --repos ../histories --project rdma-core
```

For all 13 repositories, use a separate empty folder. The [pinned histories](results/snapshots.txt)
require several GB. The benchmark reports any differences from the saved predictions.

```sh
python3 -m src.bonus.fetch ../all-histories
python3 -m src.bonus.benchmark --repos ../all-histories --jobs 4
```

## Tests and diagnostics

Run all regression tests:

```sh
python3 -m unittest discover -s tests -v
```

To inspect individual line and token judge votes for mismatches in the group
dataset:

```sh
python3 -m src.main.coarse_to_fine_benchmark
```

The [results folder](results) contains the V9, V10 and V11 evaluation records.
V11 is the submitted implementation; earlier experiments are available in Git
history rather than maintained as separate runtime strategies.

## References

- [Git diff documentation](https://git-scm.com/docs/git-diff): Myers, Minimal,
  Patience and Histogram are existing algorithms provided by Git.
- [Python difflib documentation](https://docs.python.org/3/library/difflib.html):
  Character and token sequence similarity.
- H. Hu and M. Pradel, [CodeMapper: A Language-Agnostic Approach to Mapping
  Code Regions Across Commits](https://arxiv.org/abs/2511.05205):
  inspiration for using several diff modes, movement recovery and similarity.
  The confidence gate and staged recovery rules are our own implementation.
- Y. Lyu et al., [Evaluating SZZ Implementations: An Empirical Study on the Linux Kernel](https://arxiv.org/abs/2308.05060):
  background on tracing bug fixes through Git history.
