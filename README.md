# Comp 3110 Project: Coarse-to-Fine Line Tracker
Source Code Line Tracking Across File Versions

A Language-Independent Approach for Tracking Source Code Lines.
Given two UTF-8 files, the tracker prints the new line number for every original line.
Numbering starts at 1. A result of `-1` means no match was found. A line may have
been deleted, or the available evidence may have been insufficient.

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

## How V11 works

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
