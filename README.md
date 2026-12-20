# Tracking lines across file versions

V11 matches lines between two versions of a file. The bonus tool uses those matches to trace a bug fix back to a likely introducing commit.

Use **Python 3.10+ and Git**. Run commands from the repository root. No packages or training data are required.

## Compare files

```sh
python3 main.py dataset/original/counter_v1.java dataset/modified/counter_v2.java
```

Replace the two paths with your files, original first. Line numbers start at 1.
The example maps old line 7 (`count++`) to new line 11 (`count += 1`).
A result of `-1` means the line was deleted or V11 could not establish a match.

## Reproduce the line-tracking results

```sh
python3 -m src.main.combined_benchmark --detailed
```

| Dataset | Pairs | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|
| Group | 5 | 75/77 | 2 | 97.40% |
| Eclipse | 28 | 269/298 | 29 | 90.27% |
| Combined | 33 | 344/375 | 31 | 91.73% |

Each annotated original line counts once, including deletions.
The Eclipse checked subset is already included. For the timing comparison, run
`python3 runtime_benchmark.py`. It warms up both methods and reports median times over five runs. Times vary by machine. Run tests with `python3 -m unittest discover -s tests`.

## Trace a bug fix

Supply a local repository, a non-merge fixing commit and the modified file's repository-relative path.
This example downloads one Git history into a new folder.

```sh
python3 -m src.bonus.fetch ../histories --project rdma-core
python3 -m src.bonus ../histories/rdma-core 5698909d340f2418d1774280b33ed86af70e7714 libibverbs/cmd_srq.c
```

Expected commit → `9a09dd8fa5a23e8e97a4219f452331c33b181f76`.

V11 follows modified and deleted lines back through up to 100 file revisions.
Consecutive affected lines vote as a group. If the vote has no clear winner,
nearby lines contribute less weight with increasing distance. A remaining tie
or lack of evidence produces `No unique candidate`. The method can miss causes in other files.

## Reproduce the bug-tracing results

```sh
python3 -m src.bonus.benchmark
```

This scores [saved predictions](results/bug_fixes.csv) against developer references for 520 fixes in 13 repositories.
Region voting matched **318/520 (61.15%)** and Git blame matched **280/520 (53.85%)**.
The baseline takes the most common blame commit on directly affected lines. Ties and missing predictions count as errors.

To regenerate predictions from Git, use a separate empty folder. This downloads several GB and can take a while.
The [snapshot list](results/snapshots.txt) records each GitHub project and history depth. An incomplete history or a different Git version may affect results.

```sh
python3 -m src.bonus.fetch ../all-histories
python3 -m src.bonus.benchmark --repos ../all-histories --jobs 4
```

For just the example repository, run `python3 -m src.bonus.benchmark --repos ../histories --project rdma-core`.

## Sources

V11 combines [Git diff](https://git-scm.com/docs/git-diff) modes with [difflib](https://docs.python.org/3/library/difflib.html) similarity and our own matching rules. [CodeMapper](https://arxiv.org/abs/2511.05205) inspired the multiple comparisons. The bonus builds on [SZZ-style history tracing](https://arxiv.org/abs/2308.05060).
