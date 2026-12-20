# Majority voting and ML experiments

Run commands from the repository root. For V11, see the [main README](../README.md).

## Ensemble architecture

The prototype has eight judges: four Git diff algorithms at line granularity
and the same four at token granularity. Each judge proposes correspondences;
the voting module accepts a candidate only when it receives a strict majority
(five of eight by default). Judges can abstain. A line with no accepted winner
remains unresolved. Four-judge line-only or token-only ensembles use three
votes as their default threshold.

| Layer | Module | Responsibility |
| --- | --- | --- |
| Normalization | `src/main/normalize.py` | Existing line normalization; retained unchanged. |
| Git integration | `src/main/git_diff.py` | Runs Git no-index diff in a controlled environment and parses unified hunk ranges. |
| Line judges | `src/main/line_judges.py` | Myers, Minimal, Patience and Histogram exact matches plus conservative replacement pairing. |
| Token judges | `src/main/token_judges.py` | Regex tokenization, Git token diffing and token-to-source-line projection. |
| Voting | `src/main/voting.py` | Candidate counts, threshold, confidence, abstention and conflict decisions. |
| Orchestration | `src/main/ensemble.py` | Composes a configurable judge set and returns accepted mappings. |
| Movement | `src/main/movement.py` | Optional order-independent exact matching for moved lines and blocks. |
| Baseline | `src/main/baseline_diff.py` | Python `difflib.SequenceMatcher` reference engine. |
| Dataset/evaluation | `src/main/dataset_loader.py`, `src/main/evaluation.py` | Reads XML labels and scores predictions separately from algorithms. |
| Benchmark | `src/main/comparison.py` | Compares all 13 requested engine variants and saves the report. |

### Git diff algorithms and parser

Git is called through `subprocess` with `--no-index`, `--no-color`,
`--no-ext-diff`, `--no-textconv`, `--unified=0`, and an explicit algorithm.
Git return code 0 means no differences, 1 means differences were found, and
other codes are errors. System/global Git configuration, pager use, and
interactive prompts are disabled. Files are written into an automatically
cleaned temporary directory; originals are read-only.

The shared unified-diff parser interprets hunk coordinates, including
zero-length insertion/deletion ranges and no-trailing-newline markers. It
recovers exact equal runs between hunks and reports changed regions. Myers,
Minimal, Patience and Histogram are the algorithms provided by Git; see the
[Git diff documentation](https://git-scm.com/docs/git-diff).

### Line-level judges

Each line judge normalizes input through the existing `normalize_line` and
calls the selected Git algorithm. Exact lines outside changed hunks are mapped
directly. Inside replacement regions, a character-sequence similarity score is
used; only unique mutual-best candidates above a conservative threshold are
paired. The judges do not force every deletion to an addition. Repeated or weak
similarities may be left unresolved.

### Token-level judges

The tokenizer preserves identifiers, numbers, punctuation, and multi-character
operators as tokens. Each token keeps its one-based source line number. Git
compares flattened one-token-per-line streams, then matching token positions
are projected back to source lines. Candidate scores divide matched-token
counts by the geometric mean of the two line token counts, so long lines do
not win merely by containing more tokens. Candidates require sufficient
overlap and a unique mutual-best score.

This is our implementation of token-level diffing and source-line projection;
it is **not** a direct reproduction of CodeMapper's word-level processing.

### Movement and vote decisions

Movement recovery can be enabled or disabled. It first recovers exact content
unique on both unmatched sides. Repeated content is considered only when
surrounding context yields a unique mutual-best match; ambiguous duplicate
lines stay unresolved. The same movement postprocessor can run after each
judge, so the resulting eight votes are **not statistically independent**.

For each old line, the vote report records every judge's proposal/abstention,
candidate counts, winner, confidence (`winning votes / all judges`), and status.
Candidate ties are not broken by line position. Accepted results are one-to-one.
At experimental thresholds below strict majority, collisions between old
lines are resolved deterministically by vote support, confidence, then old
line number. No neural network, global weighted optimization, or Hungarian
algorithm is used.

## Run the majority baseline

From the repository root:

```sh
python3 -m src.main.main dataset/original/calculator_v1.java dataset/modified/calculator_v2.java
```

To compare two public GitHub source files directly and print the one-based line
mapping table, run:

```sh
python3 -m src.main.github_demo https://github.com/owner/repo/blob/main/path/old.py https://github.com/owner/repo/blob/main/path/new.py
```

The GitHub demo defaults to the trained ML strategy. Add `--strategy majority`
to use the existing voting baseline, or use `--model models/reliability.joblib`
to specify a trusted local model. HTTPS GitHub blob links and direct raw-content
links are accepted. Use a commit-pinned URL for reproducible results. This
local demo supports public UTF-8 files up to 120 KB, 400 lines, and 1,500
characters per line; it does not fetch private repositories.

The default output is an old-line-to-new-line table. Unresolved old lines show
`-1`. Add `--verbose` for per-judge predictions, candidate vote counts,
confidence, decision status, final table, and elapsed time. Movement detection
is enabled for the CLI by default; pass `--no-movement` to disable it. The
`--threshold N` option changes the required vote count for experiments.

## Tests and benchmarks

Run all unit tests with:

```sh
python3 -m unittest discover -s tests -v
```

Run the SequenceMatcher baseline evaluation with:

```sh
python3 -m src.main.benchmark
python3 -m src.main.benchmark --mode standalone --detailed
```

Run the comparative benchmark with three timing repetitions (default), across
all XML pairs, and save a Markdown report:

```sh
python3 -m src.main.comparison --repeats 3 --output results/ensemble_benchmark.md
```

The comparison includes: Python difflib; four individual line judges; four
individual token judges; four-judge line and token ensembles; the full eight-
judge ensemble; and the full ensemble with movement. Runtimes are medians of
the total per-dataset engine-call time over repeated runs. Git subprocess and
temporary-file overhead are included; dataset file loading and the evaluator's
input normalization are outside the timed interval. The CLI's elapsed time
includes its own input reading and normalization.

## Historical majority benchmark results

The committed run evaluated all five current dataset pairs, containing 77
annotation rows (72 positive old-to-new correspondences; the other five rows
are explicit deletions). Ground truth is loaded only by evaluation and never
passed to an engine. The report below reflects three timing repetitions on the
development machine; accuracy values are deterministic for the current inputs,
while timings are machine-specific.

| Engine | Correct | Incorrect | Missing | Accuracy / Coverage | Precision | Median ms | Accepted | Unresolved old |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python difflib baseline | 43 | 6 | 29 | 59.72% | 87.76% | 0.370 | 49 | 28 |
| Myers-Line | 57 | 4 | 15 | 79.17% | 93.44% | 50.237 | 61 | 16 |
| Minimal-Line | 57 | 4 | 15 | 79.17% | 93.44% | 49.972 | 61 | 16 |
| Patience-Line | 55 | 3 | 17 | 76.39% | 94.83% | 50.429 | 58 | 19 |
| Histogram-Line | 55 | 3 | 17 | 76.39% | 94.83% | 48.748 | 58 | 19 |
| Myers-Token | 47 | 22 | 25 | 65.28% | 68.12% | 48.949 | 69 | 8 |
| Minimal-Token | 47 | 22 | 25 | 65.28% | 68.12% | 46.864 | 69 | 8 |
| Patience-Token | 56 | 7 | 16 | 77.78% | 88.89% | 47.776 | 63 | 14 |
| Histogram-Token | 56 | 7 | 16 | 77.78% | 88.89% | 48.990 | 63 | 14 |
| Four-judge line ensemble | 54 | 2 | 18 | 75.00% | 96.43% | 209.623 | 56 | 21 |
| Four-judge token ensemble | 47 | 7 | 25 | 65.28% | 87.04% | 197.387 | 54 | 23 |
| Full eight-judge ensemble | 51 | 3 | 21 | 70.83% | 94.44% | 430.016 | 54 | 23 |
| Full ensemble + movement | 60 | 3 | 12 | **83.33%** | 95.24% | 417.315 | 63 | 14 |

The full ensemble without movement performed worse than the line-only judges on
this small corpus. Token judges also had more false positives with Myers and
Minimal, often due to repeated punctuation/brace tokens aligning across
reordered methods. Movement recovery improved the full ensemble's measured
coverage and accuracy here, but the result is preliminary and not evidence of
general superiority. All incorrect mapping details are in
[results/ensemble_benchmark.md](../results/ensemble_benchmark.md).

## Baseline and extensibility

`src/main/baseline_diff.py` uses Python's `SequenceMatcher(autojunk=False)` for
ordered exact blocks; it does not independently detect moves or changed-line
correspondence. Its measured partial accuracy was 59.72% with 87.76% precision
on this dataset. `src/main/diff_engine.py` defines the shared engine result
contract. Benchmark
evaluation accepts interchangeable engines without passing them ground truth.

## Limitations and assumptions

- The dataset has only five small pairs and no `oldLine="-1"` insertion
	annotations. Evaluation coverage only measures positive old-to-new labels;
	standalone baseline mode temporarily treats unresolved lines as `-1`.
- The current XML labels contain moved, repeated, and modified lines, but may
	encode different intended correspondences for repeated braces or reordered
	code. A semantically plausible mapping can therefore be scored as incorrect.
- The existing normalizer lowercases and collapses whitespace outside literal
	handling. It is language-independent but can erase meaningful
	case/formatting distinctions. It is not a parser.
- A regex tokenizer is intentionally simple; string literal tokenization,
	Unicode identifiers, language-specific numeric forms, and comments are not
	parsed semantically.
- Similarity thresholds are conservative prototype defaults, not tuned to
	maximize these five examples. Token judges and Git implementations are
	correlated, and the shared movement pass further reduces independence.
- Git must be installed and available on `PATH`. Git-backed approaches are
	much slower than in-process `difflib` on tiny files because each judge starts
	subprocesses.
- Unmatched new lines are not printed as rows in the old-to-new CLI table; use
	verbose mode to see unclaimed new line numbers.

## References

- Hu, H. and Pradel, M., “CodeMapper: A Language-Agnostic Approach to Mapping
	Code Regions Across Commits,” [arXiv:2511.05205](https://arxiv.org/abs/2511.05205).
	The paper's code-mapping problem and diff/movement/similarity stages inspired
	this prototype. Our line/token judges and majority voting are a different
	implementation; this is not a direct reproduction or a claim of research
	novelty.
- [Git `diff` documentation](https://git-scm.com/docs/git-diff) for the four
	algorithm options.
- [Python `difflib` documentation](https://docs.python.org/3/library/difflib.html)
	for the baseline matcher.

## ML adaptive reliability extension

The majority strategy above remains the default and is unchanged. The optional
ML strategy predicts **whether a judge's current candidate is reliable for
this particular old line**. It does not predict a new line number or classify
the change as moved/modified/duplicated. The `ml_supervisor` reuses the same
eight judge predictions, extracts candidate/context/agreement features, and
calls one shallow decision tree per judge when both labels occur in training;
single-class judges use a constant-probability fallback. Each estimator uses
`predict_proba()` to produce a new reliability score for every proposed line mapping. Abstaining
judges have no candidate or weight.

The current fixed feature schema has 20 numeric, inference-time features:
line lengths/token counts/duplicate counts, punctuation and empty-line
indicators, exact/character/token similarity, relative position/length,
neighbor context, candidate agreement, distinct candidates, abstentions, and
neighboring-map agreement. Ground truth is not part of feature extraction.
Candidate weights are summed and divided by active reliability mass; an
accepted candidate must have **strictly more than 50%** of active weight and
meet the minimum absolute candidate-weight threshold selected on validation.
This normalized share is a decision score, **not a calibrated probability**
that the final correspondence is correct. If two old lines claim one new line,
the stronger share/weight wins; identical evidence leaves both unresolved.

### Train and run

The ML extension requires Python 3.10+ and the optional packages in
[requirements-ml.txt](../requirements-ml.txt). Use a virtual environment rather
than changing the system Python:

```sh
python3.10 -m venv .venv
. .venv/bin/activate
pip install -r requirements-ml.txt
```

Train the eight models separately from the line-tracking CLI:

```sh
python -m src.main.train_reliability
```

Defaults use the local Python standard-library sources, a fixed seed, up to 18
source files, two generated variants per source file, and a 60-line snippet
limit. Each variant contains one to five mutations. The
corpus is sampled and split by source file before mutation generation. Train,
validation, and held-out test file groups are disjoint. Only train and
validation groups are generated/scored by the training command; the benchmark
regenerates the reserved test group later. `results/synthetic_generation.json`
records paths, group membership, rates, example counts, and seed. Source code
mutations need not compile. To use other languages or repositories, add
`--corpus-root PATH` (repeatable) and `--extensions .java .c .cpp`; local
`dataset/original`, `dataset/modified`, and mapping files are explicitly
excluded from synthetic collection. Pass `--exclude-root PATH` for any
additional external group/instructor evaluation corpus that must stay out of
training.

Training writes the eight-model artifact to
[models/reliability.joblib](../models/reliability.joblib) and per-judge class
balance, validation accuracy/precision/recall, Brier score, feature importance,
tree depth, and timing to
[results/reliability_training_metrics.json](../results/reliability_training_metrics.json).
The group and instructor evaluation data are never used as training examples.
One-class judges use a constant-probability fallback instead of failing to
train. The checked-in model records dependency versions; loading is rejected
when its scikit-learn major/minor version or feature schema is incompatible.
For each judge with both training classes, training evaluates a small grid of
tree depths around the configured default and leaf sizes at half/default/double
the configured value. Validation Brier score selects the tree, with validation
F1 as a tie-breaker; the chosen per-judge parameters are saved in the artifact.

Run ML mapping by explicitly naming the trusted model artifact:

```sh
python -m src.main.main dataset/original/calculator_v1.java dataset/modified/calculator_v2.java --strategy ml --model models/reliability.joblib
python -m src.main.main dataset/original/calculator_v1.java dataset/modified/calculator_v2.java --strategy ml --model models/reliability.joblib --verbose
```

The existing default remains majority voting:

```sh
python -m src.main.main OLD_FILE NEW_FILE --strategy majority
```

Verbose ML output includes each line's original content, eight judge
proposals/abstentions, feature vectors, learned reliability scores, normalized
judge weights, candidate-weight distribution, accepted/unresolved status, and
conflicts. The decision-tree probabilities vary by line where training data
supports that variation; token models with no observed incorrect training
candidate fall back to a constant score until the corpus supplies negative
examples. `joblib` is pickle-based and can execute code when loaded. Never load
an artifact from an untrusted source; the CLI requires an explicit `--model`
path and does not search for or load an implicit model.

### Comparative experiments

Run the 14-way comparison (difflib, eight judges, majority, equal active
weight, static training-accuracy weight, ML adaptive weight, and candidate
oracle):

```sh
python -m src.main.adaptive_benchmark --model models/reliability.joblib --repeats 3 --output results/adaptive_benchmark.md
```

All voting approaches use the same precomputed judge predictions, strict
greater-than-50% share rule, validation-selected evidence floor, and
one-to-one conflict resolution. The candidate oracle is an optimistic
per-old-line bound that uses labels to select a correct judge proposal and
ignores global assignment conflicts. It is an evaluation-only measure, never
available to prediction code. Unmatched lines remain unresolved; the current
strategies do not assert confirmed deletion labels. An optional
`--instructor-mappings-dir PATH` adds an instructor dataset when one is
available; none was present in this workspace.

On the current run (three repeated timing passes), the held-out synthetic set
contains six mutated pairs from three test source files and 359 positive
correspondences plus one deletion. The group XML set contains 72 positive
correspondences plus five deletion annotations:

| Evaluation | Strategy | Correct | Incorrect | Accuracy/coverage | Precision | Candidate recall | Median total ms | ML overhead ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out synthetic | Python difflib | 351 | 0 | 97.77% | 100.00% | 99.72% | 1.296 | 0 |
| Held-out synthetic | Strict majority | 271 | 0 | 75.49% | 100.00% | 99.72% | 784.007 | 0 |
| Held-out synthetic | Equal active-voter weight | 357 | 0 | 99.44% | 100.00% | 99.72% | 785.849 | 0 |
| Held-out synthetic | Static training-accuracy weight | 357 | 0 | 99.44% | 100.00% | 99.72% | 785.712 | 0 |
| Held-out synthetic | ML per-line adaptive weight | 357 | 0 | 99.44% | 100.00% | 99.72% | 1202.151 | 422.537 |
| Held-out synthetic | Candidate oracle | 358 | 0 | 99.72% | 100.00% | 99.72% | 779.914 | 0 |
| Group XML | Python difflib | 43 | 6 | 59.72% | 87.76% | 95.83% | 0.715 | 0 |
| Group XML | Strict majority | 60 | 3 | 83.33% | 95.24% | 95.83% | 625.612 | 0 |
| Group XML | Equal active-voter weight | 63 | 4 | 87.50% | 94.03% | 95.83% | 625.794 | 0 |
| Group XML | Static training-accuracy weight | 63 | 8 | 87.50% | 88.73% | 95.83% | 625.107 | 0 |
| Group XML | ML per-line adaptive weight | 61 | 8 | 84.72% | 88.41% | 95.83% | 713.219 | 93.906 |
| Group XML | Candidate oracle | 69 | 0 | 95.83% | 100.00% | 95.83% | 624.098 | 0 |

The ML approach **did not outperform** equal-active or static weighting in this
experiment: it tied them on held-out synthetic data and was lower on the group
XML set. Its inference overhead was also higher. The evidence does not support
a claim that learned weighting improves accuracy. The report includes all
individual judge rows, deletion/unresolved counts, per-category synthetic
results, and model metrics at
[results/adaptive_benchmark.md](../results/adaptive_benchmark.md).

The run trained on 18 sampled files from 997 eligible local standard-library
sources (12 train / 3 validation / 3 held out), two variants per file and 60
lines maximum. There were 7,888 training candidate examples and 1,044
validation examples. Incorrect candidates were rare: e.g. Myers-Line had 5
incorrect of 1,116 proposals; Myers-Token and Minimal-Token observed no
incorrect candidates and therefore use constant fallbacks. The validation
procedure selected an absolute candidate weight of 2.0 (validation F1 98.60%,
precision 100%, coverage 97.24%). The tiny held-out and annotated datasets,
synthetic distribution, strong class imbalance, and correlated Git judges make
these results preliminary. In particular, synthetic unchanged lines dominate
the sample; see the moved/modified/duplicated rows in the saved report.

The training pipeline took 7.183 seconds on the development machine, including
Git-based data generation and validation tuning; model fitting/search took
1.077 seconds. On the group dataset, ML required 713.219 ms total over five
pairs, including 93.906 ms of feature/model/voting overhead. Times are local, include Git
subprocesses for judges, and are not directly comparable across machines.
