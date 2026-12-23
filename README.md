# Approximate Subgraph Counting based on Workload-dependent Summary

This repository contains the implementation of the paper *Approximate Subgraph Counting based on Workload-dependent Summary*, together with a script that runs it on Yeast.

## Data availability

Because of repository size limits, we include only the Yeast dataset used in the paper. The package contains the data graph, query graphs, and true cardinalities required for the experiment.

The other datasets can be obtained from the sources cited in the paper. They can be run by placing their files under `data/` with the layout described in `data/README.md`, then passing the dataset name to `scripts/run.sh`. The loader supports the paper's graph formats, including flat query directories and category subdirectories.

## Environment

- Ubuntu 22.04
- GCC 11.4 or newer
- C++17
- OpenMP for the multi-threaded build

## Run on Yeast

Single-threaded:

```bash
./scripts/run.sh single yeast
```

OpenMP with 16 threads:

```bash
./scripts/run.sh openmp yeast 16
```

An optional fourth argument selects the output directory:

```bash
./scripts/run.sh openmp yeast 16 results/yeast_run
```

The space budget is B = (1 + α) · B0, where B0 is the size of the base index. By default, α is set to the value used in the paper for each dataset (α = 0.2 for Yeast). To use another budget, pass 1 + α as `--budget` after the output directory:

```bash
./scripts/run.sh openmp yeast 16 results/yeast_budget --budget 1.1
```

## Run another dataset

After adding the dataset files using the documented layout, pass its directory name to the same script:

```bash
./scripts/run.sh openmp dblp 16
```

The runner generates a 5:5 split from all queries that have matching true-cardinality files.

## Implementation notes

The implementation includes several engineering optimizations, which the paper omits due to space limits:

1. The estimator keeps at most 500 partial states per step and updates distributions only in the first 16 steps.
2. Edge expansion is capped at 50,000 neighbors per vertex, and at most 1,024 length-2 patterns are considered. The matches of these patterns are counted exactly.
3. Closure probabilities are estimated from 50,000 sampled paths and fall back to coarser statistics when samples are scarce. This sampling is skipped for IMDB.

## Output

Each run creates:

- `summary.csv`: aggregate accuracy and timing metrics.
- `detail.csv`: one row per test query.
- `params.txt`: run settings and storage budget in bytes.

## Repository layout

- `include/`, `src/`: implementation headers and sources.
- `tests/papers/`: experiment runner and dataset loader.
- `data/`: Yeast data.
- `scripts/run.sh`: single-threaded and OpenMP entry point.
