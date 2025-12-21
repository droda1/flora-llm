# flora-llm experiments

This repo contains the code and artifacts for reproducing the paper’s experiments:
static feature extraction + local LLM classification (via Ollama), plus plotting and the LaTeX paper.

## Repository layout (important paths)

- `classifier/llm_classifier.py`: Ollama client + prompt wiring (edit `MODEL` here to match your local Ollama model).
- `python_static_features.py`: PySpark static feature extractor (AST-based).
- `scala_static_features.py`: Scala static feature extractor (regex-based) + snippet extraction.
- `tests/`: experiment drivers and plotting.
  - `tests/test_llm_classifier_scala_features.py`: runs FEATURES-ONLY and FEATURES+SNIPPETS modes.
  - `tests/test_llm_classifier_scala_fullcode.py`: runs FULL-CODE mode.
  - `tests/plot_results.py`: aggregates results and produces plots.
- `tests/results/`: per-run outputs (created by the test scripts, e.g. `tests/results/run_YYYYMMDD_HHMMSS/`).
- `tests/result/`: a “current snapshot” of results/plots used by `latex/doc.tex`.
- `latex/doc.tex`: the paper; `latex/doc.pdf` is the compiled output.

## Prerequisites

- Python 3
- Install Python deps:
  - `python3 -m pip install -r requirements.txt`
- Ollama (only needed for running the LLM classifier):
  - Ollama server must be reachable at `http://localhost:11434`
  - The model name must match `MODEL` in `classifier/llm_classifier.py` (default: `qwen3-coder:30b`)

### BenchSpark sources (Scala benchmarks)

The Scala experiment scripts expect the benchmark job sources at:

`benchspark/spark/src/main/scala/berlin/tu/dos/benchspark/`

If `benchspark/` is empty in your checkout, populate it (e.g., initialize the submodule if you use one, or copy the BenchSpark sources into that folder).

## Running the experiments

### 1) Scala: FEATURES-ONLY and FEATURES+SNIPPETS

Run all available Scala jobs:

- `python3 tests/test_llm_classifier_scala_features.py`

Run a single job:

- `python3 tests/test_llm_classifier_scala_features.py WordCount features-only`
- `python3 tests/test_llm_classifier_scala_features.py WordCount snippets`
- `python3 tests/test_llm_classifier_scala_features.py WordCount both`

Outputs (per run):

- `tests/results/run_YYYYMMDD_HHMMSS/classification_features_only.json`
- `tests/results/run_YYYYMMDD_HHMMSS/classification_features_snippets.json`

### 2) Scala: FULL-CODE

Run all available Scala jobs:

- `python3 tests/test_llm_classifier_scala_fullcode.py`

Run a single job:

- `python3 tests/test_llm_classifier_scala_fullcode.py WordCount`

Outputs (per run):

- `tests/results/run_YYYYMMDD_HHMMSS/classification_results.json`
- `tests/results/run_YYYYMMDD_HHMMSS/classification_results.csv`
- plus plots under `tests/results/run_YYYYMMDD_HHMMSS/plots/`

### 3) PySpark static feature extractor (optional)

Run the PySpark extractor on a file:

- `python3 python_static_features.py path/to/job.py`

## Plotting

`tests/plot_results.py` reads a results directory and writes plots to an output directory.

Plot a specific run:

- `python3 tests/plot_results.py --results-dir tests/results/run_YYYYMMDD_HHMMSS --out-dir tests/results/run_YYYYMMDD_HHMMSS/plots`

Plot the repo’s current snapshot (used by the paper):

- `python3 tests/plot_results.py --results-dir tests/result --out-dir tests/result/plots`

Plots are written as PNGs, typically including:

- `class_distribution.png`
- `confidence_histogram.png`
- `needs_review.png`
- `top_signals.png`
- `top_signals_full_code.png`

## Where to find results and plots

- Latest snapshot used by `latex/doc.tex`:
  - Results: `tests/result/`
  - Plots: `tests/result/plots/`
- Per-run outputs:
  - Results: `tests/results/run_YYYYMMDD_HHMMSS/`
  - Plots: `tests/results/run_YYYYMMDD_HHMMSS/plots/`

## Build the paper

- `cd latex && latexmk -pdf doc.tex`

