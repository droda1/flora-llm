# Testing LLM Classifier with Scala Jobs (FEATURES-ONLY & FEATURES+SNIPPETS modes)

This test script allows you to test the `llm_classifier.py` with Scala jobs from benchspark using extracted features in two modes:
- **FEATURES-ONLY**: Uses only the extracted static features
- **FEATURES+SNIPPETS**: Uses extracted features plus code snippets around key operations

## Prerequisites

1. **Ollama running locally**: The classifier requires Ollama to be running at `http://localhost:11434`
2. **Model installed**: The classifier uses `deepseek-coder-v2` model. Make sure it's installed:
   ```bash
   ollama pull deepseek-coder-v2
   ```

## Feature Extractor

The `scala_static_features.py` module extracts features from Scala Spark code using regex-based pattern matching. It detects:

- **Caching operations**: `cache()`, `persist()`, `unpersist()`
- **Storage levels**: `MEMORY_ONLY`, `MEMORY_AND_DISK`, etc.
- **Transformations**: `join()`, `sort()`, `orderBy()`, `repartition()`, `coalesce()`
- **Actions**: `count()`, `show()`, `collect()`, `write().save()`, etc.
- **ML operations**: `fit()`, ML estimator constructors (KMeans, LogisticRegression, etc.)
- **Loops**: `for`, `while` constructs
- **Broadcast joins**: `functions.broadcast()`
- **UDFs**: User-defined function definitions

The extractor also identifies:
- Actions in loops
- Repeated actions on the same DataFrame
- Iterative training patterns
- ML estimator types

## Snippet Extraction

The snippet extractor finds code around key operations (cache, persist, join, sort, fit, loops) and extracts context (15 lines before and after) up to 200 lines total.

## Usage

### Test a single job in FEATURES-ONLY mode:
```bash
python tests/test_llm_classifier_scala_features.py WordCount features-only
```

### Test a single job in FEATURES+SNIPPETS mode:
```bash
python tests/test_llm_classifier_scala_features.py WordCount snippets
```

### Test a single job in both modes:
```bash
python tests/test_llm_classifier_scala_features.py WordCount both
```

### Test all jobs in both modes:
```bash
python tests/test_llm_classifier_scala_features.py
```

## Available Scala Jobs

The following jobs are available in benchspark:
- `WordCount`
- `KMeans`
- `LogisticRegression`
- `LinearRegression`
- `GroupByCount`
- `Join`
- `Sort`
- `SelectWhereOrderBy`
- `Grep`

## Output

The test script will:
1. Extract features from each Scala job
2. (For FEATURES+SNIPPETS mode) Extract code snippets around key operations
3. Call the LLM classifier with the extracted data
4. Display classification results
5. Compare results between FEATURES-ONLY and FEATURES+SNIPPETS modes
6. Save results to JSON files in `tests/results/`

## Example Output

```
============================================================
Testing classifier with LogisticRegression in FEATURES-ONLY mode
============================================================

✓ Loaded LogisticRegression.scala (1641 characters)
Extracting features from Scala code...
✓ Extracted 22 feature categories
  Key features: caches=1, persists=0, joins=0, fit_calls=1

  Calling LLM classifier (FEATURES-ONLY mode)...
✓ Classification successful!

============================================================
Classification Result:
============================================================
{
  "class": "A",
  "confidence": 0.90,
  "signals": [
    "caching used",
    "LogisticRegression fit detected"
  ],
  "risk_flags": [],
  "policy": {
    "needs_review": false
  }
}
============================================================
```

## Feature Extractor Usage

You can also use the feature extractor directly:

```bash
python scala_static_features.py path/to/job.scala
```

This will output a JSON dictionary with all extracted features.

## Differences from PySpark Extractor

The Scala feature extractor uses regex-based pattern matching instead of AST parsing (since Python doesn't have a built-in Scala AST parser). This means:
- It may be less precise than the PySpark AST-based extractor
- It handles common Scala Spark patterns well
- It supports aliased imports (e.g., `LogisticRegression => LR`)
- It detects method chaining patterns common in Scala

## Limitations

- Loop detection is approximate (based on brace matching)
- Variable name extraction may not work for all patterns
- Complex nested expressions may not be fully analyzed
- Method chaining detection could be improved

