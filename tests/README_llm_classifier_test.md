# Testing LLM Classifier with Scala Jobs (FULL-CODE mode)

This test script allows you to test the `llm_classifier.py` with Scala jobs from benchspark in FULL-CODE mode.

## Prerequisites

1. **Ollama running locally**: The classifier requires Ollama to be running at `http://localhost:11434`
2. **Model installed**: The classifier uses `deepseek-coder-v2` model. Make sure it's installed:
   ```bash
   ollama pull deepseek-coder-v2
   ```

## Usage

### Test a single Scala job:
```bash
python tests/test_llm_classifier_scala_fullcode.py WordCount
python tests/test_llm_classifier_scala_fullcode.py KMeans
python tests/test_llm_classifier_scala_fullcode.py LogisticRegression
```

### Test all available Scala jobs:
```bash
python tests/test_llm_classifier_scala_fullcode.py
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

## What the test does

1. Reads the full Scala source code from `benchspark/spark/src/main/scala/berlin/tu/dos/benchspark/`
2. Prepares minimal features (since FULL-CODE mode primarily uses the code)
3. Calls the classifier with:
   - `mode="FULL-CODE"`
   - `lang="scala"`
   - `entrypoint="main"`
   - The full Scala code as `full_code` parameter
4. Displays the classification result (class A, B, or ambiguous with confidence)

## Expected Output

The test will output:
- The loaded job name and code length
- Classification result with:
  - `class`: "A", "B", or "ambiguous"
  - `confidence`: 0.00-1.00
  - `signals`: List of reasons for the classification
  - `risk_flags`: Optional flags
  - `policy`: Whether the job needs review

## Example Output

```
============================================================
Testing classifier with LogisticRegression in FULL-CODE mode
============================================================

✓ Loaded LogisticRegression.scala (1234 characters)
✓ Prepared minimal features for FULL-CODE mode

Calling classifier...
  Mode: FULL-CODE
  Language: scala
  Entrypoint: main
  Code length: 1234 characters

✓ Classification successful!

============================================================
Classification Result:
============================================================
{
  "class": "A",
  "confidence": 0.85,
  "signals": [
    "cache() present",
    "fit() call detected",
    "ML algorithm (LogisticRegression)"
  ],
  "risk_flags": [],
  "policy": {
    "needs_review": false
  }
}
============================================================
```

