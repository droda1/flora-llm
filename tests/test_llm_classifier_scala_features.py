#!/usr/bin/env python3
"""
Test script for llm_classifier.py with Scala jobs using FEATURES-ONLY and FEATURES+SNIPPETS modes.
Uses the scala_static_features.py extractor to get features from Scala code.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scala_static_features import analyze_source, extract_snippets


def get_scala_job_path(job_name: str) -> Path:
    """Get the path to a Scala job file in benchspark."""
    base_path = Path(__file__).parent.parent
    scala_path = base_path / "benchspark" / "spark" / "src" / "main" / "scala" / "berlin" / "tu" / "dos" / "benchspark" / f"{job_name}.scala"
    return scala_path


def read_scala_job(job_name: str) -> str:
    """Read the full source code of a Scala job."""
    path = get_scala_job_path(job_name)
    if not path.exists():
        raise FileNotFoundError(f"Scala job not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def test_classify_scala_features_only(job_name: str, entrypoint: str = "main", verbose: bool = True):
    """
    Test the classifier with a Scala job in FEATURES-ONLY mode.
    
    Args:
        job_name: Name of the Scala job
        entrypoint: Entry point function name (default: "main")
        verbose: Whether to print detailed output
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Testing classifier with {job_name} in FEATURES-ONLY mode")
        print(f"{'='*60}\n")
    
    # Read the Scala code
    try:
        full_code = read_scala_job(job_name)
        if verbose:
            print(f"✓ Loaded {job_name}.scala ({len(full_code)} characters)")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        return None
    
    # Extract features
    if verbose:
        print(f"Extracting features from Scala code...")
    features = analyze_source(full_code)
    if verbose:
        print(f"✓ Extracted {len(features)} feature categories")
        print(f"  Key features: caches={features.get('caches', 0)}, "
              f"persists={features.get('persists', 0)}, "
              f"joins={features.get('joins', 0)}, "
              f"fit_calls={features.get('fit_calls', 0)}")
    
    try:
        # Change to classifier directory so prompts can be found
        original_cwd = os.getcwd()
        classifier_dir = Path(__file__).parent.parent / "classifier"
        os.chdir(classifier_dir)
        
        # Import classifier
        import requests
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from classifier.llm_classifier import classify, OLLAMA, MODEL
        
        if verbose:
            print(f"\n  Calling LLM classifier (FEATURES-ONLY mode)...")
        
        # Check if debug mode is requested
        debug_mode = os.getenv("DEBUG_CLASSIFIER", "false").lower() == "true"
        
        # Call the classifier with FEATURES-ONLY mode
        result = classify(
            features=features,
            mode="FEATURES-ONLY",
            lang="scala",
            entrypoint=entrypoint,
            snippets=None,
            full_code=None,
            fewshot_path="prompts/fewshot.jsonl",
            debug=debug_mode
        )
        
        # Restore original directory
        os.chdir(original_cwd)
        
        if verbose:
            print(f"✓ Classification successful!")
            print(f"\n{'='*60}")
            print("Classification Result:")
            print(f"{'='*60}")
            print(json.dumps(result, indent=2))
            print(f"{'='*60}\n")
        else:
            class_result = result.get("class", "unknown")
            confidence = result.get("confidence", 0.0)
            print(f"  ✓ {job_name:25s} -> {class_result:12s} (confidence: {confidence:.2f})")
        
        return result
        
    except Exception as e:
        os.chdir(original_cwd)
        print(f"✗ Error during classification: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_classify_scala_features_snippets(job_name: str, entrypoint: str = "main", verbose: bool = True):
    """
    Test the classifier with a Scala job in FEATURES+SNIPPETS mode.
    
    Args:
        job_name: Name of the Scala job
        entrypoint: Entry point function name (default: "main")
        verbose: Whether to print detailed output
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Testing classifier with {job_name} in FEATURES+SNIPPETS mode")
        print(f"{'='*60}\n")
    
    # Read the Scala code
    try:
        full_code = read_scala_job(job_name)
        if verbose:
            print(f"✓ Loaded {job_name}.scala ({len(full_code)} characters)")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        return None
    
    # Extract features
    if verbose:
        print(f"Extracting features from Scala code...")
    features = analyze_source(full_code)
    
    # Extract snippets
    if verbose:
        print(f"Extracting code snippets around key operations...")
    snippets = extract_snippets(full_code, max_lines=200)
    snippet_lines = len(snippets.split('\n'))
    if verbose:
        print(f"✓ Extracted {snippet_lines} lines of snippets")
        print(f"  Key features: caches={features.get('caches', 0)}, "
              f"persists={features.get('persists', 0)}, "
              f"joins={features.get('joins', 0)}, "
              f"fit_calls={features.get('fit_calls', 0)}")
    
    try:
        # Change to classifier directory so prompts can be found
        original_cwd = os.getcwd()
        classifier_dir = Path(__file__).parent.parent / "classifier"
        os.chdir(classifier_dir)
        
        # Import classifier
        import requests
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from classifier.llm_classifier import classify, OLLAMA, MODEL
        
        if verbose:
            print(f"\n  Calling LLM classifier (FEATURES+SNIPPETS mode)...")
        
        # Check if debug mode is requested
        debug_mode = os.getenv("DEBUG_CLASSIFIER", "false").lower() == "true"
        
        # Call the classifier with FEATURES+SNIPPETS mode
        result = classify(
            features=features,
            mode="FEATURES+SNIPPETS",
            lang="scala",
            entrypoint=entrypoint,
            snippets=snippets,
            full_code=None,
            fewshot_path="prompts/fewshot.jsonl",
            debug=debug_mode
        )
        
        # Restore original directory
        os.chdir(original_cwd)
        
        if verbose:
            print(f"✓ Classification successful!")
            print(f"\n{'='*60}")
            print("Classification Result:")
            print(f"{'='*60}")
            print(json.dumps(result, indent=2))
            print(f"{'='*60}\n")
        else:
            class_result = result.get("class", "unknown")
            confidence = result.get("confidence", 0.0)
            print(f"  ✓ {job_name:25s} -> {class_result:12s} (confidence: {confidence:.2f})")
        
        return result
        
    except Exception as e:
        os.chdir(original_cwd)
        print(f"✗ Error during classification: {e}")
        import traceback
        traceback.print_exc()
        return None


def get_all_spark_jobs():
    """Get all Spark job names from benchspark directory."""
    base_path = Path(__file__).parent.parent
    scala_dir = base_path / "benchspark" / "spark" / "src" / "main" / "scala" / "berlin" / "tu" / "dos" / "benchspark"
    
    jobs = []
    if scala_dir.exists():
        for file in scala_dir.glob("*.scala"):
            job_name = file.stem
            if "DataGeneration" not in job_name and job_name != "Utils":
                jobs.append((job_name, "main"))
    
    return sorted(jobs)


def main():
    """Run tests for all Scala jobs in both FEATURES-ONLY and FEATURES+SNIPPETS modes."""
    jobs_to_test = get_all_spark_jobs()
    
    if not jobs_to_test:
        print("✗ No Spark jobs found in benchspark directory!")
        return
    
    print("\n" + "="*60)
    print("LLM Classifier Test - Scala Jobs (FEATURES-ONLY & FEATURES+SNIPPETS)")
    print("="*60)
    print(f"Found {len(jobs_to_test)} Spark jobs to analyze")
    print(f"Jobs: {', '.join([j[0] for j in jobs_to_test])}\n")
    
    # Test FEATURES-ONLY mode
    print("\n" + "="*60)
    print("Testing FEATURES-ONLY mode")
    print("="*60)
    results_features_only = {}
    failed_jobs_features = []
    
    for i, (job_name, entrypoint) in enumerate(jobs_to_test, 1):
        print(f"[{i}/{len(jobs_to_test)}] Processing {job_name} (FEATURES-ONLY)...", end=" ", flush=True)
        result = test_classify_scala_features_only(job_name, entrypoint, verbose=False)
        if result:
            results_features_only[job_name] = result
        else:
            failed_jobs_features.append(job_name)
            print(f"✗ Failed")
    
    # Test FEATURES+SNIPPETS mode
    print("\n" + "="*60)
    print("Testing FEATURES+SNIPPETS mode")
    print("="*60)
    results_features_snippets = {}
    failed_jobs_snippets = []
    
    for i, (job_name, entrypoint) in enumerate(jobs_to_test, 1):
        print(f"[{i}/{len(jobs_to_test)}] Processing {job_name} (FEATURES+SNIPPETS)...", end=" ", flush=True)
        result = test_classify_scala_features_snippets(job_name, entrypoint, verbose=False)
        if result:
            results_features_snippets[job_name] = result
        else:
            failed_jobs_snippets.append(job_name)
            print(f"✗ Failed")
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"\nFEATURES-ONLY mode:")
    print(f"  Jobs tested: {len(results_features_only)}/{len(jobs_to_test)}")
    if failed_jobs_features:
        print(f"  Failed jobs: {', '.join(failed_jobs_features)}")
    print(f"\n  Classifications:")
    for job_name, result in sorted(results_features_only.items()):
        print(f"    {job_name:25s} -> {result.get('class', 'unknown'):12s} "
              f"(confidence: {result.get('confidence', 0):.2f})")
    
    print(f"\nFEATURES+SNIPPETS mode:")
    print(f"  Jobs tested: {len(results_features_snippets)}/{len(jobs_to_test)}")
    if failed_jobs_snippets:
        print(f"  Failed jobs: {', '.join(failed_jobs_snippets)}")
    print(f"\n  Classifications:")
    for job_name, result in sorted(results_features_snippets.items()):
        print(f"    {job_name:25s} -> {result.get('class', 'unknown'):12s} "
              f"(confidence: {result.get('confidence', 0):.2f})")
    
    # Compare results
    print(f"\n{'='*60}")
    print("Mode Comparison")
    print("="*60)
    disagreements = []
    for job_name in results_features_only.keys():
        if job_name in results_features_snippets:
            class_only = results_features_only[job_name].get('class', 'unknown')
            class_snippets = results_features_snippets[job_name].get('class', 'unknown')
            conf_only = results_features_only[job_name].get('confidence', 0)
            conf_snippets = results_features_snippets[job_name].get('confidence', 0)
            
            if class_only != class_snippets:
                disagreements.append((job_name, class_only, class_snippets, conf_only, conf_snippets))
    
    if disagreements:
        print(f"  Jobs with different classifications:")
        for job, c1, c2, conf1, conf2 in disagreements:
            print(f"    {job:25s} -> FEATURES-ONLY: {c1:12s} ({conf1:.2f}) vs "
                  f"FEATURES+SNIPPETS: {c2:12s} ({conf2:.2f})")
    else:
        print(f"  ✓ All jobs have consistent classifications across modes")
    
    print("="*60 + "\n")
    
    # Create a unique directory for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent.parent / "tests" / "results" / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    json_path = output_dir / "classification_features_only.json"
    with open(json_path, "w") as f:
        json.dump(results_features_only, f, indent=2)
    print(f"✓ FEATURES-ONLY results saved to {json_path}")
    
    json_path = output_dir / "classification_features_snippets.json"
    with open(json_path, "w") as f:
        json.dump(results_features_snippets, f, indent=2)
    print(f"✓ FEATURES+SNIPPETS results saved to {json_path}")


if __name__ == "__main__":
    # Allow testing a single job via command line argument
    if len(sys.argv) > 1:
        job_name = sys.argv[1]
        # Check if second arg is mode or entrypoint
        if len(sys.argv) > 2:
            arg2 = sys.argv[2]
            if arg2 in ["features-only", "snippets", "both"]:
                mode = arg2
                entrypoint = "main"
            else:
                entrypoint = arg2
                mode = sys.argv[3] if len(sys.argv) > 3 else "both"
        else:
            entrypoint = "main"
            mode = "both"
        
        if mode == "features-only" or mode == "both":
            test_classify_scala_features_only(job_name, entrypoint)
        if mode == "snippets" or mode == "both":
            test_classify_scala_features_snippets(job_name, entrypoint)
    else:
        main()

