#!/usr/bin/env python3
"""
Test script for llm_classifier.py with Scala jobs from benchspark in FULL-CODE mode.
Runs all jobs, collects results, and creates visualizations.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Check for optional dependencies for visualization
try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_VISUALIZATION_DEPS = True
except ImportError as e:
    HAS_VISUALIZATION_DEPS = False
    print(f"⚠ Warning: Visualization dependencies not available: {e}")
    print("  Install with: pip install pandas matplotlib")

# Add parent directory to path to import classifier
sys.path.insert(0, str(Path(__file__).parent.parent))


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


def test_classify_scala_fullcode(job_name: str, entrypoint: str = "main", verbose: bool = True):
    """
    Test the classifier with a Scala job in FULL-CODE mode.
    
    Args:
        job_name: Name of the Scala job (e.g., "WordCount", "KMeans", "LogisticRegression")
        entrypoint: Entry point function name (default: "main")
        verbose: Whether to print detailed output (default: True)
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Testing classifier with {job_name} in FULL-CODE mode")
        print(f"{'='*60}\n")
    
    # Read the full Scala code
    try:
        full_code = read_scala_job(job_name)
        if verbose:
            print(f"✓ Loaded {job_name}.scala ({len(full_code)} characters)")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        return None
    
    # For FULL-CODE mode, we can pass minimal features
    # The classifier will primarily use the full code
    minimal_features = {
        "caches": 0,
        "persists": 0,
        "unpersists": 0,
        "cache_storage_levels": {},
        "actions_total": 0,
        "actions_by_df": {},
        "actions_reuse_max_on_single_df": 0,
        "actions_in_loops": 0,
        "iterative_loops": 0,
        "fit_calls": 0,
        "sorts": 0,
        "joins": 0,
        "broadcast_joins": 0,
        "repartitions": 0,
        "coalesces": 0,
        "udf_defs": 0,
        "broadcast_vars": 0,
        "ml_estimators_detected": [],
        "has_caching": False,
        "has_heavy_shuffle_hints": False,
        "has_repeated_actions_on_same_df": False,
        "has_iterative_training_hint": False,
    }
    
    if verbose:
        print(f"✓ Prepared minimal features for FULL-CODE mode")
        print(f"\nCalling classifier...")
        print(f"  Mode: FULL-CODE")
        print(f"  Language: scala")
        print(f"  Entrypoint: {entrypoint}")
        print(f"  Code length: {len(full_code)} characters\n")
    
    try:
        # Change to classifier directory so prompts can be found
        original_cwd = os.getcwd()
        classifier_dir = Path(__file__).parent.parent / "classifier"
        os.chdir(classifier_dir)
        
        # Import here to ensure we're in the right directory
        import requests
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from classifier.llm_classifier import classify, OLLAMA, MODEL
        
        # Verify Ollama is accessible (only check once, not for each job)
        if verbose:
            print(f"  Checking Ollama connection...")
            try:
                ollama_check = requests.get(f"{OLLAMA}/api/tags", timeout=5)
                ollama_check.raise_for_status()
                models = ollama_check.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                if MODEL in model_names or any(MODEL in name for name in model_names):
                    print(f"  ✓ Ollama is running, model '{MODEL}' is available")
                else:
                    print(f"  ⚠ Warning: Model '{MODEL}' not found. Available models: {model_names}")
            except Exception as e:
                print(f"  ✗ Warning: Could not connect to Ollama: {e}")
                print(f"  Make sure Ollama is running at {OLLAMA}")
            
            print(f"\n  Calling LLM classifier...")
        
        # Check if debug mode is requested via environment variable or command line
        debug_mode = os.getenv("DEBUG_CLASSIFIER", "false").lower() == "true"
        
        # Call the classifier
        result = classify(
            features=minimal_features,
            mode="FULL-CODE",
            lang="scala",
            entrypoint=entrypoint,
            snippets=None,
            full_code=full_code,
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
            
            # Check if result is the fallback ambiguous response
            if (result.get("class") == "ambiguous" and 
                result.get("confidence") == 0.5 and 
                not result.get("signals") and
                result.get("policy", {}).get("needs_review") == True):
                print("⚠ WARNING: This looks like a fallback response!")
                print("   The LLM might not have returned valid JSON.")
                print("   Check the LLM response format.\n")
        else:
            # Brief output for batch mode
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
    """Get all Spark job names from benchspark directory (excluding DataGeneration and Utils)."""
    base_path = Path(__file__).parent.parent
    scala_dir = base_path / "benchspark" / "spark" / "src" / "main" / "scala" / "berlin" / "tu" / "dos" / "benchspark"
    
    jobs = []
    if scala_dir.exists():
        for file in scala_dir.glob("*.scala"):
            job_name = file.stem
            # Exclude DataGeneration files and Utils
            if "DataGeneration" not in job_name and job_name != "Utils":
                jobs.append((job_name, "main"))
    
    return sorted(jobs)


def save_results_to_csv(results: dict, output_path: Path):
    """Save classification results to CSV file."""
    if not HAS_VISUALIZATION_DEPS:
        print(f"⚠ Cannot save CSV: pandas not available")
        return
    
    rows = []
    for job_name, result in results.items():
        row = {
            "job_name": job_name,
            "class": result.get("class", "unknown"),
            "confidence": result.get("confidence", 0.0),
            "signals": "; ".join(result.get("signals", [])),
            "risk_flags": "; ".join(result.get("risk_flags", [])),
            "needs_review": result.get("policy", {}).get("needs_review", True),
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"✓ Results saved to {output_path}")


def save_results_to_json(results: dict, output_path: Path):
    """Save classification results to JSON file."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"✓ Results saved to {output_path}")


def create_visualizations(results: dict, output_dir: Path):
    """Create and save visualization plots."""
    if not HAS_VISUALIZATION_DEPS:
        print(f"⚠ Cannot create visualizations: pandas/matplotlib not available")
        print(f"  Install with: pip install pandas matplotlib")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare data
    jobs = list(results.keys())
    classes = [results[j].get("class", "unknown") for j in jobs]
    confidences = [results[j].get("confidence", 0.0) for j in jobs]
    
    # Set up the plotting style
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except OSError:
        try:
            plt.style.use('seaborn-darkgrid')
        except OSError:
            plt.style.use('default')
    fig_size = (12, 8)
    
    # 1. Class Distribution Bar Chart
    fig, ax = plt.subplots(figsize=fig_size)
    class_counts = pd.Series(classes).value_counts().sort_index()
    colors = {'A': '#e74c3c', 'B': '#3498db', 'ambiguous': '#95a5a6'}
    bars = ax.bar(class_counts.index, class_counts.values, 
                  color=[colors.get(c, '#95a5a6') for c in class_counts.index])
    ax.set_xlabel('Classification Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Jobs', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Job Classifications (FULL-CODE mode)', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'classification_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved classification distribution plot to {output_dir / 'classification_distribution.png'}")
    plt.close()
    
    # 2. Confidence Levels by Job
    fig, ax = plt.subplots(figsize=(14, 8))
    colors_list = [colors.get(c, '#95a5a6') for c in classes]
    bars = ax.barh(jobs, confidences, color=colors_list)
    ax.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Job Name', fontsize=12, fontweight='bold')
    ax.set_title('Classification Confidence by Job (FULL-CODE mode)', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(0, 1.0)
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, conf) in enumerate(zip(bars, confidences)):
        ax.text(conf + 0.01, bar.get_y() + bar.get_height()/2,
                f'{conf:.2f}',
                va='center', fontsize=9)
    
    # Add legend
    legend_elements = [mpatches.Patch(color=colors['A'], label='Class A (Memory-demanding)'),
                       mpatches.Patch(color=colors['B'], label='Class B (Memory-yielding)'),
                       mpatches.Patch(color=colors['ambiguous'], label='Ambiguous')]
    ax.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confidence_by_job.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved confidence by job plot to {output_dir / 'confidence_by_job.png'}")
    plt.close()
    
    # 3. Confidence Distribution Histogram
    fig, ax = plt.subplots(figsize=fig_size)
    ax.hist(confidences, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
    ax.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Confidence Scores', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='y', alpha=0.3)
    ax.axvline(x=pd.Series(confidences).mean(), color='red', linestyle='--', 
               linewidth=2, label=f'Mean: {pd.Series(confidences).mean():.2f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'confidence_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved confidence distribution plot to {output_dir / 'confidence_distribution.png'}")
    plt.close()
    
    # 4. Class vs Confidence Scatter Plot
    fig, ax = plt.subplots(figsize=fig_size)
    class_map = {'A': 1, 'B': 2, 'ambiguous': 3}
    y_positions = [class_map.get(c, 0) for c in classes]
    scatter_colors = [colors.get(c, '#95a5a6') for c in classes]
    
    ax.scatter(confidences, y_positions, c=scatter_colors, s=100, alpha=0.6, edgecolors='black')
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(['Class A', 'Class B', 'Ambiguous'])
    ax.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Classification Class', fontsize=12, fontweight='bold')
    ax.set_title('Classification Class vs Confidence Score', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, 1.0)
    
    # Add job name labels for points
    for i, (job, conf, y_pos) in enumerate(zip(jobs, confidences, y_positions)):
        ax.annotate(job, (conf, y_pos), xytext=(5, 0), 
                   textcoords='offset points', fontsize=8, alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'class_vs_confidence.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved class vs confidence plot to {output_dir / 'class_vs_confidence.png'}")
    plt.close()
    
    # 5. Summary Statistics Table
    df = pd.DataFrame({
        'Job': jobs,
        'Class': classes,
        'Confidence': confidences
    })
    
    summary_stats = {
        'Total Jobs': len(results),
        'Class A Count': classes.count('A'),
        'Class B Count': classes.count('B'),
        'Ambiguous Count': classes.count('ambiguous'),
        'Mean Confidence': f"{pd.Series(confidences).mean():.3f}",
        'Median Confidence': f"{pd.Series(confidences).median():.3f}",
        'Min Confidence': f"{min(confidences):.3f}",
        'Max Confidence': f"{max(confidences):.3f}",
    }
    
    # Save summary statistics
    summary_path = output_dir / 'summary_statistics.txt'
    with open(summary_path, 'w') as f:
        f.write("Classification Summary Statistics\n")
        f.write("=" * 50 + "\n\n")
        for key, value in summary_stats.items():
            f.write(f"{key:25s}: {value}\n")
        f.write("\n" + "=" * 50 + "\n")
    print(f"✓ Saved summary statistics to {summary_path}")


def main():
    """Run tests for all Scala jobs, collect results, and create visualizations."""
    # Get all Spark jobs automatically
    jobs_to_test = get_all_spark_jobs()
    
    if not jobs_to_test:
        print("✗ No Spark jobs found in benchspark directory!")
        return {}
    
    print("\n" + "="*60)
    print("LLM Classifier Test - All Scala Jobs (FULL-CODE mode)")
    print("="*60)
    print(f"Found {len(jobs_to_test)} Spark jobs to analyze")
    print(f"Jobs: {', '.join([j[0] for j in jobs_to_test])}\n")
    
    results = {}
    failed_jobs = []
    
    for i, (job_name, entrypoint) in enumerate(jobs_to_test, 1):
        print(f"[{i}/{len(jobs_to_test)}] Processing {job_name}...", end=" ", flush=True)
        result = test_classify_scala_fullcode(job_name, entrypoint, verbose=False)
        if result:
            results[job_name] = result
        else:
            failed_jobs.append(job_name)
            print(f"✗ Failed")
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Jobs tested: {len(results)}/{len(jobs_to_test)}")
    if failed_jobs:
        print(f"Failed jobs: {', '.join(failed_jobs)}")
    print(f"\nClassifications:")
    for job_name, result in sorted(results.items()):
        print(f"  {job_name:25s} -> {result.get('class', 'unknown'):12s} "
              f"(confidence: {result.get('confidence', 0):.2f})")
    print("="*60 + "\n")
    
    # Create a unique directory for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent.parent / "tests" / "results" / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results and create visualizations
    if results:
        # Save results
        csv_path = output_dir / "classification_results.csv"
        json_path = output_dir / "classification_results.json"
        save_results_to_csv(results, csv_path)
        save_results_to_json(results, json_path)
        
        # Create visualizations
        plots_dir = output_dir / "plots"
        print(f"\nCreating visualizations...")
        create_visualizations(results, plots_dir)
        
        print(f"\n✓ All results and visualizations saved to {output_dir}")
    
    return results


if __name__ == "__main__":
    # Allow testing a single job via command line argument
    if len(sys.argv) > 1:
        job_name = sys.argv[1]
        entrypoint = sys.argv[2] if len(sys.argv) > 2 else "main"
        result = test_classify_scala_fullcode(job_name, entrypoint, verbose=True)
        if result:
            # create per-run directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path(__file__).parent.parent / "tests" / "results" / f"run_{timestamp}"
            output_dir.mkdir(parents=True, exist_ok=True)

            # save JSON
            json_path = output_dir / f"{job_name}_result.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({job_name: result}, f, indent=2)
            print(f"✓ Result saved to {json_path}")

            # save CSV if pandas is available via existing helper
            try:
                save_results_to_csv({job_name: result}, output_dir / f"{job_name}_result.csv")
            except Exception:
                # helper already prints warnings if pandas missing
                pass

            # create plots (will check dependencies inside)
            plots_dir = output_dir / "plots"
            print(f"\nCreating visualizations...")
            create_visualizations({job_name: result}, plots_dir)
            print(f"\n✓ All results and visualizations saved to {output_dir}")
    else:
        main()

