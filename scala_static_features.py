#!/usr/bin/env python3
"""
scala_static_features.py
Static feature extractor for Scala Spark jobs (Flora-style A/B signals).

Usage:
  python scala_static_features.py path/to/job.scala

Outputs a JSON dict with features inferred from the code.
Uses regex-based pattern matching since we don't have a Scala AST parser in Python.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Pattern definitions for Scala Spark code
CACHE_PATTERNS = [
    r'\.cache\s*\(',
    r'\.cache\s*$',
    r'\.cache\s*;',
    r'\.persist\s*\(',
    r'\.persist\s*$',
    r'\.persist\s*;',
    r'\.unpersist\s*\(',
    r'\.unpersist\s*$',
    r'\.unpersist\s*;',
]

STORAGE_LEVEL_PATTERNS = {
    'MEMORY_ONLY': r'StorageLevel\.MEMORY_ONLY',
    'MEMORY_ONLY_SER': r'StorageLevel\.MEMORY_ONLY_SER',
    'MEMORY_AND_DISK': r'StorageLevel\.MEMORY_AND_DISK',
    'MEMORY_AND_DISK_SER': r'StorageLevel\.MEMORY_AND_DISK_SER',
    'DISK_ONLY': r'StorageLevel\.DISK_ONLY',
    'DISK_ONLY_2': r'StorageLevel\.DISK_ONLY_2',
    'OFF_HEAP': r'StorageLevel\.OFF_HEAP',
}

SORT_PATTERNS = [
    r'\.orderBy\s*\(',
    r'\.sort\s*\(',
    r'\.sortBy\s*\(',
    r'\.sortByKey\s*\(',
    r'\.sortWithinPartitions\s*\(',
]

JOIN_PATTERNS = [
    r'\.join\s*\(',
    r'\.leftOuterJoin\s*\(',
    r'\.rightOuterJoin\s*\(',
    r'\.fullOuterJoin\s*\(',
    r'\.cogroup\s*\(',
]

SHUFFLE_PATTERNS = [
    r'\.repartition\s*\(',
]

COALESCE_PATTERNS = [
    r'\.coalesce\s*\(',
]

ACTION_PATTERNS = [
    r'\.collect\s*\(',
    r'\.count\s*\(',
    r'\.show\s*\(',
    r'\.take\s*\(',
    r'\.head\s*\(',
    r'\.foreach\s*\(',
    r'\.foreachPartition\s*\(',
    r'\.write\s*\.',
    r'\.save\s*\(',
    r'\.saveAsTextFile\s*\(',
    r'\.saveAsSequenceFile\s*\(',
]

FIT_PATTERNS = [
    r'\.fit\s*\(',
]

BROADCAST_PATTERNS = [
    r'functions\.broadcast\s*\(',
    r'org\.apache\.spark\.sql\.functions\.broadcast\s*\(',
    r'sparkContext\.broadcast\s*\(',
]

ML_ESTIMATOR_PATTERNS = [
    r'new\s+KMeans\s*\(',
    r'new\s+LogisticRegression\s*\(',
    r'new\s+LinearRegression\s*\(',
    r'new\s+GBTClassifier\s*\(',
    r'new\s+RandomForestClassifier\s*\(',
    r'new\s+ALS\s*\(',
    r'new\s+DecisionTreeClassifier\s*\(',
    r'new\s+NaiveBayes\s*\(',
    r'new\s+PCA\s*\(',
    r'new\s+LDA\s*\(',
    r'KMeans\s*\(',
    r'LogisticRegression\s*\(',
    r'LinearRegression\s*\(',
    # Handle aliased imports like "LogisticRegression => LR"
    r'new\s+LR\s*\(',  # Common alias
    r'\bLR\s*\(',  # Standalone alias usage
]

LOOP_PATTERNS = [
    r'for\s*\(',
    r'for\s+\w+\s+<-',
    r'while\s*\(',
]

UDF_PATTERNS = [
    r'udf\s*\(',
    r'\.udf\.register\s*\(',
]


class ScalaSparkAnalyzer:
    def __init__(self, source_code: str):
        self.source_code = source_code
        self.lines = source_code.split('\n')
        
        # Counters
        self.caches = 0
        self.persists = 0
        self.unpersists = 0
        self.cache_storage_levels = defaultdict(int)
        
        self.sorts = 0
        self.joins = 0
        self.broadcast_joins = 0
        self.repartitions = 0
        self.coalesces = 0
        
        self.actions_total = 0
        self.actions_by_var = defaultdict(int)  # Track actions per variable
        self.actions_in_loops = 0
        
        self.ml_estimators = set()
        self.iterative_loops = 0
        self.fit_calls = 0
        
        self.udf_defs = 0
        self.broadcast_vars = 0
        
        # Track loop depth
        self.loop_depth_by_line = {}
        self._analyze_loops()
        
    def _analyze_loops(self):
        """Analyze loop structure to determine which lines are inside loops."""
        depth = 0
        for i, line in enumerate(self.lines):
            # Check for loop start
            if any(re.search(pattern, line) for pattern in LOOP_PATTERNS):
                depth += 1
            # Check for loop end (closing brace on same or next line)
            if depth > 0 and ('}' in line or line.strip().endswith('}')):
                # Simple heuristic: if we see a closing brace and depth > 0, might be end of loop
                # This is approximate but should work for most cases
                pass
            self.loop_depth_by_line[i] = depth
            # Decrease depth if we see closing brace (simple heuristic)
            if depth > 0 and line.strip() == '}':
                depth = max(0, depth - 1)
    
    def _count_pattern(self, patterns, text=None):
        """Count occurrences of patterns in text."""
        if text is None:
            text = self.source_code
        count = 0
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            count += len(matches)
        return count
    
    def _extract_variable_name(self, line, pattern_match_pos):
        """Extract variable name from a line containing a pattern match."""
        # Try to find variable assignment before the pattern
        # e.g., "val df = spark.read.csv(...).cache()"
        before_match = line[:pattern_match_pos]
        # Look for "val", "var", or assignment
        val_match = re.search(r'(?:val|var)\s+(\w+)\s*=', before_match)
        if val_match:
            return val_match.group(1)
        # Look for assignment to existing variable
        assign_match = re.search(r'(\w+)\s*=', before_match)
        if assign_match:
            return assign_match.group(1)
        return None
    
    def analyze(self):
        """Perform the analysis."""
        # Cache/Persist/Unpersist
        for pattern in CACHE_PATTERNS:
            for match in re.finditer(pattern, self.source_code):
                line_num = self.source_code[:match.start()].count('\n')
                if 'cache' in pattern and 'unpersist' not in pattern:
                    self.caches += 1
                    # Check for storage level
                    line = self.lines[line_num] if line_num < len(self.lines) else ''
                    for sl_name, sl_pattern in STORAGE_LEVEL_PATTERNS.items():
                        if re.search(sl_pattern, line):
                            self.cache_storage_levels[sl_name] += 1
                elif 'persist' in pattern:
                    self.persists += 1
                    line = self.lines[line_num] if line_num < len(self.lines) else ''
                    for sl_name, sl_pattern in STORAGE_LEVEL_PATTERNS.items():
                        if re.search(sl_pattern, line):
                            self.cache_storage_levels[sl_name] += 1
                elif 'unpersist' in pattern:
                    self.unpersists += 1
        
        # Sorts
        self.sorts = self._count_pattern(SORT_PATTERNS)
        
        # Joins
        self.joins = self._count_pattern(JOIN_PATTERNS)
        
        # Check for broadcast joins
        for match in re.finditer(r'\.join\s*\(', self.source_code):
            # Look for broadcast in the arguments (next 5 lines)
            start_pos = match.end()
            end_pos = min(len(self.source_code), start_pos + 500)  # Check next ~500 chars
            context = self.source_code[start_pos:end_pos]
            if any(re.search(bp, context) for bp in BROADCAST_PATTERNS):
                self.broadcast_joins += 1
        
        # Repartition/Coalesce
        self.repartitions = self._count_pattern(SHUFFLE_PATTERNS)
        self.coalesces = self._count_pattern(COALESCE_PATTERNS)
        
        # Actions
        for pattern in ACTION_PATTERNS:
            for match in re.finditer(pattern, self.source_code):
                line_num = self.source_code[:match.start()].count('\n')
                self.actions_total += 1
                
                # Try to extract variable name
                var_name = self._extract_variable_name(
                    self.lines[line_num] if line_num < len(self.lines) else '',
                    match.start() - (self.source_code[:match.start()].rfind('\n') + 1)
                )
                if var_name:
                    self.actions_by_var[var_name] += 1
                
                # Check if in loop
                if line_num in self.loop_depth_by_line and self.loop_depth_by_line[line_num] > 0:
                    self.actions_in_loops += 1
        
        # Fit calls
        self.fit_calls = self._count_pattern(FIT_PATTERNS)
        
        # Check if fit is in loop
        for match in re.finditer(r'\.fit\s*\(', self.source_code):
            line_num = self.source_code[:match.start()].count('\n')
            if line_num in self.loop_depth_by_line and self.loop_depth_by_line[line_num] > 0:
                self.iterative_loops += 1
        
        # ML Estimators - check imports first for aliases
        import_lines = [line for line in self.lines if 'import' in line and 'ml' in line.lower()]
        estimator_aliases = {}
        for line in import_lines:
            # Match patterns like "import org.apache.spark.ml.classification.{LogisticRegression => LR}"
            alias_match = re.search(r'\{(\w+)\s*=>\s*(\w+)\}', line)
            if alias_match:
                original, alias = alias_match.groups()
                if any(est in original for est in ['KMeans', 'LogisticRegression', 'LinearRegression', 
                                                     'GBTClassifier', 'RandomForestClassifier', 'ALS',
                                                     'DecisionTreeClassifier', 'NaiveBayes', 'PCA', 'LDA']):
                    estimator_aliases[alias] = original
        
        # Now check for ML estimator usage
        for pattern in ML_ESTIMATOR_PATTERNS:
            for match in re.finditer(pattern, self.source_code):
                matched_text = match.group(0)
                # Check if it's an alias
                if 'LR' in matched_text and 'LR' in estimator_aliases:
                    self.ml_estimators.add(estimator_aliases['LR'])
                elif 'KMeans' in matched_text:
                    self.ml_estimators.add('KMeans')
                elif 'LogisticRegression' in matched_text:
                    self.ml_estimators.add('LogisticRegression')
                elif 'LinearRegression' in matched_text:
                    self.ml_estimators.add('LinearRegression')
                elif 'GBTClassifier' in matched_text:
                    self.ml_estimators.add('GBTClassifier')
                elif 'RandomForestClassifier' in matched_text:
                    self.ml_estimators.add('RandomForestClassifier')
                elif 'ALS' in matched_text:
                    self.ml_estimators.add('ALS')
                elif 'DecisionTreeClassifier' in matched_text:
                    self.ml_estimators.add('DecisionTreeClassifier')
                elif 'NaiveBayes' in matched_text:
                    self.ml_estimators.add('NaiveBayes')
                elif 'PCA' in matched_text:
                    self.ml_estimators.add('PCA')
                elif 'LDA' in matched_text:
                    self.ml_estimators.add('LDA')
        
        # Also check import statements for direct estimator names
        for line in import_lines:
            for est_name in ['KMeans', 'LogisticRegression', 'LinearRegression', 
                            'GBTClassifier', 'RandomForestClassifier', 'ALS',
                            'DecisionTreeClassifier', 'NaiveBayes', 'PCA', 'LDA']:
                if est_name in line:
                    self.ml_estimators.add(est_name)
        
        # UDF definitions
        self.udf_defs = self._count_pattern(UDF_PATTERNS)
        
        # Broadcast variables
        self.broadcast_vars = self._count_pattern(BROADCAST_PATTERNS)
    
    def summary(self):
        """Return summary dictionary."""
        actions_reuse = max(self.actions_by_var.values()) if self.actions_by_var else 0
        
        return {
            # Caching / memory signals
            "caches": self.caches,
            "persists": self.persists,
            "unpersists": self.unpersists,
            "cache_storage_levels": dict(self.cache_storage_levels),
            
            # Reuse & iteration
            "actions_total": self.actions_total,
            "actions_by_df": dict(self.actions_by_var),  # Using same key name as PySpark version
            "actions_reuse_max_on_single_df": actions_reuse,
            "actions_in_loops": self.actions_in_loops,
            "iterative_loops": self.iterative_loops,
            "fit_calls": self.fit_calls,
            
            # Expensive transforms
            "sorts": self.sorts,
            "joins": self.joins,
            "broadcast_joins": self.broadcast_joins,
            "repartitions": self.repartitions,
            "coalesces": self.coalesces,
            
            # UDFs / Broadcast vars
            "udf_defs": self.udf_defs,
            "broadcast_vars": self.broadcast_vars,
            
            # ML / Algorithm hints
            "ml_estimators_detected": sorted(list(self.ml_estimators)),
            
            # Heuristic tags
            "has_caching": (self.caches + self.persists) > 0,
            "has_heavy_shuffle_hints": (self.sorts + self.joins + self.repartitions) > 0,
            "has_iterative_training_hint": (self.fit_calls > 0) or (self.iterative_loops > 0),
            "has_repeated_actions_on_same_df": (actions_reuse >= 2),
        }


def analyze_source(src: str):
    """Analyze Scala source code and return features."""
    analyzer = ScalaSparkAnalyzer(src)
    analyzer.analyze()
    return analyzer.summary()


def extract_snippets(source_code: str, max_lines: int = 200):
    """
    Extract code snippets around key operations (cache, persist, join, sort, fit, loops).
    Returns a string with relevant code snippets (≤ max_lines total).
    """
    lines = source_code.split('\n')
    snippet_lines = set()
    
    # Find lines with key operations
    key_patterns = [
        (r'\.cache\s*', 'cache'),
        (r'\.persist\s*', 'persist'),
        (r'\.unpersist\s*', 'unpersist'),
        (r'\.join\s*\(', 'join'),
        (r'\.orderBy\s*\(', 'sort'),
        (r'\.sort\s*\(', 'sort'),
        (r'\.fit\s*\(', 'fit'),
        (r'for\s*\(', 'loop'),
        (r'for\s+\w+\s+<-', 'loop'),
        (r'while\s*\(', 'loop'),
    ]
    
    key_line_indices = []
    for i, line in enumerate(lines):
        for pattern, op_type in key_patterns:
            if re.search(pattern, line):
                key_line_indices.append((i, op_type))
                break
    
    # Extract context around key lines (15 lines before and after)
    context_size = 15
    for line_idx, op_type in key_line_indices:
        start = max(0, line_idx - context_size)
        end = min(len(lines), line_idx + context_size + 1)
        for i in range(start, end):
            snippet_lines.add(i)
    
    # Convert to sorted list and extract
    snippet_indices = sorted(snippet_lines)
    
    # Limit total lines
    if len(snippet_indices) > max_lines:
        # Keep first max_lines
        snippet_indices = snippet_indices[:max_lines]
    
    # Build snippet string with line numbers
    snippets = []
    for idx in snippet_indices:
        snippets.append(f"{idx+1:4d}| {lines[idx]}")
    
    return '\n'.join(snippets)


def main():
    if len(sys.argv) != 2:
        print("Usage: python scala_static_features.py path/to/job.scala", file=sys.stderr)
        sys.exit(2)
    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    features = analyze_source(src)
    print(json.dumps(features, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

