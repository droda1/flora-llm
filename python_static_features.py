#!/usr/bin/env python3
"""
pyspark_static_features.py
Static feature extractor for PySpark jobs (Flora-style A/B signals).

Usage:
  python pyspark_static_features.py path/to/job.py

Outputs a JSON dict with features inferred from the code.
"""

import ast
import json
import sys
from collections import defaultdict

SPARK_DF_CONSTRUCTORS = {
    # Common DataFrame sources
    ("spark", "read"), ("spark", "table"), ("spark", "range"),
    ("spark", "sql"), ("spark", "createDataFrame"),
}
RDD_CONSTRUCTORS = {
    ("spark", "sparkContext"),  # sc.parallelize via spark.sparkContext
}
DF_TRANSFORMS = {
    # Common DF transforms that return a DF
    "select", "filter", "where", "withColumn", "drop", "distinct",
    "groupBy", "agg", "join", "union", "unionByName", "repartition", "coalesce",
    "orderBy", "sort", "sortWithinPartitions", "sample", "withWatermark",
    "dropDuplicates", "explode", "na", "stat",
}
RDD_TRANSFORMS = {
    "map", "flatMap", "filter", "reduceByKey", "groupByKey", "join",
    "leftOuterJoin", "rightOuterJoin", "fullOuterJoin", "cogroup",
    "coalesce", "repartition", "sortBy", "sortByKey",
}

DF_ACTIONS = {
    # DF actions
    "collect", "count", "show", "take", "head", "foreach", "foreachPartition",
    # Writes are actions too
    ("write", None),  # any .write.<format>().save()
}

RDD_ACTIONS = {
    "collect", "count", "take", "top", "reduce", "foreach", "foreachPartition",
    "saveAsTextFile", "saveAsSequenceFile", "saveAsObjectFile",
}

CACHE_METHODS = {"cache", "persist", "unpersist"}
SORT_METHODS = {"orderBy", "sort", "sortBy", "sortByKey", "sortWithinPartitions"}
JOIN_METHODS = {"join", "leftOuterJoin", "rightOuterJoin", "fullOuterJoin", "cogroup"}
SHUFFLE_HINTS = {"repartition"}
COALESCE_HINTS = {"coalesce"}

ML_ESTIMATORS_HINTS = {
    # Common MLlib / Spark ML classes by name
    "KMeans", "LogisticRegression", "LinearRegression", "GBTClassifier",
    "RandomForestClassifier", "ALS", "DecisionTreeClassifier",
    "NaiveBayes", "PCA", "LDA", "IsotonicRegression",
}

UDF_HINT_NAMES = {"udf", "pandas_udf"}
BROADCAST_FUNC_NAMES = {"broadcast"}  # from pyspark.sql.functions import broadcast
SC_BROADCAST_ATTR = ("spark", "sparkContext", "broadcast")  # spark.sparkContext.broadcast

STORAGE_LEVEL_NAMES = {
    "MEMORY_ONLY", "MEMORY_ONLY_SER", "MEMORY_AND_DISK", "MEMORY_AND_DISK_SER",
    "DISK_ONLY", "DISK_ONLY_2", "OFF_HEAP"
}

class SparkAnalyzer(ast.NodeVisitor):
    def __init__(self):
        super().__init__()
        # Track variables that *likely* refer to DataFrames or RDDs
        self.df_vars = set()
        self.rdd_vars = set()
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
        self.actions_by_df = defaultdict(int)  # df var -> count of actions
        self.actions_in_loops = 0

        self.ml_estimators = set()
        self.iterative_loops = 0  # loops that likely repeat compute/fit or repeated actions
        self.fit_calls = 0

        self.udf_defs = 0
        self.broadcast_vars = 0

        # Imports context
        self.imported_names = {}  # local name -> fully qualified hint (for udf/broadcast)
        # Stack to detect whether we're inside a loop
        self.loop_depth = 0

    # ---------- Helpers ----------
    def _name_of(self, node):
        """Return dotted name for Attribute/Name, e.g., spark.read.csv -> ('spark','read','csv')."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        else:
            return None
        return tuple(reversed(parts))

    def _is_df_action(self, call):
        """
        Heuristic: action if Attribute whose attr in DF_ACTIONS OR a .write.<...>
        """
        if isinstance(call.func, ast.Attribute):
            attr = call.func.attr
            base = call.func.value
            # direct actions like df.count()
            if attr in DF_ACTIONS:
                df_name = self._base_df_name(base)
                return True, df_name
            # .write.<format>().save()
            if attr in {"save", "saveAsTable", "insertInto", "saveMode"}:
                # base might be like df.write.format("...").m   ode("..."), so unwind to the first base
                df_name = self._df_name_from_write_chain(base)
                return True, df_name
            # .show(n)
            if attr == "show":
                df_name = self._base_df_name(base)
                return True, df_name
        return False, None

    def _df_name_from_write_chain(self, node):
        # Walk back attribute/value chain until you hit something that's likely a DF
        # e.g., (((df.write).format()).mode()).save()
        while isinstance(node, ast.Call):
            node = node.func if isinstance(node.func, ast.Attribute) else node.func
            node = node.value if isinstance(node, ast.Attribute) else node
        # Now node might be Attribute(Name('df'), 'write') or Name(...)
        if isinstance(node, ast.Attribute) and node.attr == "write":
            return self._base_df_name(node.value)
        return self._base_df_name(node)

    def _base_df_name(self, node):
        """Return var name if node looks like a df var (Name) or a chain on a df var."""
        # e.g., df, df.cache(), df.filter(...), df.repartition(...).count()
        while isinstance(node, ast.Call):
            node = node.func if isinstance(node.func, ast.Attribute) else node.func
            node = node.value if isinstance(node, ast.Attribute) else node
        if isinstance(node, ast.Attribute):
            node = node.value
        if isinstance(node, ast.Name):
            return node.id
        return None

    def _mark_df_like(self, target_name):
        if target_name:
            self.df_vars.add(target_name)

    def _mark_rdd_like(self, target_name):
        if target_name:
            self.rdd_vars.add(target_name)

    def _is_storage_level(self, node):
        # Matches StorageLevel.X or bare X if imported
        if isinstance(node, ast.Attribute):
            name = self._name_of(node)
            if name and name[-1] in STORAGE_LEVEL_NAMES:
                return name[-1]
        if isinstance(node, ast.Name):
            if node.id in STORAGE_LEVEL_NAMES:
                return node.id
        return None

    # ---------- Import tracking ----------
    def visit_ImportFrom(self, node: ast.ImportFrom):
        mod = node.module or ""
        for alias in node.names:
            asname = alias.asname or alias.name
            fq = f"{mod}.{alias.name}".strip(".")
            self.imported_names[asname] = fq
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            asname = alias.asname or alias.name
            self.imported_names[asname] = alias.name
        self.generic_visit(node)

    # ---------- Assign / AnnAssign ----------
    def visit_Assign(self, node: ast.Assign):
        self._handle_assignment(node.targets, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        targets = [node.target] if node.target is not None else []
        self._handle_assignment(targets, node.value)
        self.generic_visit(node)

    def _handle_assignment(self, targets, value):
        # Determine if value is likely a DF or RDD constructor/transform
        target_names = [t.id for t in targets if isinstance(t, ast.Name)]
        # Constructors: spark.read..., spark.sql(...), spark.table(...), spark.range(...)
        if isinstance(value, ast.Call):
            callee = value.func
            name_tuple = self._name_of(callee)
            # spark.read.csv(...) etc -> DF
            if isinstance(callee, ast.Attribute):
                # Detect spark.read.*, spark.sql, spark.table, spark.range
                if name_tuple and (
                    name_tuple[:2] in SPARK_DF_CONSTRUCTORS or
                    name_tuple[:1] == ("spark",) and name_tuple[1] in {"sql", "table", "range", "createDataFrame"}
                ):
                    for n in target_names:
                        self._mark_df_like(n)
                # DF transform chains: df.xxx().yyy()
                base_name = self._base_df_name(callee.value)
                if base_name and (callee.attr in DF_TRANSFORMS or callee.attr in CACHE_METHODS):
                    for n in target_names:
                        self._mark_df_like(n)
                # RDD constructs (rare in PySpark nowadays)
                if name_tuple and name_tuple[:2] in RDD_CONSTRUCTORS:
                    for n in target_names:
                        self._mark_rdd_like(n)
            # Or function-style broadcast(df)
            if isinstance(callee, ast.Name):
                fname = callee.id
                fq = self.imported_names.get(fname, fname)
                if fname in UDF_HINT_NAMES or fq.endswith(".udf") or fq.endswith(".pandas_udf"):
                    # assignment from udf(...) might be a UDF handle (not a DF)
                    pass
        # Simple copy: b = a
        if isinstance(value, ast.Name) and value.id in self.df_vars:
            for n in target_names:
                self._mark_df_like(n)
        if isinstance(value, ast.Name) and value.id in self.rdd_vars:
            for n in target_names:
                self._mark_rdd_like(n)

    # ---------- Loops ----------
    def visit_For(self, node: ast.For):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_While(self, node: ast.While):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    # ---------- Calls ----------
    def visit_Call(self, node: ast.Call):
        # 1) Cache/Persist/Unpersist
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            base = node.func.value

            # Cache family
            if attr in CACHE_METHODS:
                base_name = self._base_df_name(base)
                if attr == "cache":
                    self.caches += 1
                elif attr == "persist":
                    self.persists += 1
                    # Detect storage level persist(StorageLevel.MEMORY_ONLY), persist(MEMORY_ONLY)
                    if node.args:
                        sl = self._is_storage_level(node.args[0])
                        if sl:
                            self.cache_storage_levels[sl] += 1
                elif attr == "unpersist":
                    self.unpersists += 1
                # mark DF var if we can
                if base_name:
                    self._mark_df_like(base_name)

            # Sorts
            if attr in SORT_METHODS:
                self.sorts += 1

            # Repartition / Coalesce
            if attr in SHUFFLE_HINTS:
                self.repartitions += 1
            if attr in COALESCE_HINTS:
                self.coalesces += 1

            # Joins
            if attr in JOIN_METHODS:
                self.joins += 1
                # broadcast join pattern: df.join(broadcast(df2), ...)
                for arg in node.args:
                    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name):
                        fname = arg.func.id
                        fq = self.imported_names.get(fname, fname)
                        if fname in BROADCAST_FUNC_NAMES or fq.endswith(".functions.broadcast"):
                            self.broadcast_joins += 1

            # Actions
            is_action, df_name = self._is_df_action(node)
            if is_action:
                self.actions_total += 1
                if df_name:
                    self.actions_by_df[df_name] += 1
                    self._mark_df_like(df_name)
                if self.loop_depth > 0:
                    self.actions_in_loops += 1

            # ML fit()
            if attr == "fit":
                self.fit_calls += 1
                if self.loop_depth > 0:
                    self.iterative_loops += 1

        # 2) broadcast variables via spark.sparkContext.broadcast(...)
        name_tuple = self._name_of(node.func)
        if name_tuple == SC_BROADCAST_ATTR:
            self.broadcast_vars += 1

        # 3) Detect ML estimators by constructor names
        if isinstance(node.func, ast.Name) and node.func.id in ML_ESTIMATORS_HINTS:
            self.ml_estimators.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            # e.g., pyspark.ml.classification.LogisticRegression()
            last = node.func.attr
            if last in ML_ESTIMATORS_HINTS:
                self.ml_estimators.add(last)

        # 4) UDF definitions
        if isinstance(node.func, ast.Name):
            fname = node.func.id
            fq = self.imported_names.get(fname, fname)
            if fname in UDF_HINT_NAMES or fq.endswith(".udf") or fq.endswith(".pandas_udf"):
                self.udf_defs += 1
        elif isinstance(node.func, ast.Attribute):
            # spark.udf.register(...)
            name_t = self._name_of(node.func)
            if name_t and "udf" in name_t:
                if name_t[-1] == "register" or name_t[-2:] == ("udf", "register"):
                    self.udf_defs += 1

        self.generic_visit(node)

    # ---------- Summary ----------
    def summary(self):
        actions_reuse = max(self.actions_by_df.values()) if self.actions_by_df else 0

        return {
            # Caching / memory signals
            "caches": self.caches,
            "persists": self.persists,
            "unpersists": self.unpersists,
            "cache_storage_levels": dict(self.cache_storage_levels),

            # Reuse & iteration
            "actions_total": self.actions_total,
            "actions_by_df": dict(self.actions_by_df),
            "actions_reuse_max_on_single_df": actions_reuse,
            "actions_in_loops": self.actions_in_loops,
            "iterative_loops": self.iterative_loops,   # loops around fit() or actions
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
            "ml_estimators_detected": sorted(self.ml_estimators),

            # Heuristic tags (helpful for downstream LLM prompt)
            "has_caching": (self.caches + self.persists) > 0,
            "has_heavy_shuffle_hints": (self.sorts + self.joins + self.repartitions) > 0,
            "has_iterative_training_hint": (self.fit_calls > 0) or (self.iterative_loops > 0),
            "has_repeated_actions_on_same_df": (actions_reuse >= 2),
        }

def analyze_source(src: str):
    tree = ast.parse(src)
    analyzer = SparkAnalyzer()
    analyzer.visit(tree)
    return analyzer.summary()

def main():
    if len(sys.argv) != 2:
        print("Usage: python pyspark_static_features.py path/to/job.py", file=sys.stderr)
        sys.exit(2)
    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    features = analyze_source(src)
    print(json.dumps(features, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
