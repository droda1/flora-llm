#!/usr/bin/env python3
"""Generate plots from classifier results in tests/result."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

_mpl_config_dir = Path(__file__).resolve().parent.parent / ".tmp" / "mpl"
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir))

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
    }
)


def load_json_results(path: Path, source: str) -> pd.DataFrame:
    data = json.loads(path.read_text())
    rows = []
    for job_name, payload in data.items():
        policy = payload.get("policy") or {}
        rows.append(
            {
                "job_name": job_name,
                "class": payload.get("class"),
                "confidence": payload.get("confidence"),
                "signals": payload.get("signals") or [],
                "risk_flags": payload.get("risk_flags") or [],
                "needs_review": policy.get("needs_review"),
                "source": source,
            }
        )
    return pd.DataFrame(rows)


def _split_signals(raw: str) -> list[str]:
    parts = [p.strip() for p in raw.split(";")]
    return [p for p in parts if p]


def load_csv_results(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["source"] = source
    if "signals" in df.columns:
        df["signals"] = df["signals"].fillna("").apply(_split_signals)
    else:
        df["signals"] = [[] for _ in range(len(df))]
    if "risk_flags" in df.columns:
        df["risk_flags"] = df["risk_flags"].fillna("").apply(_split_signals)
    else:
        df["risk_flags"] = [[] for _ in range(len(df))]
    if "needs_review" in df.columns:
        df["needs_review"] = df["needs_review"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
    return df


def _save_plot(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    pivot = df.groupby(["source", "class"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    pivot = pivot.reindex(columns=sorted(pivot.columns))
    pivot.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#1f77b4", "#ff7f0e"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_title("Class Distribution by Source")
    ax.set_xlabel("Source")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(title="Class", loc="upper left")
    _save_plot(fig, out_dir / "class_distribution.png")


def plot_confidence_histogram(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for source, group in df.groupby("source"):
        ax.hist(group["confidence"].dropna(), bins=10, alpha=0.6, label=source)
    ax.set_title("Confidence Histogram by Source")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Frequency")
    ax.legend()
    _save_plot(fig, out_dir / "confidence_histogram.png")


def plot_needs_review(df: pd.DataFrame, out_dir: Path) -> None:
    counts = (
        df.groupby(["source", "needs_review"]).size().unstack(fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Needs Review Counts by Source")
    ax.set_xlabel("Source")
    ax.set_ylabel("Count")
    ax.legend(title="Needs Review")
    _save_plot(fig, out_dir / "needs_review.png")


def _flatten(items: Iterable[list[str]]) -> list[str]:
    flat: list[str] = []
    for item in items:
        flat.extend(item)
    return flat


def plot_top_signals(df: pd.DataFrame, out_dir: Path, top_n: int = 5) -> None:
    sources = list(df["source"].unique())
    fig, axes = plt.subplots(
        nrows=len(sources),
        ncols=1,
        figsize=(7.5, 2.8 * len(sources)),
    )
    if len(sources) == 1:
        axes = [axes]
    for ax, source in zip(axes, sources):
        signals = _flatten(df.loc[df["source"] == source, "signals"].tolist())
        if not signals:
            ax.set_axis_off()
            ax.set_title(f"No signals ({source})")
            continue
        series = pd.Series(signals).value_counts().head(top_n)
        series.sort_values().plot(kind="barh", ax=ax)
        ax.set_title(f"Top Signals ({source})")
        ax.set_xlabel("Count")
    _save_plot(fig, out_dir / "top_signals.png")


def plot_top_signals_single(
    df: pd.DataFrame, out_dir: Path, source: str = "full_code", top_n: int = 5
) -> None:
    subset = df.loc[df["source"] == source]
    if subset.empty:
        source = str(df["source"].iloc[0])
        subset = df.loc[df["source"] == source]

    signals = _flatten(subset["signals"].tolist())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    if not signals:
        ax.set_axis_off()
        ax.set_title(f"No signals ({source})")
        _save_plot(fig, out_dir / "top_signals_single.png")
        return

    series = pd.Series(signals).value_counts().head(top_n)
    series.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(f"Top Signals ({source})")
    ax.set_xlabel("Count")
    _save_plot(fig, out_dir / "top_signals_full_code.png")


def build_dataset(results_dir: Path) -> pd.DataFrame:
    frames = []
    json_map = {
        "classification_features_only.json": "features_only",
        "classification_features_snippets.json": "features_snippets",
    }
    for filename, source in json_map.items():
        path = results_dir / filename
        if path.exists():
            frames.append(load_json_results(path, source))
    csv_path = results_dir / "classification_full_code.csv"
    if csv_path.exists():
        frames.append(load_csv_results(csv_path, "full_code"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate plots from classifier results in tests/result"
    )
    parser.add_argument(
        "--results-dir",
        default="tests/result",
        help="Directory containing classification results",
    )
    parser.add_argument(
        "--out-dir",
        default="tests/result/plots",
        help="Directory to write plot images",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)

    df = build_dataset(results_dir)
    if df.empty:
        raise SystemExit(f"No results found in {results_dir}")

    plot_class_distribution(df, out_dir)
    plot_confidence_histogram(df, out_dir)
    plot_needs_review(df, out_dir)
    plot_top_signals(df, out_dir)
    plot_top_signals_single(df, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
