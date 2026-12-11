"""Recompute the article-paired sensitivity analysis from the bundled prediction tables or original GeoREE ZIP.

Usage:
    python scripts/paired_concept_bootstrap.py data data/article_bootstrap.csv
"""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def compute(archive_path):
    articles_name = "strict_concept_predictions.csv"
    baseline_name = "27_concept_baseline_predictions.csv"
    if archive_path.is_dir():
        predictions = pd.read_csv(archive_path / articles_name)
        baselines = pd.read_csv(archive_path / baseline_name)
    else:
        with ZipFile(archive_path) as archive:
            with archive.open(articles_name) as rows:
                predictions = pd.read_csv(rows)
            with archive.open(baseline_name) as rows:
                baselines = pd.read_csv(rows)

    transfers = ["Australia_to_USA", "USA_to_Australia"]
    predictions = predictions[predictions["fold"].isin(transfers)].copy()
    if predictions.duplicated(["doi", "model", "fold"]).any():
        raise ValueError("Duplicate article, model and fold rows")
    if baselines.duplicated(["doi", "model"]).any():
        raise ValueError("Duplicate article and baseline rows")
    expected_articles = set(baselines["doi"])
    for _, subset in predictions.groupby(["fold", "model"]):
        if set(subset["doi"]) != expected_articles:
            raise ValueError("Unequal article sets")
    predictions["model"] = predictions["model"].str.replace(
        r"_seed(?:42|123)$", "", regex=True
    )
    all_rows = pd.concat([predictions, baselines], ignore_index=True)
    if all_rows.groupby("doi")["gold"].nunique().max() != 1:
        raise ValueError("Conflicting article labels")
    correct = all_rows.pivot_table(
        index=["gold", "doi"], columns="model", values="correct", aggfunc="mean"
    ).sort_index()
    if correct.isna().any().any():
        raise ValueError("Missing reference or model predictions")
    labels = correct.index.get_level_values("gold")
    class_indices = [np.flatnonzero(labels == label) for label in sorted(set(labels))]
    rng = np.random.default_rng(42)
    n_draws = 10000
    draws = [
        rng.choice(indices, (n_draws, len(indices)), replace=True)
        for indices in class_indices
    ]
    results = []
    for encoder in ["BGE_M3", "Qwen3"]:
        model = encoder + "_concept"
        for reference in [encoder + "_anchor", "TFIDF_logistic"]:
            difference = (correct[model] - correct[reference]).to_numpy()
            point = np.mean([difference[indices].mean() for indices in class_indices])
            sampled = np.mean([difference[ix].mean(axis=1) for ix in draws], axis=0)
            low, high = np.quantile(sampled, [0.025, 0.975])
            results.append(
                dict(model=model, reference=reference, articles=len(correct),
                     draws=n_draws, difference_pp=100 * point,
                     ci95_low_pp=100 * low, ci95_high_pp=100 * high)
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compute(args.archive).to_csv(args.output, index=False, float_format="%.6f")
