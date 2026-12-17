#!/usr/bin/env python3
"""Recompute the recent REEMap point estimates from archived predictions."""

import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

SEEDS = (42, 123, 271, 811, 2027)
FULL_MODELS = {"canadian": (0,), "broad": SEEDS, "enriched": SEEDS}
SUPERVISION_ARMS = {
    "matched_mlm": SEEDS,
    "mineral_multitask": SEEDS,
    "canadian_frozen": (42,),
    "regional_frozen": (42,),
}
PRIMARY = "fresh_test"


def rows(read, name):
    return list(csv.DictReader(io.StringIO(read(name), newline="")))


def by_split(predictions):
    splits = defaultdict(list)
    for row in predictions:
        splits[row["split"]].append(row)
    return splits


def scores(predictions):
    if not predictions:
        raise ValueError("No predictions to score")
    counts = Counter(row["gold"] for row in predictions)
    hits = Counter(row["gold"] for row in predictions if row["gold"] == row["prediction"])
    micro = sum(hits.values()) / len(predictions)
    macro = mean(hits[mineral] / count for mineral, count in counts.items())
    return micro, macro


def check(label, actual, recorded):
    if not math.isclose(actual, float(recorded), rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"{label}: recomputed {actual}, archived {recorded}")


def print_score(label, pair, size):
    micro, macro = pair
    print(f"  {label:<38s} {100 * macro:7.2f} {100 * micro:7.2f} {size:7d}")


def section(title):
    print(f"\n{title}")
    print(f"  {'Condition':<38s} {'Macro %':>7s} {'Micro %':>7s} {'Runs':>7s}")


def verify_full_corpus(read):
    archive = rows(read, "full_corpus/seed_scores.csv")
    metrics = {}
    for model, seeds in FULL_MODELS.items():
        for seed in seeds:
            name = "canadian.csv" if model == "canadian" else f"{model}_{seed}/predictions.csv"
            predictions = by_split(rows(read, f"full_corpus/{name}"))
            for split, probes in predictions.items():
                metrics[model, seed, split] = scores(probes)
    expected = {(row["model"], int(row["seed"]), row["split"]) for row in archive}
    if expected != metrics.keys():
        raise ValueError("Full-corpus predictions and archived score rows differ")
    for row in archive:
        key = (row["model"], int(row["seed"]), row["split"])
        micro, macro = metrics[key]
        check(f"Full corpus {key} micro", micro, row["micro"])
        check(f"Full corpus {key} macro", macro, row["macro"])

    section("Full corpus, fresh DOI holdout")
    summaries = {}
    for model, seeds in FULL_MODELS.items():
        summaries[model] = tuple(mean(values) for values in zip(*(metrics[model, seed, PRIMARY] for seed in seeds)))
        print_score(model, summaries[model], len(seeds))
    for row in rows(read, "full_corpus/comparisons.csv"):
        split, first, second = row["split"], row["first"], row["second"]
        first_macro = mean(metrics[first, seed, split][1] for seed in FULL_MODELS[first])
        second_macro = mean(metrics[second, seed, split][1] for seed in FULL_MODELS[second])
        delta = 100 * (first_macro - second_macro)
        check(f"Full corpus difference {split}, {first} vs {second}", delta, row["macro_difference_pp"])
        if (split, first, second) == (PRIMARY, "enriched", "broad"):
            low = float(row["document_bootstrap_low_pp"])
            high = float(row["document_bootstrap_high_pp"])
            print(f"  Enriched minus broad: {delta:+.2f} pp (archived 95% DOI bootstrap: [{low:.2f}, {high:.2f}])")


def verify_mineral_supervision(read):
    archive = rows(read, "mineral_supervision/scores.csv")
    metrics = {}
    for arm, seeds in SUPERVISION_ARMS.items():
        for seed in seeds:
            predictions = by_split(rows(read, f"mineral_supervision/{arm}_{seed}/predictions.csv"))
            for split, probes in predictions.items():
                metrics[arm, str(seed), split] = scores(probes)
                if arm == "matched_mlm" and seed == 42:
                    monazite = scores([{**row, "prediction": "monazite"} for row in probes])
                    metrics["always_monazite", "", split] = monazite
                    # The run protocol's training-majority mineral was also monazite.
                    metrics["training_majority", "", split] = monazite
    expected = {(row["arm"], row["seed"], row["split"]) for row in archive}
    if expected != metrics.keys():
        raise ValueError("Mineral-supervision predictions and archived score rows differ")
    for row in archive:
        key = (row["arm"], row["seed"], row["split"])
        micro, macro = metrics[key]
        check(f"Mineral supervision {key} micro", micro, row["micro_accuracy"])
        check(f"Mineral supervision {key} macro", macro, row["macro_accuracy"])

    section("Mineral supervision, fresh DOI holdout")
    for arm, seeds in SUPERVISION_ARMS.items():
        print_score(arm, tuple(mean(values) for values in zip(*(metrics[arm, str(seed), PRIMARY] for seed in seeds))), len(seeds))
    report = json.loads(read("mineral_supervision/primary_result.json"))
    deltas = []
    for seed in SEEDS:
        control = metrics["matched_mlm", str(seed), PRIMARY]
        treatment = metrics["mineral_multitask", str(seed), PRIMARY]
        deltas.append(tuple(b - a for a, b in zip(control, treatment)))
    micro, macro = (mean(values) for values in zip(*deltas))
    check("Matched mineral-supervision micro difference", micro, report["mean_micro_delta"])
    check("Matched mineral-supervision macro difference", macro, report["mean_macro_delta"])
    print(f"  Multitask minus matched MLM: {100 * macro:+.2f} pp macro, {100 * micro:+.2f} pp micro")


def verify_hosted_models(read):
    predictions = defaultdict(list)
    for row in rows(read, "hosted_models/predictions.csv"):
        predictions[row["model"], row["condition"]].append(row)
    archive = [row for row in rows(read, "hosted_models/scores.csv") if row["complete"].lower() == "true"]
    expected = {(row["model"], row["condition"]) for row in archive}
    if not expected or expected != predictions.keys():
        raise ValueError("Hosted predictions and completed archived score rows differ")
    print("\nHosted models, completed conditions")
    print(f"  {'Model / Condition':<54s} {'Macro %':>7s} {'Micro %':>7s} {'Invalid':>7s}")
    for row in archive:
        key = (row["model"], row["condition"])
        probes = predictions[key]
        micro, macro = scores(probes)
        invalid = sum(probe["prediction"] == "INVALID" for probe in probes)
        check(f"Hosted model {key} number scored", len(probes), row["expected"])
        check(f"Hosted model {key} number invalid", invalid, row["invalid"])
        check(f"Hosted model {key} micro", micro, row["micro"])
        check(f"Hosted model {key} macro", macro, row["macro"])
        print(f"  {' / '.join(key):<54s} {100 * macro:7.2f} {100 * micro:7.2f} {invalid:7d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(__file__).resolve().parents[1] / "data" / "REEMap_Reproducibility.zip"
    parser.add_argument("--data", type=Path, default=default_data, help="Path to the results ZIP or its extracted root")
    args = parser.parse_args()
    with ExitStack() as stack:
        if args.data.is_dir():
            def read(name):
                return (args.data / name).read_text(encoding="utf-8")
        else:
            archive = stack.enter_context(ZipFile(args.data))
            def read(name):
                return archive.read(name).decode("utf-8")
        verify_full_corpus(read)
        verify_mineral_supervision(read)
        verify_hosted_models(read)
    print("\nAll recomputed point estimates match the archived results.")


if __name__ == "__main__":
    main()
