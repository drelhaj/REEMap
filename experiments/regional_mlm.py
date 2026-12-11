"""North America / Asia geological DistilBERT domain adaptation.

No new packages, environment or downloads required. Designed for the user's
existing Python 3.12 + PyTorch CUDA 12.8 + Transformers installation.
Run from PowerShell with python -u mega_geological_bert.py > ... 2>&1.

Train/validation/test data are existing regional text files.
The original Canadian DistilBERT is NEVER overwritten.
"""
import torch  # MUST precede NumPy/pandas in this Windows installation
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import csv
import json
import math
import random
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM

ROOT = Path(r"C:\minerals-vietnam")
ORIGINAL = ROOT / "GeoCorpus" / "models" / "Canadian_DistilBERT"
DATA = ROOT / "GeoCorpus" / "processed" / "nlp" / "regional"
OUT = ROOT / "GeoCorpus" / "nlp_experiments" / "mega_regional_dapt"
OUT.mkdir(parents=True, exist_ok=True)

REGIONS = ("Asia", "Canada", "USA")
SEEDS = (42, 123)
CONDITIONS = ("Asia", "NorthAmerica_balanced", "AllRegions_balanced")
MAX_EPOCHS = 12
MIN_EPOCHS = 3
PATIENCE = 3
TRAIN_EXAMPLES_PER_EPOCH = 11215
BATCH_SIZE = 4
GRAD_ACCUM = 8
EVAL_BATCH_SIZE = 8
MAX_LENGTH = 128
LR = 2e-5
WEIGHT_DECAY = 0.01
VAL_DESCRIPTIONS_PER_REGION = 300
MASK_RATE = 0.15
GLOBAL_SEED = 20261118

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable. Run 'python -c \"import torch; print(torch.cuda.is_available())\"' in PowerShell first.")

DEVICE = "cuda"
torch.set_num_threads(min(4, os.cpu_count() or 4))
print("Started:", datetime.now().isoformat(timespec="seconds"), flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("PyTorch:", torch.__version__, "Transformers model:", ORIGINAL, flush=True)
print("Output:", OUT, flush=True)

for required in [ORIGINAL / "config.json", ORIGINAL / "pytorch_model.bin"]:
    if not required.exists():
        raise FileNotFoundError(f"Missing original model file: {required}")


def read_lines(region, split):
    path = DATA / f"{region}_{split}.txt"
    if not path.exists():
        raise FileNotFoundError(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Empty text file: {path}")
    return lines


corpora = {r: {s: read_lines(r, s) for s in ("train", "validation", "test")} for r in REGIONS}
for r in REGIONS:
    print(f"{r}: train={len(corpora[r]['train'])}, val={len(corpora[r]['validation'])}, test={len(corpora[r]['test'])}", flush=True)

tokenizer = AutoTokenizer.from_pretrained(ORIGINAL, local_files_only=True)
assert tokenizer.mask_token_id is not None, "Model must support MLM."

# Hold the same validation sample and masking positions across all runs.
validation_texts = {}
for region in REGIONS:
    pool = corpora[region]["validation"]
    rng = random.Random(GLOBAL_SEED + REGIONS.index(region))
    validation_texts[region] = rng.sample(pool, min(VAL_DESCRIPTIONS_PER_REGION, len(pool)))


def encode(texts):
    return tokenizer(texts, padding=True, truncation=True,
                     max_length=MAX_LENGTH, return_special_tokens_mask=True,
                     return_tensors="pt")


def masked_inputs(encoded, generator, training=False):
    ids = encoded["input_ids"].clone()
    valid = encoded["attention_mask"].bool() & ~encoded["special_tokens_mask"].bool()
    selected = (torch.rand(ids.shape, generator=generator) < MASK_RATE) & valid
    for i in range(ids.shape[0]):
        if not selected[i].any():
            positions = torch.where(valid[i])[0]
            if len(positions):
                j = torch.randint(len(positions), (1,), generator=generator).item()
                selected[i, positions[j]] = True
    labels = ids.clone()
    labels[~selected] = -100
    if training:
        probabilities = torch.rand(ids.shape, generator=generator)
        mask_replacement = selected & (probabilities < 0.8)
        random_replacement = selected & (probabilities >= 0.8) & (probabilities < 0.9)
        ids[mask_replacement] = tokenizer.mask_token_id
        rand_ids = torch.randint(len(tokenizer), ids.shape, generator=generator)
        ids[random_replacement] = rand_ids[random_replacement]
    else:
        ids[selected] = tokenizer.mask_token_id
    return ids, labels, selected


def evaluate(model, texts, region, split, return_docs=False):
    """Fixed mask seed for each region/split; identical across checkpoints."""
    model.eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(GLOBAL_SEED + 1000 * REGIONS.index(region) + (0 if split == "validation" else 100000))
    total_loss, total_correct, total_masked = 0., 0, 0
    doc_rows = []
    with torch.inference_mode():
        for start in range(0, len(texts), EVAL_BATCH_SIZE):
            batch = texts[start:start + EVAL_BATCH_SIZE]
            encoded = encode(batch)
            ids, labels, mask = masked_inputs(encoded, generator, training=False)
            outputs = model(input_ids=ids.to(DEVICE), attention_mask=encoded["attention_mask"].to(DEVICE))
            per_token_loss = F.cross_entropy(
                outputs.logits.reshape(-1, outputs.logits.shape[-1]),
                labels.to(DEVICE).reshape(-1), ignore_index=-100,
                reduction="none"
            ).reshape(ids.shape)
            predictions = outputs.logits.argmax(-1)
            correct = (predictions == encoded["input_ids"].to(DEVICE)) & mask.to(DEVICE)
            total_loss += per_token_loss.sum().item()
            total_correct += int(correct.sum().item())
            total_masked += int(mask.sum().item())
            if return_docs:
                counts = mask.sum(dim=1).tolist()
                sums = per_token_loss.sum(dim=1).cpu().tolist()
                hits = correct.sum(dim=1).cpu().tolist()
                for i, (n, loss_sum, hit) in enumerate(zip(counts, sums, hits)):
                    doc_rows.append({"region": region, "document_index": start+i,
                                     "masked_tokens": int(n), "loss_sum": float(loss_sum),
                                     "mean_loss": float(loss_sum / max(n, 1)),
                                     "correct_tokens": int(hit),
                                     "masked_accuracy": float(hit / max(n, 1))})
    mean_loss = total_loss / max(total_masked, 1)
    metrics = {"region": region, "split": split, "descriptions": len(texts),
               "masked_tokens": total_masked, "mlm_loss": mean_loss,
               "masked_accuracy": total_correct / max(total_masked, 1),
               "masked_perplexity": float(math.exp(min(mean_loss, 50)))}
    return metrics, doc_rows


def sample_epoch(condition, seed, epoch):
    rng = random.Random(seed * 1000 + epoch)
    n = TRAIN_EXAMPLES_PER_EPOCH
    if condition == "Asia":
        pool = corpora["Asia"]["train"]
        if len(pool) >= n:
            return rng.sample(pool, n)
        return rng.choices(pool, k=n)
    if condition == "NorthAmerica_balanced":
        allocations = [("USA", n // 2), ("Canada", n - n // 2)]
    elif condition == "AllRegions_balanced":
        allocations = [("Asia", n // 3), ("Canada", n // 3),
                       ("USA", n - 2 * (n // 3))]
    else:
        raise ValueError(condition)
    texts = []
    for region, k in allocations:
        pool = corpora[region]["train"]
        # Canada necessarily repeats texts, explicitly documented in config.
        texts.extend(rng.sample(pool, k) if k <= len(pool) else rng.choices(pool, k=k))
    rng.shuffle(texts)
    return texts


def selection_metric(condition, validation_metrics):
    vals = {row["region"]: row["mlm_loss"] for row in validation_metrics}
    if condition == "Asia":
        return vals["Asia"]
    if condition == "NorthAmerica_balanced":
        return (vals["Canada"] + vals["USA"]) / 2
    return sum(vals.values()) / 3


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


config = {"base_model": str(ORIGINAL), "data_dir": str(DATA),
          "conditions": CONDITIONS, "seeds": SEEDS, "max_epochs": MAX_EPOCHS,
          "min_epochs": MIN_EPOCHS, "patience": PATIENCE,
          "train_examples_per_epoch": TRAIN_EXAMPLES_PER_EPOCH,
          "batch_size": BATCH_SIZE, "gradient_accumulation": GRAD_ACCUM,
          "max_length": MAX_LENGTH, "learning_rate": LR,
          "weight_decay": WEIGHT_DECAY, "validation_descriptions_per_region": VAL_DESCRIPTIONS_PER_REGION,
          "validation_selection": "Asia loss for Asia; mean Canada/USA loss for NorthAmerica; mean 3-region loss for AllRegions",
          "evaluation": "fixed 15% masked tokens; all replaced by [MASK] at evaluation",
          "training_corruption": "80% MASK / 10% random / 10% unchanged",
          "caveats": ["Canadian training text may overlap source material", "OpenMindat locality descriptions are not independent map-unit descriptions",
                      "Canada is oversampled with replacement in balanced training", "No prospectivity prediction is evaluated here"]}
save_json(OUT / "experiment_config.json", config)

# Baseline validation and test evaluation is done once; no adaptation involved.
baseline_metrics_path = OUT / "original_test_metrics.csv"
if not baseline_metrics_path.exists():
    print("\nEvaluating ORIGINAL checkpoint on held-out test sets...", flush=True)
    original = AutoModelForMaskedLM.from_pretrained(ORIGINAL, local_files_only=True,
                                                   use_safetensors=False).to(DEVICE)
    base_results, base_docs = [], []
    for region in REGIONS:
        metric, docs = evaluate(original, corpora[region]["test"], region, "test", return_docs=True)
        metric.update(model="Canadian_original", condition="original", seed=-1, selected_epoch=0)
        base_results.append(metric)
        for d in docs:
            d.update(model="Canadian_original", condition="original", seed=-1)
        base_docs.extend(docs)
        print("Original", region, f"loss={metric['mlm_loss']:.4f}, accuracy={metric['masked_accuracy']:.2%}", flush=True)
    pd.DataFrame(base_results).to_csv(baseline_metrics_path, index=False)
    pd.DataFrame(base_docs).to_csv(OUT / "original_test_document_losses.csv", index=False)
    del original
    torch.cuda.empty_cache()

all_test_metrics = list(pd.read_csv(baseline_metrics_path).to_dict("records"))

for condition in CONDITIONS:
    for seed in SEEDS:
        name = f"{condition}_seed{seed}"
        run_dir = OUT / name
        run_dir.mkdir(exist_ok=True)
        done_path = run_dir / "completed.json"
        best_path = run_dir / "best_state.pt"
        if done_path.exists():
            print("Skipping completed run:", name, flush=True)
            metrics_path = run_dir / "test_metrics.csv"
            if metrics_path.exists():
                all_test_metrics.extend(pd.read_csv(metrics_path).to_dict("records"))
            continue
        print("\n" + "=" * 70, flush=True)
        print("TRAINING", name, "at", datetime.now().isoformat(timespec="seconds"), flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = AutoModelForMaskedLM.from_pretrained(ORIGINAL, local_files_only=True,
                                                     use_safetensors=False).to(DEVICE)
        optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda")
        history = []
        best_score = float("inf")
        best_epoch = None
        stale = 0
        started = time.monotonic()
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            examples = sample_epoch(condition, seed, epoch)
            batches = math.ceil(len(examples) / BATCH_SIZE)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(seed * 10000 + epoch)
            optimiser.zero_grad(set_to_none=True)
            total_train_loss = 0.0
            for batch_idx, start in enumerate(range(0, len(examples), BATCH_SIZE), 1):
                encoded = encode(examples[start:start+BATCH_SIZE])
                ids, labels, mask = masked_inputs(encoded, rng, training=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(input_ids=ids.to(DEVICE),
                                   attention_mask=encoded["attention_mask"].to(DEVICE),
                                   labels=labels.to(DEVICE))
                    loss = output.loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss: {name}, epoch {epoch}, batch {batch_idx}")
                # Handle final partial accumulation group without reducing its weight.
                remaining = batches - (batch_idx - 1) // GRAD_ACCUM * GRAD_ACCUM
                group_size = min(GRAD_ACCUM, remaining)
                scaler.scale(loss / group_size).backward()
                total_train_loss += loss.item()
                if batch_idx % GRAD_ACCUM == 0 or batch_idx == batches:
                    scaler.unscale_(optimiser)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimiser)
                    scaler.update()
                    optimiser.zero_grad(set_to_none=True)
                if batch_idx % 700 == 0:
                    print(f"{name} epoch {epoch}/{MAX_EPOCHS} batch {batch_idx}/{batches}", flush=True)
            val_metrics = []
            for region in REGIONS:
                metric, _ = evaluate(model, validation_texts[region], region, "validation")
                val_metrics.append(metric)
            score = selection_metric(condition, val_metrics)
            row = {"condition": condition, "seed": seed, "epoch": epoch,
                   "training_loss_mean_batch": total_train_loss / batches,
                   "selection_loss": score,
                   "asia_val_loss": next(m["mlm_loss"] for m in val_metrics if m["region"] == "Asia"),
                   "canada_val_loss": next(m["mlm_loss"] for m in val_metrics if m["region"] == "Canada"),
                   "usa_val_loss": next(m["mlm_loss"] for m in val_metrics if m["region"] == "USA"),
                   "elapsed_minutes": (time.monotonic()-started)/60}
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
            print(f"{name} epoch {epoch}: selection={score:.4f}; "
                  f"Asia={row['asia_val_loss']:.4f}, Canada={row['canada_val_loss']:.4f}, USA={row['usa_val_loss']:.4f}", flush=True)
            if score < best_score - 1e-4:
                best_score = score
                best_epoch = epoch
                stale = 0
                # Explicit torch.save avoids incompatibility with the prior Transformers save_pretrained output.
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "condition": condition, "seed": seed,
                            "best_epoch": epoch, "selection_loss": score}, best_path)
                print("Best weights saved:", best_path, flush=True)
            else:
                stale += 1
            if epoch >= MIN_EPOCHS and stale >= PATIENCE:
                print("Early stopping", name, "at epoch", epoch, flush=True)
                break
        if not best_path.exists():
            raise RuntimeError("No best weights saved for " + name)
        # Load selected weights; test data has never influenced model selection.
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(DEVICE)
        model.eval()
        test_rows = []
        for region in REGIONS:
            metric, docs = evaluate(model, corpora[region]["test"], region, "test", return_docs=True)
            metric.update(model=name, condition=condition, seed=seed, selected_epoch=best_epoch)
            test_rows.append(metric)
            for d in docs:
                d.update(model=name, condition=condition, seed=seed)
            # Store per-document losses for paired confidence intervals and error analysis.
            pd.DataFrame(docs).to_csv(run_dir / f"{region}_test_document_losses.csv", index=False)
            print(f"TEST {name} {region}: loss={metric['mlm_loss']:.4f}, accuracy={metric['masked_accuracy']:.2%}", flush=True)
        pd.DataFrame(test_rows).to_csv(run_dir / "test_metrics.csv", index=False)
        all_test_metrics.extend(test_rows)
        save_json(done_path, {"condition": condition, "seed": seed, "best_epoch": best_epoch,
                              "selection_loss": best_score,
                              "finished": datetime.now().isoformat(timespec="seconds")})
        pd.DataFrame(all_test_metrics).to_csv(OUT / "all_test_metrics.csv", index=False)
        del model, optimiser, scaler
        torch.cuda.empty_cache()

results = pd.DataFrame(all_test_metrics)
results.to_csv(OUT / "all_test_metrics.csv", index=False)
print("\n" + "=" * 70, flush=True)
print("FINAL HELD-OUT TEST RESULTS (lower loss is better)", flush=True)
print(results[["model", "region", "selected_epoch", "mlm_loss", "masked_perplexity", "masked_accuracy"]].to_string(index=False), flush=True)

# Summarise variability across the two seeds (the original is shown separately).
seed_summary = (results[results["condition"] != "original"]
                .groupby(["condition", "region"], as_index=False)
                .agg(mean_test_loss=("mlm_loss", "mean"),
                     sd_test_loss=("mlm_loss", "std"),
                     mean_accuracy=("masked_accuracy", "mean"),
                     seeds=("seed", "nunique")))
seed_summary.to_csv(OUT / "two_seed_summary.csv", index=False)
print("\nTWO-SEED SUMMARY", flush=True)
print(seed_summary.to_string(index=False), flush=True)

# Paired, document-level bootstrap intervals for adapted minus original MLM loss.
# These are descriptive; geographical and parent-locality dependence remains.
try:
    original_docs = pd.read_csv(OUT / "original_test_document_losses.csv")
    paired_rows = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            name = f"{condition}_seed{seed}"
            run_dir = OUT / name
            for region in REGIONS:
                adapted_docs = pd.read_csv(run_dir / f"{region}_test_document_losses.csv")
                base = original_docs[original_docs["region"] == region]
                paired = base[["document_index", "masked_tokens", "loss_sum"]].merge(
                    adapted_docs[["document_index", "masked_tokens", "loss_sum"]],
                    on="document_index", suffixes=("_original", "_adapted"),
                    validate="one_to_one")
                if not np.array_equal(paired["masked_tokens_original"], paired["masked_tokens_adapted"]):
                    raise ValueError("Different masks in paired comparison")
                tokens = paired["masked_tokens_original"].to_numpy()
                differences = (paired["loss_sum_adapted"] - paired["loss_sum_original"]).to_numpy()
                observed = float(differences.sum() / tokens.sum())
                rng = np.random.default_rng(GLOBAL_SEED + seed + REGIONS.index(region))
                boot = np.empty(500, dtype=float)
                for j in range(len(boot)):
                    idx = rng.integers(0, len(paired), size=len(paired))
                    boot[j] = differences[idx].sum() / tokens[idx].sum()
                lo, hi = np.quantile(boot, [0.025, 0.975])
                paired_rows.append({"condition": condition, "seed": seed, "region": region,
                                    "adapted_minus_original_loss": observed,
                                    "bootstrap_95_low": float(lo), "bootstrap_95_high": float(hi),
                                    "test_documents": len(paired)})
    pd.DataFrame(paired_rows).to_csv(OUT / "paired_bootstrap_differences.csv", index=False)
    print("\nPAIRED BOOTSTRAP: negative differences favour adaptation", flush=True)
    print(pd.DataFrame(paired_rows).to_string(index=False), flush=True)
except Exception as exc:
    print("Paired bootstrap unavailable:", repr(exc), flush=True)

# Create comparison plot without relying on any additional packages.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pivot = results.pivot(index="model", columns="region", values="mlm_loss")
    ax = pivot[["Asia", "Canada", "USA"]].plot(kind="bar", figsize=(12, 6), rot=45)
    ax.set_ylabel("Masked-language-model loss (lower is better)")
    ax.set_title("Cross-regional geological DistilBERT adaptation: held-out test")
    plt.tight_layout()
    plt.savefig(OUT / "regional_test_mlm_loss.png", dpi=200)
    plt.close()
except Exception as e:
    print("Plot skipped:", repr(e), flush=True)

print("FINISHED:", datetime.now().isoformat(timespec="seconds"), flush=True)
print("Results:", OUT, flush=True)
