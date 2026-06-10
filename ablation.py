"""
Ablation Study — Neuro-Structural Intelligence Framework
Systematically evaluates contribution of each component.

Run: python ablation.py --config configs/config.yaml
"""

import argparse
import yaml
import json
import copy
import torch
import torch.nn as nn
from pathlib import Path

from src.dataset.mri_dataset import build_dataloaders
from src.models.brain_tumour_net import BrainTumourNet
from src.utils.metrics import compute_metrics
from train import run_training


ABLATION_VARIANTS = [
    {
        "name": "Full Model (Ours)",
        "skull_strip": True,
        "clahe": True,
        "attention": "cbam",
        "mixup": True,
    },
    {
        "name": "No Skull Stripping",
        "skull_strip": False,
        "clahe": True,
        "attention": "cbam",
        "mixup": True,
    },
    {
        "name": "No CLAHE",
        "skull_strip": True,
        "clahe": False,
        "attention": "cbam",
        "mixup": True,
    },
    {
        "name": "No CBAM Attention",
        "skull_strip": True,
        "clahe": True,
        "attention": None,
        "mixup": True,
    },
    {
        "name": "No MixUp",
        "skull_strip": True,
        "clahe": True,
        "attention": "cbam",
        "mixup": False,
    },
    {
        "name": "Baseline (ResNet-50 only)",
        "skull_strip": False,
        "clahe": False,
        "attention": None,
        "mixup": False,
    },
]


def run_ablation(cfg: dict):
    results = []

    for variant in ABLATION_VARIANTS:
        print(f"\n{'='*60}")
        print(f"ABLATION: {variant['name']}")
        print("=" * 60)

        v_cfg = copy.deepcopy(cfg)
        v_cfg["training"]["epochs"] = 20  # Shorter for ablation
        v_cfg["ablation_variant"] = variant

        metrics = run_training(v_cfg, variant)
        results.append({"variant": variant["name"], **metrics})
        print(f"Result: F1={metrics.get('val_f1', 0):.4f} | Acc={metrics.get('val_accuracy', 0):.4f}")

    # Print summary table
    print(f"\n{'='*60}")
    print("ABLATION STUDY RESULTS")
    print(f"{'='*60}")
    print(f"{'Variant':<35} {'Accuracy':>10} {'F1 Macro':>10} {'ROC-AUC':>10}")
    print("-" * 65)
    for r in results:
        print(
            f"{r['variant']:<35} "
            f"{r.get('val_accuracy', 0):>10.4f} "
            f"{r.get('val_f1', 0):>10.4f} "
            f"{r.get('val_roc_auc', 0):>10.4f}"
        )

    # Save
    out_path = cfg["paths"]["metrics_dir"] + "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAblation results saved → {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    Path(cfg["paths"]["metrics_dir"]).mkdir(parents=True, exist_ok=True)
    run_ablation(cfg)
