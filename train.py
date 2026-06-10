"""
Training script — Neuro-Structural Intelligence Framework
Run: python train.py --config configs/config.yaml
"""

import argparse
import yaml
import json
import time
import random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, cohen_kappa_score
)
from tqdm import tqdm

from src.dataset.mri_dataset import build_dataloaders, BrainTumourDataset
from src.models.brain_tumour_net import BrainTumourNet, mixup_data, mixup_criterion


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred, y_proba=None):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    if y_proba is not None:
        try:
            m["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        except Exception:
            pass
    return m


def train_one_epoch(model, loader, optimizer, scheduler, criterion, scaler, device, use_mixup=True):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast():
            if use_mixup and random.random() < 0.5:
                mixed_x, y_a, y_b, lam = mixup_data(images, labels, alpha=0.2)
                logits = model(mixed_x)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    m = compute_metrics(all_labels, all_preds)
    m["loss"] = total_loss / len(loader)
    return m


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels, all_probs = 0.0, [], [], []

    for images, labels in tqdm(loader, desc="Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)
        with autocast():
            logits = model(images)
            loss = criterion(logits, labels)
        total_loss += loss.item()
        probs = torch.softmax(logits, 1).cpu().numpy()
        all_probs.append(probs)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_probs = np.vstack(all_probs)
    m = compute_metrics(all_labels, all_preds, all_probs)
    m["loss"] = total_loss / len(loader)
    return m


def run_training(cfg: dict, variant: dict = None):
    """
    Main training function. Also called by ablation.py with variant overrides.
    Returns best validation metrics.
    """
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    skull = variant["skull_strip"] if variant else cfg["data"]["preprocessing"]["skull_strip"]
    clahe = variant["clahe"] if variant else cfg["data"]["preprocessing"]["clahe"]
    use_mixup = variant["mixup"] if variant else cfg["training"]["mixup"]

    loaders = build_dataloaders(
        root_dir=cfg["paths"]["data_dir"] + "raw",
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["training"]["batch_size"],
        skull_strip=skull,
        clahe=clahe,
    )

    attention = (variant or {}).get("attention", cfg["model"]["attention"])
    model = BrainTumourNet(
        num_classes=cfg["data"]["num_classes"],
        backbone=cfg["model"]["backbone"],
        pretrained=cfg["model"]["pretrained"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    train_ds = BrainTumourDataset(cfg["paths"]["data_dir"] + "raw", split="train",
                                   skull_strip_flag=skull, clahe_flag=clahe)
    class_weights = train_ds.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg["training"]["label_smoothing"])

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    epochs = cfg["training"]["epochs"]
    scheduler = OneCycleLR(
        optimizer,
        max_lr=cfg["training"]["max_lr"],
        steps_per_epoch=len(loaders["train"]),
        epochs=epochs,
    )
    scaler = GradScaler()

    best_f1, best_metrics = 0.0, {}
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, epochs + 1):
        if epoch == model.freeze_epochs + 1:
            model.unfreeze_backbone()
            # Rebuild optimizer with all parameters
            optimizer = optim.AdamW(model.parameters(),
                                    lr=cfg["training"]["learning_rate"] * 0.1,
                                    weight_decay=cfg["training"]["weight_decay"])
            scheduler = OneCycleLR(optimizer, max_lr=cfg["training"]["max_lr"] * 0.1,
                                   steps_per_epoch=len(loaders["train"]),
                                   epochs=epochs - epoch)

        train_m = train_one_epoch(model, loaders["train"], optimizer, scheduler,
                                  criterion, scaler, device, use_mixup)
        val_m = validate(model, loaders["val"], criterion, device)

        print(f"Epoch [{epoch:02d}/{epochs}] "
              f"| Train Loss:{train_m['loss']:.4f} F1:{train_m['f1']:.4f} "
              f"| Val Loss:{val_m['loss']:.4f} F1:{val_m['f1']:.4f} "
              f"Kappa:{val_m.get('kappa',0):.4f}")

        history.append({"epoch": epoch, "train": train_m, "val": val_m})

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            best_metrics = {f"val_{k}": v for k, v in val_m.items()}
            torch.save(model.state_dict(), ckpt_dir / "best_model.pth")
            print(f"  ✓ Best F1: {best_f1:.4f}")

    Path(cfg["paths"]["metrics_dir"]).mkdir(parents=True, exist_ok=True)
    with open(cfg["paths"]["metrics_dir"] + "history.json", "w") as f:
        json.dump(history, f, indent=2)

    return best_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    Path(cfg["paths"]["metrics_dir"]).mkdir(parents=True, exist_ok=True)
    run_training(cfg)
