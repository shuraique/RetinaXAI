"""RetinaXAI Multi-Task Model Training Pipeline.

Jointly trains EfficientNet on Diabetic Retinopathy (5-class CE loss)
and Diabetic Macular Edema (binary BCE loss), with QWK & AUC tracking.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.dataset import get_dataloaders
from src.model import build_model
from src.utils import compute_classification_metrics, seed_everything


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    dr_criterion: nn.Module,
    dme_criterion: nn.Module,
    dr_weight: float,
    dme_weight: float,
    device: str,
) -> Dict[str, float]:
    """Execute one training epoch over the training dataloader."""
    model.train()
    total_loss, dr_loss_sum, dme_loss_sum = 0.0, 0.0, 0.0
    all_dr_preds, all_dr_targets = [], []
    all_dme_preds, all_dme_targets = [], []

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, dr_targets, dme_targets, _ in pbar:
        images = images.to(device)
        dr_targets = dr_targets.to(device)
        dme_targets = dme_targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        dr_logits = outputs["dr_logits"]
        dme_logits = outputs["dme_logits"]

        loss_dr = dr_criterion(dr_logits, dr_targets)
        loss_dme = dme_criterion(dme_logits, dme_targets)
        loss = (dr_weight * loss_dr) + (dme_weight * loss_dme)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        dr_loss_sum += loss_dr.item() * images.size(0)
        dme_loss_sum += loss_dme.item() * images.size(0)

        # Record predictions
        preds_dr = torch.argmax(dr_logits, dim=1).detach().cpu().numpy()
        preds_dme = (torch.sigmoid(dme_logits) >= 0.5).long().detach().cpu().numpy()

        all_dr_preds.extend(preds_dr)
        all_dr_targets.extend(dr_targets.cpu().numpy())
        all_dme_preds.extend(preds_dme)
        all_dme_targets.extend(dme_targets.cpu().numpy())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    n = len(loader.dataset)
    metrics = compute_classification_metrics(
        y_true_dr=np.array(all_dr_targets),
        y_pred_dr=np.array(all_dr_preds),
        y_true_dme=np.array(all_dme_targets),
        y_pred_dme=np.array(all_dme_preds),
    )
    metrics["loss"] = total_loss / n
    metrics["dr_loss"] = dr_loss_sum / n
    metrics["dme_loss"] = dme_loss_sum / n
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    dr_criterion: nn.Module,
    dme_criterion: nn.Module,
    dr_weight: float,
    dme_weight: float,
    device: str,
) -> Dict[str, float]:
    """Evaluate model on validation or test set."""
    model.eval()
    total_loss, dr_loss_sum, dme_loss_sum = 0.0, 0.0, 0.0
    all_dr_preds, all_dr_targets = [], []
    all_dme_preds, all_dme_targets = [], []
    all_dme_probs = []

    for images, dr_targets, dme_targets, _ in loader:
        images = images.to(device)
        dr_targets = dr_targets.to(device)
        dme_targets = dme_targets.to(device)

        outputs = model(images)
        dr_logits = outputs["dr_logits"]
        dme_logits = outputs["dme_logits"]

        loss_dr = dr_criterion(dr_logits, dr_targets)
        loss_dme = dme_criterion(dme_logits, dme_targets)
        loss = (dr_weight * loss_dr) + (dme_weight * loss_dme)

        total_loss += loss.item() * images.size(0)
        dr_loss_sum += loss_dr.item() * images.size(0)
        dme_loss_sum += loss_dme.item() * images.size(0)

        preds_dr = torch.argmax(dr_logits, dim=1).cpu().numpy()
        probs_dme = torch.sigmoid(dme_logits).cpu().numpy()
        preds_dme = (probs_dme >= 0.5).astype(int)

        all_dr_preds.extend(preds_dr)
        all_dr_targets.extend(dr_targets.cpu().numpy())
        all_dme_preds.extend(preds_dme)
        all_dme_targets.extend(dme_targets.cpu().numpy())
        all_dme_probs.extend(probs_dme)

    n = len(loader.dataset)
    metrics = compute_classification_metrics(
        y_true_dr=np.array(all_dr_targets),
        y_pred_dr=np.array(all_dr_preds),
        y_true_dme=np.array(all_dme_targets),
        y_pred_dme=np.array(all_dme_preds),
        y_prob_dme=np.array(all_dme_probs),
    )
    metrics["loss"] = total_loss / n
    metrics["dr_loss"] = dr_loss_sum / n
    metrics["dme_loss"] = dme_loss_sum / n
    return metrics


def plot_training_curves(history: Dict[str, List[float]], output_path: Path) -> None:
    """Save plots of training & validation loss and metric trajectories."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=120)

    # 1. Losses
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r--s", label="Val Loss")
    axes[0].set_title("Total Multi-Task Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. DR Quadratic Weighted Kappa (QWK)
    axes[1].plot(epochs, history["train_dr_qwk"], "b-o", label="Train DR QWK")
    axes[1].plot(epochs, history["val_dr_qwk"], "g--s", label="Val DR QWK")
    axes[1].set_title("DR Quadratic Weighted Kappa (QWK)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Kappa Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. DME Metrics
    axes[2].plot(epochs, history["val_dme_f1"], "m-^", label="Val DME F1")
    axes[2].plot(epochs, history["val_dme_acc"], "c--d", label="Val DME Acc")
    axes[2].set_title("DME Detection Metrics", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def run_training(args: argparse.Namespace) -> None:
    """Main training coordinator."""
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    print(f"[RetinaXAI] Training on device: {device.upper()}")

    # Setup directories
    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    figures_dir = output_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Handle dataset setup - strict validation, no dummy fallback
    if not args.csv_path or not Path(args.csv_path).exists():
        raise FileNotFoundError(
            f"Groundtruth labels CSV not found at '{args.csv_path}'. "
            f"Please specify a valid path with --csv_path. "
            f"(Synthetic dummy data fallback has been permanently removed)."
        )
    csv_path = Path(args.csv_path)

    if not args.image_dir or not Path(args.image_dir).exists():
        raise FileNotFoundError(
            f"Image directory not found at '{args.image_dir}'. "
            f"Please specify a valid directory with --image_dir."
        )
    image_dir = Path(args.image_dir)

    test_csv_path = Path(args.test_csv_path) if args.test_csv_path else None
    if test_csv_path and not test_csv_path.exists():
        raise FileNotFoundError(f"Holdout test CSV not found at '{args.test_csv_path}'")

    test_image_dir = Path(args.test_image_dir) if args.test_image_dir else None
    if test_image_dir and not test_image_dir.exists():
        raise FileNotFoundError(f"Holdout test image directory not found at '{args.test_image_dir}'")

    print(f"[RetinaXAI] Loading training dataset from: {csv_path}")
    if test_csv_path:
        print(f"[RetinaXAI] Loading holdout test dataset from: {test_csv_path}")

    train_loader, val_loader, test_loader = get_dataloaders(
        csv_path=csv_path,
        image_dir=image_dir,
        test_csv_path=test_csv_path,
        test_image_dir=test_image_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        preprocessing_method=args.preprocessing,
        num_workers=args.num_workers,
    )

    test_count = len(test_loader.dataset) if test_loader else 0
    print(f"[RetinaXAI] Dataset split: Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | Holdout Test={test_count}")

    # Model Setup
    model = build_model(
        backbone_name=args.backbone,
        pretrained=not args.dry_run,  # Skip large weight download if dry_run
        num_dr_classes=5,
        dropout_rate=args.dropout,
        device=device,
    )

    # Balanced class weights for handling dataset class imbalance
    train_df = train_loader.dataset.df
    total_samples = len(train_df)
    dr_counts = [int(train_df["dr_std"].value_counts().get(c, 1)) for c in range(5)]
    dr_weights = torch.tensor(
        [total_samples / (5.0 * max(c, 1)) for c in dr_counts],
        dtype=torch.float32,
    )
    # Normalize weights so mean is 1.0
    dr_weights = (dr_weights / dr_weights.mean()).to(device)

    dme_counts = train_df["dme_std"].value_counts()
    n_neg = float(dme_counts.get(0, 1))
    n_pos = float(dme_counts.get(1, 1))
    dme_pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32).to(device)

    print(f"[RetinaXAI] Computed Balanced Class Weights:")
    for c in range(5):
        print(f"  - DR Grade {c} (count={dr_counts[c]}): weight = {dr_weights[c].item():.3f}")
    print(f"  - DME Pos Weight (neg={int(n_neg)}, pos={int(n_pos)}): {dme_pos_weight.item():.3f}")

    dr_criterion = nn.CrossEntropyLoss(weight=dr_weights)
    dme_criterion = nn.BCEWithLogitsLoss(pos_weight=dme_pos_weight)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dr_qwk": [],
        "val_dr_qwk": [],
        "val_dme_f1": [],
        "val_dme_acc": [],
    }

    best_score = -1.0
    best_ckpt_path = ckpt_dir / "best_model.pth"

    epochs_to_run = 1 if args.dry_run else args.epochs

    print(f"[RetinaXAI] Commencing training for {epochs_to_run} epoch(s)...")
    for epoch in range(1, epochs_to_run + 1):
        train_res = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            dr_criterion=dr_criterion,
            dme_criterion=dme_criterion,
            dr_weight=args.dr_weight,
            dme_weight=args.dme_weight,
            device=device,
        )

        val_res = evaluate(
            model=model,
            loader=val_loader,
            dr_criterion=dr_criterion,
            dme_criterion=dme_criterion,
            dr_weight=args.dr_weight,
            dme_weight=args.dme_weight,
            device=device,
        )

        scheduler.step()

        history["train_loss"].append(train_res["loss"])
        history["val_loss"].append(val_res["loss"])
        history["train_dr_qwk"].append(train_res["dr_quadratic_weighted_kappa"])
        history["val_dr_qwk"].append(val_res["dr_quadratic_weighted_kappa"])
        history["val_dme_f1"].append(val_res["dme_f1"])
        history["val_dme_acc"].append(val_res["dme_accuracy"])

        # Composite validation score (QWK + F1)
        composite_score = val_res["dr_quadratic_weighted_kappa"] + val_res["dme_f1"]

        print(
            f"Epoch [{epoch:02d}/{epochs_to_run:02d}] "
            f"Train Loss: {train_res['loss']:.4f} | Val Loss: {val_res['loss']:.4f} | "
            f"Train DR QWK: {train_res['dr_quadratic_weighted_kappa']:.4f} | "
            f"Val DR QWK: {val_res['dr_quadratic_weighted_kappa']:.4f} | "
            f"Val DME F1: {val_res['dme_f1']:.4f} (Acc: {val_res['dme_accuracy'] * 100:.1f}%)",
            flush=True,
        )

        if composite_score > best_score or epoch == 1:
            best_score = composite_score
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_res,
                    "backbone": args.backbone,
                },
                best_ckpt_path,
            )

    # Final evaluation on holdout test set using best checkpoint
    if test_loader is not None and len(test_loader) > 0:
        print(f"\n[RetinaXAI] Evaluating best model ({best_ckpt_path.name}) on holdout test set ({len(test_loader.dataset)} samples)...")
        best_model = build_model(
            backbone_name=args.backbone,
            pretrained=False,
            checkpoint_path=best_ckpt_path,
            device=device,
        )
        test_res = evaluate(
            model=best_model,
            loader=test_loader,
            dr_criterion=dr_criterion,
            dme_criterion=dme_criterion,
            dr_weight=args.dr_weight,
            dme_weight=args.dme_weight,
            device=device,
        )
        print(
            f"\n======================================================================\n"
            f"                     FINAL HOLDOUT TEST METRICS                        \n"
            f"======================================================================\n"
            f" DR Quadratic Weighted Kappa (QWK) : {test_res['dr_quadratic_weighted_kappa']:.4f}\n"
            f" DR Accuracy                       : {test_res['dr_accuracy'] * 100:.2f}%\n"
            f" DME F1 Score                      : {test_res['dme_f1']:.4f}\n"
            f" DME Accuracy                      : {test_res['dme_accuracy'] * 100:.2f}%\n"
            f" DME ROC-AUC                       : {test_res['dme_auc']:.4f}\n"
            f" Total Test Loss                   : {test_res['loss']:.4f}\n"
            f"======================================================================\n"
        )
        history["test_metrics"] = test_res

    # Plot and save curves
    plot_training_curves(history, figures_dir / "training_curves.png")
    with open(figures_dir / "training_metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"[RetinaXAI] Training curves saved to: {figures_dir / 'training_curves.png'}")
    print(f"[RetinaXAI] Metrics JSON saved to: {figures_dir / 'training_metrics.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RetinaXAI Multi-Task Model Training")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Path to data directory")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to training labels CSV file")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to training fundus images directory")
    parser.add_argument("--test_csv_path", type=str, default=None, help="Path to holdout test labels CSV file")
    parser.add_argument("--test_image_dir", type=str, default=None, help="Path to holdout test fundus images directory")
    parser.add_argument("--backbone", type=str, default="efficientnet_b3", help="timm EfficientNet backbone model name")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs (default: 5)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout probability")
    parser.add_argument("--dr_weight", type=float, default=1.0, help="Weight for DR loss")
    parser.add_argument("--dme_weight", type=float, default=1.0, help="Weight for DME loss")
    parser.add_argument("--img_size", type=int, default=224, help="Fundus input resolution")
    parser.add_argument("--preprocessing", type=str, default="ben_graham", choices=["ben_graham", "clahe", "resize_only"])
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dry_run", action="store_true", help="Run 1 quick verification epoch on real data")

    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
