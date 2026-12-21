"""Optional LP-FT fine-tuning stage: unfreezes the last 4 MobileNetV2 blocks
starting from the linear-probe checkpoint to boost validation accuracy cleanly
without leaking the valid/ split.

Updates models/car_truck_model.pt and models/metrics.json ONLY if validation
macro-F1 strictly improves over the current checkpoint.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model_def import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_inference_transform,
    load_checkpoint,
    save_checkpoint,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "car_truck_model.pt"
METRICS_PATH = MODELS_DIR / "metrics.json"


class FolderDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        p, y = self.items[idx]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, y


def collect_items(split_dir: Path, classes: list[str]) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for i, c in enumerate(classes):
        for p in sorted((split_dir / c).iterdir()):
            if p.suffix.lower() in exts:
                items.append((p, i))
    return items


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200):
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def main() -> None:
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    torch.manual_seed(42)

    old_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    old_f1 = float(old_metrics["valid_metrics"]["macro_f1"])
    old_acc = float(old_metrics["valid_metrics"]["accuracy"])
    print(f"Baseline checkpoint: Acc={old_acc*100:.2f}%, Macro-F1={old_f1*100:.2f}%", flush=True)

    model, meta = load_checkpoint(MODEL_PATH, device="cpu")
    classes = meta["classes"]
    img_size = meta["img_size"]

    # Freeze early layers completely; fine-tune last 4 blocks + linear head
    for p in model.parameters():
        p.requires_grad = False
    for p in model.features[-4:].parameters():
        p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)], p=0.5),
            transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    infer_tf = get_inference_transform(img_size)

    train_items = collect_items(DATA_DIR / "train", classes)
    valid_items = collect_items(DATA_DIR / "valid", classes)

    train_loader = DataLoader(FolderDataset(train_items, train_tf), batch_size=64, shuffle=True, num_workers=0)
    valid_loader = DataLoader(FolderDataset(valid_items, infer_tf), batch_size=64, shuffle=False, num_workers=0)

    epochs = 3
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features[-4:].parameters(), "lr": 1.5e-4, "weight_decay": 1e-2},
            {"params": model.classifier.parameters(), "lr": 3e-4, "weight_decay": 1e-2},
        ]
    )
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        # Keep frozen backbone BatchNorm layers in eval mode
        for block in model.features[:-4]:
            block.eval()

        running_loss = 0.0
        correct = 0
        total = 0
        ep_start = time.time()
        for step, (x, y) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            bs = y.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += bs

            if step % 20 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{epochs} [{step}/{len(train_loader)}] "
                    f"loss={running_loss/total:.4f} acc={correct/total*100:.2f}%",
                    flush=True,
                )

        ep_time = time.time() - ep_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / total, 4),
                "train_acc": round(correct / total, 4),
                "seconds": round(ep_time, 1),
            }
        )
        print(f"Epoch {epoch} done in {ep_time:.1f}s", flush=True)

    # Evaluate on untouched valid/ set
    print("Evaluating fine-tuned model on valid/...", flush=True)
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for x, y in valid_loader:
            logits = model(x)
            probs = torch.softmax(logits, dim=1).numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_valid = np.concatenate(all_labels, axis=0)
    y_prob = probs_arr[:, 1]
    y_pred = np.argmax(probs_arr, axis=1)

    acc = float(accuracy_score(y_valid, y_pred))
    bal_acc = float(balanced_accuracy_score(y_valid, y_pred))
    prec = float(precision_score(y_valid, y_pred, pos_label=1))
    rec = float(recall_score(y_valid, y_pred, pos_label=1))
    f1_bin = float(f1_score(y_valid, y_pred, pos_label=1))
    f1_mac = float(f1_score(y_valid, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_valid, y_prob))
    pr_auc = float(average_precision_score(y_valid, y_prob))
    cm = confusion_matrix(y_valid, y_pred).tolist()
    report = classification_report(y_valid, y_pred, target_names=classes, output_dict=True)

    print(
        f"\n=== FINE-TUNED VALIDATION RESULTS ===\n"
        f"Accuracy:     {acc*100:.2f}% (was {old_acc*100:.2f}%, delta {(acc-old_acc)*100:+.2f}%)\n"
        f"Balanced Acc: {bal_acc*100:.2f}%\n"
        f"Macro F1:     {f1_mac*100:.2f}% (was {old_f1*100:.2f}%, delta {(f1_mac-old_f1)*100:+.2f}%)\n"
        f"ROC-AUC:      {roc_auc:.4f}\n"
        f"Confusion Matrix: {cm}",
        flush=True,
    )

    if f1_mac <= old_f1:
        print("Did not beat linear-probe baseline. Keeping existing checkpoint.", flush=True)
        return

    fpr, tpr, _ = roc_curve(y_valid, y_prob)
    roc_fpr, roc_tpr = downsample_curve(fpr, tpr, 200)
    p_curve, r_curve, _ = precision_recall_curve(y_valid, y_prob)
    pr_r, pr_p = downsample_curve(r_curve[::-1], p_curve[::-1], 200)

    max_conf = np.max(probs_arr, axis=1)
    correct_mask = y_pred == y_valid
    bins = np.linspace(0.5, 1.0, 21)
    hist_correct, _ = np.histogram(max_conf[correct_mask], bins=bins)
    hist_wrong, _ = np.histogram(max_conf[~correct_mask], bins=bins)

    wrong_indices = np.where(~correct_mask)[0]
    wrong_sorted = wrong_indices[np.argsort(-max_conf[wrong_indices])][:16]
    misclassified = []
    for idx in wrong_sorted:
        p_path, true_lbl = valid_items[int(idx)]
        pred_lbl = int(y_pred[idx])
        misclassified.append(
            {
                "rel_path": p_path.relative_to(DATA_DIR).as_posix(),
                "true_label": classes[true_lbl],
                "pred_label": classes[pred_lbl],
                "confidence": round(float(max_conf[idx]), 4),
                "prob_car": round(float(probs_arr[idx, 0]), 4),
                "prob_truck": round(float(probs_arr[idx, 1]), 4),
            }
        )

    save_checkpoint(MODEL_PATH, model, classes, img_size)
    ckpt_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    total_ft_time = time.time() - t0

    new_metrics = dict(old_metrics)
    new_metrics["stage"] = "LP-FT (MobileNetV2 fine-tuned last 4 blocks)"
    new_metrics["baseline_valid_accuracy"] = old_acc
    new_metrics["baseline_valid_macro_f1"] = old_f1
    new_metrics["finetune_history"] = history
    new_metrics["finetune_time_sec"] = round(total_ft_time, 1)
    new_metrics["training_time_sec"] = round(float(old_metrics["training_time_sec"]) + total_ft_time, 1)
    new_metrics["checkpoint_size_mb"] = round(ckpt_size_mb, 2)
    new_metrics["valid_metrics"] = {
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "precision_truck": round(prec, 5),
        "recall_truck": round(rec, 5),
        "f1_truck": round(f1_bin, 5),
        "macro_f1": round(f1_mac, 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "total_errors": int((~correct_mask).sum()),
        "total_valid": int(len(y_valid)),
    }
    new_metrics["confusion_matrix"] = cm
    new_metrics["classification_report"] = report
    new_metrics["roc_curve"] = {"fpr": roc_fpr, "tpr": roc_tpr}
    new_metrics["pr_curve"] = {"recall": pr_r, "precision": pr_p}
    new_metrics["confidence_hist"] = {
        "bin_edges": [round(float(x), 3) for x in bins],
        "correct": [int(x) for x in hist_correct],
        "incorrect": [int(x) for x in hist_wrong],
    }
    new_metrics["misclassified_samples"] = misclassified
    METRICS_PATH.write_text(json.dumps(new_metrics, indent=2), encoding="utf-8")
    print(f"Updated checkpoint ({ckpt_size_mb:.2f} MB) and metrics.json in {total_ft_time:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
