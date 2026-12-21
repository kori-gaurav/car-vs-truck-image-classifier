"""Train and evaluate the Car vs Truck classifier on the extracted archive.zip dataset.

Approach (fast & accurate on CPU):
1. Verify dataset integrity, image stats, and train/valid overlap.
2. Extract ImageNet-pretrained backbone embeddings (original + horizontal flip for train).
3. Select optimal L2 regularization C via Stratified 5-Fold CV inside train/.
4. Evaluate the winning linear classifier on the untouched valid/ split.
5. Fold StandardScaler directly into nn.Linear weights and save a single self-contained
   PyTorch checkpoint (models/car_truck_model.pt) plus full evaluation metrics (models/metrics.json).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from model_def import (
    CarTruckClassifier,
    DEFAULT_ARCH,
    DEFAULT_IMG_SIZE,
    get_flip_transform,
    get_inference_transform,
    save_checkpoint,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_ZIP_PATH = Path(r"c:\GAURAV INTERACT\archive.zip")
VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def make_logistic_regression(c_val: float) -> LogisticRegression:
    """Create LogisticRegression compatible with both scikit-learn <1.10 and >=1.10."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / c_val, max_iter=1000, solver="lbfgs", random_state=42)
    return LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs", random_state=42)


def ensure_dataset_extracted(data_dir: Path, zip_path: Path) -> None:
    """Ensure archive.zip is extracted into data/train and data/valid."""
    train_dir = data_dir / "train"
    valid_dir = data_dir / "valid"
    has_train = train_dir.is_dir() and any(d.is_dir() for d in train_dir.iterdir())
    has_valid = valid_dir.is_dir() and any(d.is_dir() for d in valid_dir.iterdir())
    if has_train and has_valid:
        return

    if not zip_path.is_file():
        raise FileNotFoundError(
            f"Dataset folders missing under {data_dir} and archive not found at {zip_path}"
        )

    print(f"Extracting {zip_path} -> {data_dir} ...", flush=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    if not (train_dir.is_dir() and valid_dir.is_dir()):
        raise RuntimeError(
            f"Expected {train_dir} and {valid_dir} after extracting {zip_path}"
        )
    print("Dataset extraction complete.", flush=True)


class ImagePathDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, label, idx


def scan_split(split_dir: Path, classes: list[str]) -> tuple[list[tuple[Path, int]], list[str]]:
    items: list[tuple[Path, int]] = []
    corrupted: list[str] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for idx, cls in enumerate(classes):
        cls_dir = split_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() not in valid_exts:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                items.append((p, idx))
            except Exception:
                corrupted.append(str(p.relative_to(DATA_DIR)))
    return items, corrupted


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def inspect_dataset(train_items, valid_items, classes):
    sample_sizes = Counter()
    sample_modes = Counter()
    for p, _ in (train_items[:200] + valid_items[:200]):
        with Image.open(p) as im:
            sample_sizes[f"{im.width}x{im.height}"] += 1
            sample_modes[im.mode] += 1

    train_hashes = {file_md5(p) for p, _ in train_items}
    valid_hashes = [file_md5(p) for p, _ in valid_items]
    overlap_count = sum(1 for h in valid_hashes if h in train_hashes)

    return {
        "classes": classes,
        "train_counts": {c: sum(1 for _, y in train_items if y == i) for i, c in enumerate(classes)},
        "valid_counts": {c: sum(1 for _, y in valid_items if y == i) for i, c in enumerate(classes)},
        "total_images": len(train_items) + len(valid_items),
        "sample_dimensions": dict(sample_sizes.most_common(5)),
        "sample_modes": dict(sample_modes.most_common(5)),
        "exact_hash_overlap_valid_in_train": overlap_count,
    }


@torch.no_grad()
def extract_embeddings(
    model: CarTruckClassifier,
    items: list[tuple[Path, int]],
    transform,
    batch_size: int,
    num_workers: int,
    label_desc: str,
) -> tuple[np.ndarray, np.ndarray]:
    ds = ImagePathDataset(items, transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    total = len(items)
    seen = 0
    t0 = time.time()

    for step, (imgs, labels, _idxs) in enumerate(loader, start=1):
        feats = model.extract_features(imgs)
        feats_list.append(feats.numpy().astype(np.float32))
        labels_list.append(labels.numpy().astype(np.int64))
        seen += len(labels)
        if step % 20 == 0 or seen == total:
            elapsed = time.time() - t0
            rate = seen / max(elapsed, 1e-6)
            print(f"  [{label_desc}] {seen}/{total} ({seen/total*100:.0f}%) - {rate:.1f} img/s", flush=True)

    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default=DEFAULT_ARCH, choices=["mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large"])
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-flip-aug", action="store_true")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    args = parser.parse_args()

    t_start = time.time()
    torch.set_num_threads(max(1, os.cpu_count() or 4))

    ensure_dataset_extracted(DATA_DIR, args.zip_path)
    train_dir = DATA_DIR / "train"
    valid_dir = DATA_DIR / "valid"
    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    valid_classes = sorted([d.name for d in valid_dir.iterdir() if d.is_dir()])
    if classes != valid_classes:
        raise ValueError(f"Train classes {classes} do not match valid classes {valid_classes}")
    print(f"Detected classes: {classes}", flush=True)

    print("Scanning and verifying dataset images...", flush=True)
    train_items, train_bad = scan_split(train_dir, classes)
    valid_items, valid_bad = scan_split(valid_dir, classes)
    print(f"Train: {len(train_items)} valid images ({len(train_bad)} corrupted)", flush=True)
    print(f"Valid: {len(valid_items)} valid images ({len(valid_bad)} corrupted)", flush=True)

    ds_stats = inspect_dataset(train_items, valid_items, classes)
    ds_stats["corrupted_train"] = train_bad
    ds_stats["corrupted_valid"] = valid_bad
    print(f"Dataset stats: {json.dumps(ds_stats, indent=2)}", flush=True)

    print(f"Loading pretrained backbone: {args.arch} (img_size={args.img_size})...", flush=True)
    model = CarTruckClassifier(arch=args.arch, num_classes=len(classes), pretrained=True)
    model.eval()

    # On Windows, num_workers=0 avoids multiprocessing spawn overhead for tiny 128x128 JPEGs
    infer_tf = get_inference_transform(args.img_size)
    X_train, y_train = extract_embeddings(model, train_items, infer_tf, args.batch_size, 0, "train")

    if not args.no_flip_aug:
        flip_tf = get_flip_transform(args.img_size)
        X_train_flip, y_train_flip = extract_embeddings(model, train_items, flip_tf, args.batch_size, 0, "train-flip")
        X_fit = np.concatenate([X_train, X_train_flip], axis=0)
        y_fit = np.concatenate([y_train, y_train_flip], axis=0)
        orig_indices = np.concatenate([np.arange(len(y_train)), np.arange(len(y_train))], axis=0)
    else:
        X_fit, y_fit = X_train, y_train
        orig_indices = np.arange(len(y_train))

    X_valid, y_valid = extract_embeddings(model, valid_items, infer_tf, args.batch_size, 0, "valid")

    print("Running Stratified 5-Fold CV inside train split...", flush=True)
    # Split on original image indices so flipped twins never leak across CV folds
    c_grid = [0.005, 0.01, 0.03, 0.1, 0.3, 1.0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_folds = list(skf.split(np.zeros(len(y_train)), y_train))

    cv_results = []
    best_c = None
    best_cv_score = -1.0

    for c_val in c_grid:
        fold_accs = []
        fold_f1s = []
        for tr_orig, va_orig in base_folds:
            tr_mask = np.isin(orig_indices, tr_orig)
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", make_logistic_regression(c_val)),
                ]
            )
            pipe.fit(X_fit[tr_mask], y_fit[tr_mask])
            preds = pipe.predict(X_train[va_orig])
            fold_accs.append(accuracy_score(y_train[va_orig], preds))
            fold_f1s.append(f1_score(y_train[va_orig], preds, average="macro"))
        mean_acc = float(np.mean(fold_accs))
        mean_f1 = float(np.mean(fold_f1s))
        cv_results.append(
            {
                "C": c_val,
                "cv_accuracy_mean": round(mean_acc, 5),
                "cv_accuracy_std": round(float(np.std(fold_accs)), 5),
                "cv_macro_f1_mean": round(mean_f1, 5),
            }
        )
        print(f"  C={c_val:<6} | CV Acc: {mean_acc*100:.2f}% | CV Macro-F1: {mean_f1*100:.2f}%", flush=True)
        if mean_f1 > best_cv_score:
            best_cv_score = mean_f1
            best_c = c_val

    print(f"Refitting best LogisticRegression (C={best_c}) on full training set...", flush=True)
    scaler = StandardScaler()
    X_fit_scaled = scaler.fit_transform(X_fit)
    clf = make_logistic_regression(best_c)
    clf.fit(X_fit_scaled, y_fit)

    # Fold StandardScaler directly into nn.Linear(feat_dim, 2) so inference is pure PyTorch offline
    w = clf.coef_[0].astype(np.float64)         # (feat_dim,)
    b = float(clf.intercept_[0])                # scalar
    scale = scaler.scale_.astype(np.float64)
    mean = scaler.mean_.astype(np.float64)
    w_eff = w / scale
    b_eff = b - float(np.dot(w_eff, mean))

    # Symmetric 2-class logits: softmax([-z/2, +z/2])[1] == sigmoid(z)
    with torch.no_grad():
        weight_2 = np.stack([-0.5 * w_eff, 0.5 * w_eff], axis=0).astype(np.float32)
        bias_2 = np.array([-0.5 * b_eff, 0.5 * b_eff], dtype=np.float32)
        model.classifier.weight.copy_(torch.from_numpy(weight_2))
        model.classifier.bias.copy_(torch.from_numpy(bias_2))

    # Sanity check: verify folded PyTorch head matches sklearn probabilities exactly
    with torch.no_grad():
        logits_val = model.classifier(torch.from_numpy(X_valid))
        probs_torch = torch.softmax(logits_val, dim=1).numpy()
    probs_sk = clf.predict_proba(scaler.transform(X_valid))
    max_diff = float(np.max(np.abs(probs_torch - probs_sk)))
    print(f"Max probability diff (PyTorch folded vs sklearn): {max_diff:.2e}", flush=True)

    y_prob = probs_torch[:, 1]
    y_pred = np.argmax(probs_torch, axis=1)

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

    fpr, tpr, _ = roc_curve(y_valid, y_prob)
    roc_fpr, roc_tpr = downsample_curve(fpr, tpr, 200)
    p_curve, r_curve, _ = precision_recall_curve(y_valid, y_prob)
    pr_r, pr_p = downsample_curve(r_curve[::-1], p_curve[::-1], 200)

    # Confidence histograms for correct vs incorrect predictions
    max_conf = np.max(probs_torch, axis=1)
    correct_mask = y_pred == y_valid
    bins = np.linspace(0.5, 1.0, 21)
    hist_correct, _ = np.histogram(max_conf[correct_mask], bins=bins)
    hist_wrong, _ = np.histogram(max_conf[~correct_mask], bins=bins)

    # Gather up to 16 most confident misclassifications for error analysis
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
                "prob_car": round(float(probs_torch[idx, 0]), 4),
                "prob_truck": round(float(probs_torch[idx, 1]), 4),
            }
        )

    # Save checkpoint and metrics
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "car_truck_model.pt"
    save_checkpoint(ckpt_path, model, classes, args.img_size)
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write valid model checkpoint at {ckpt_path}")
    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    elapsed_total = time.time() - t_start
    metrics = {
        "arch": args.arch,
        "img_size": args.img_size,
        "flip_augmentation": not args.no_flip_aug,
        "best_C": best_c,
        "embedding_dim": int(X_valid.shape[1]),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_size_mb": round(ckpt_size_mb, 2),
        "training_time_sec": round(elapsed_total, 1),
        "folded_max_prob_diff": max_diff,
        "dataset": ds_stats,
        "cv_results": cv_results,
        "valid_metrics": {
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
        },
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr},
        "pr_curve": {"recall": pr_r, "precision": pr_p},
        "confidence_hist": {
            "bin_edges": [round(float(x), 3) for x in bins],
            "correct": [int(x) for x in hist_correct],
            "incorrect": [int(x) for x in hist_wrong],
        },
        "misclassified_samples": misclassified,
    }

    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== VALIDATION RESULTS ===", flush=True)
    print(f"Accuracy:     {acc*100:.2f}% ({int(correct_mask.sum())}/{len(y_valid)})", flush=True)
    print(f"Balanced Acc: {bal_acc*100:.2f}%", flush=True)
    print(f"Macro F1:     {f1_mac*100:.2f}%", flush=True)
    print(f"ROC-AUC:      {roc_auc:.4f}", flush=True)
    print(f"Confusion Matrix (rows=true, cols=pred {classes}): {cm}", flush=True)
    print(f"Saved model:  {ckpt_path} ({ckpt_size_mb:.2f} MB)", flush=True)
    print(f"Saved metrics:{metrics_path}", flush=True)
    print(f"Total time:   {elapsed_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
