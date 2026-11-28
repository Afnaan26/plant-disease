"""
Fit scalar Temperature Scaling (T) on a separate labelled validation dataset
without altering the trained weights of disease_model.h5.

Usage:
    python src/disease_detection/calibrate_temperature.py --val-dir <path>
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from utils.disease_inference import (
    CALIBRATION_PATH,
    apply_temperature_scaling,
    generate_tta_batch,
)
from utils.disease_labels import DISEASE_LABELS
from utils.image_utils import prepare_image_array
from utils.model_loader import load_disease_model

_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def compute_ece(probs, labels, n_bins=15):
    """Compute Expected Calibration Error (ECE) over confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_nll(probs, labels):
    """Compute mean Negative Log-Likelihood (cross-entropy)."""
    clipped = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def collect_validation_samples(val_dir, max_per_class=0):
    """Collect (image_path, class_index) pairs from class subdirectories."""
    label_to_idx = {name: idx for idx, name in enumerate(DISEASE_LABELS)}
    samples = []
    for folder in sorted(os.listdir(val_dir)):
        if folder not in label_to_idx:
            continue
        folder_path = os.path.join(val_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        files = sorted(
            f for f in os.listdir(folder_path) if f.lower().endswith(_IMG_EXTS)
        )
        if max_per_class > 0:
            files = files[:max_per_class]
        for fname in files:
            samples.append((os.path.join(folder_path, fname), label_to_idx[folder]))
    return samples


def fit_temperature(val_dir, use_tta=True, max_per_class=0, output_path=CALIBRATION_PATH):
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    samples = collect_validation_samples(val_dir, max_per_class=max_per_class)
    if not samples:
        raise ValueError(
            f"No labelled class images matching DISEASE_LABELS found in: {val_dir}"
        )

    model = load_disease_model()
    probs_list = []
    labels = []

    for img_path, class_idx in samples:
        arr = prepare_image_array(img_path)
        if use_tta:
            batch = generate_tta_batch(arr)
            pred = np.mean(model.predict(batch, batch_size=len(batch), verbose=0), axis=0)
        else:
            pred = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        probs_list.append(pred)
        labels.append(class_idx)

    probs = np.asarray(probs_list, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    nll_before = compute_nll(probs, labels_arr)
    ece_before = compute_ece(probs, labels_arr)

    def objective(temp):
        scaled = apply_temperature_scaling(probs, temperature=temp)
        return compute_nll(scaled, labels_arr)

    result = minimize_scalar(objective, bounds=(0.1, 10.0), method="bounded")
    best_temp = float(result.x)

    calibrated = apply_temperature_scaling(probs, temperature=best_temp)
    nll_after = compute_nll(calibrated, labels_arr)
    ece_after = compute_ece(calibrated, labels_arr)

    payload = {
        "temperature": round(best_temp, 6),
        "fitted": True,
        "use_tta": bool(use_tta),
        "validation_samples": int(len(labels_arr)),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit temperature scaling for disease_model.h5")
    parser.add_argument("--val-dir", required=True, help="Path to labelled validation directory")
    parser.add_argument("--no-tta", action="store_true", help="Disable TTA during calibration")
    parser.add_argument("--max-per-class", type=int, default=0, help="Optional cap per class")
    args = parser.parse_args()

    fit_temperature(
        val_dir=args.val_dir,
        use_tta=not args.no_tta,
        max_per_class=args.max_per_class,
    )
