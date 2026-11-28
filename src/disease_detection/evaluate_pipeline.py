"""
Evaluate and compare baseline vs. improved (TTA + Temperature Scaling + Confidence Tiers)
disease detection pipelines on any labelled image directory.

Usage:
    python src/disease_detection/evaluate_pipeline.py --test-dir <path>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from src.disease_detection.calibrate_temperature import (
    collect_validation_samples,
    compute_ece,
    compute_nll,
)
from utils.disease_inference import (
    HIGH_CONFIDENCE_THRESHOLD,
    MODERATE_CONFIDENCE_THRESHOLD,
    classify_confidence,
    load_temperature,
    predict_probabilities,
)
from utils.image_utils import prepare_image_array
from utils.model_loader import load_disease_model


def _evaluate_mode(model, samples, use_tta, temperature):
    probs_list = []
    labels = []
    start = time.perf_counter()

    for img_path, class_idx in samples:
        arr = prepare_image_array(img_path)
        probs = predict_probabilities(
            model,
            arr,
            use_tta=use_tta,
            mode="rgb255",
            temperature=temperature,
        )
        probs_list.append(probs)
        labels.append(class_idx)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    probs_arr = np.asarray(probs_list, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(probs_arr, axis=1)
    confs = np.max(probs_arr, axis=1)

    acc = float(accuracy_score(labels_arr, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels_arr, preds, average="macro", zero_division=0
    )

    tiers = {"high": [], "moderate": [], "low": []}
    for conf, is_correct in zip(confs, preds == labels_arr):
        tier = classify_confidence(
            conf,
            high_threshold=HIGH_CONFIDENCE_THRESHOLD,
            moderate_threshold=MODERATE_CONFIDENCE_THRESHOLD,
        )
        tiers[tier].append(bool(is_correct))

    tier_summary = {
        name: {
            "count": len(items),
            "coverage_percent": round((len(items) / len(labels_arr)) * 100.0, 2),
            "accuracy_percent": round((sum(items) / len(items)) * 100.0, 2) if items else None,
        }
        for name, items in tiers.items()
    }

    return {
        "samples": int(len(labels_arr)),
        "accuracy_percent": round(acc * 100.0, 2),
        "macro_precision_percent": round(float(prec) * 100.0, 2),
        "macro_recall_percent": round(float(rec) * 100.0, 2),
        "macro_f1_percent": round(float(f1) * 100.0, 2),
        "ece": round(compute_ece(probs_arr, labels_arr), 6),
        "nll": round(compute_nll(probs_arr, labels_arr), 6),
        "avg_inference_ms": round(elapsed_ms / len(labels_arr), 2),
        "confidence_tiers": tier_summary,
        "confusion_matrix": confusion_matrix(labels_arr, preds).tolist(),
    }


def run_evaluation(test_dir, max_per_class=0, output_json=None):
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    samples = collect_validation_samples(test_dir, max_per_class=max_per_class)
    if not samples:
        raise ValueError(
            f"No labelled class images matching DISEASE_LABELS found in: {test_dir}"
        )

    model = load_disease_model()
    temperature = load_temperature()

    baseline = _evaluate_mode(model, samples, use_tta=False, temperature=1.0)
    improved = _evaluate_mode(model, samples, use_tta=True, temperature=temperature)

    report = {
        "test_dir": test_dir,
        "temperature_used": temperature,
        "thresholds": {
            "high": HIGH_CONFIDENCE_THRESHOLD,
            "moderate": MODERATE_CONFIDENCE_THRESHOLD,
        },
        "baseline": baseline,
        "improved_tta_calibrated": improved,
    }

    if output_json:
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    printable = {
        k: ({sk: sv for sk, sv in v.items() if sk != "confusion_matrix"} if isinstance(v, dict) else v)
        for k, v in report.items()
    }
    print(json.dumps(printable, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare baseline vs improved disease pipeline")
    parser.add_argument("--test-dir", required=True, help="Path to labelled test directory")
    parser.add_argument("--max-per-class", type=int, default=0, help="Optional cap per class")
    parser.add_argument("--output-json", default=None, help="Optional path to save full JSON report")
    args = parser.parse_args()

    run_evaluation(
        test_dir=args.test_dir,
        max_per_class=args.max_per_class,
        output_json=args.output_json,
    )
