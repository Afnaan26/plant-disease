"""
Disease inference utilities:
- Optional Test-Time Augmentation (TTA) with batched CPU inference
- Post-hoc Temperature Scaling calibration (loaded from JSON, no weight edits)
- Configurable confidence tier classification (High / Moderate / Low)
"""
import json
import os

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIBRATION_PATH = os.path.join(
    BASE_DIR, "models", "saved_model", "temperature_calibration.json"
)

HIGH_CONFIDENCE_THRESHOLD = float(os.getenv("DISEASE_HIGH_CONFIDENCE", "0.85"))
MODERATE_CONFIDENCE_THRESHOLD = float(os.getenv("DISEASE_MODERATE_CONFIDENCE", "0.60"))
USE_TTA_DEFAULT = os.getenv("DISEASE_USE_TTA", "1") == "1"


def load_temperature(calibration_path=CALIBRATION_PATH):
    """Load scalar temperature T from JSON; defaults to 1.0 if unavailable."""
    try:
        with open(calibration_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        temp = float(payload.get("temperature", 1.0))
        if np.isfinite(temp) and temp > 0.0:
            return temp
    except (OSError, ValueError, TypeError):
        pass
    return 1.0


def apply_temperature_scaling(probs, temperature=1.0):
    """
    Apply temperature scaling to Softmax probability vectors without
    double-applying Softmax or altering model weights.

    Since softmax(log(p) / T) == p^(1/T) / sum(p^(1/T)), converting
    probabilities to log-probabilities recovers logits up to an additive
    constant, which Softmax is invariant to.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.expand_dims(arr, axis=0)
        squeeze = True
    else:
        squeeze = False

    if abs(float(temperature) - 1.0) < 1e-6:
        row_sums = np.clip(arr.sum(axis=-1, keepdims=True), 1e-12, None)
        scaled = arr / row_sums
        return scaled[0] if squeeze else scaled

    logits = np.log(np.clip(arr, 1e-12, 1.0))
    scaled_logits = logits / float(temperature)
    scaled_logits = scaled_logits - np.max(scaled_logits, axis=-1, keepdims=True)
    exp_scores = np.exp(scaled_logits)
    scaled = exp_scores / np.clip(exp_scores.sum(axis=-1, keepdims=True), 1e-12, None)
    return scaled[0] if squeeze else scaled


def _rotate_small(img, angle_deg):
    """Rotate an (H, W, C) image slightly using border reflection."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def generate_tta_batch(img_array, mode="rgb255"):
    """
    Build a 4-view TTA batch preserving shape (4, H, W, 3) and value range:
      1. Original image
      2. Horizontal flip
      3. Slight rotation (+8 deg)
      4. Mild brightness adjustment (+10%)
    """
    base = np.asarray(img_array, dtype=np.float32)
    h_flip = np.fliplr(base)
    rot_pos = _rotate_small(base, 8.0)

    max_val = 1.0 if mode.endswith("255") else 255.0
    bright = np.clip(base * 1.10, 0.0, max_val).astype(np.float32)

    return np.stack([base, h_flip, rot_pos, bright], axis=0)


def predict_probabilities(model, img_array, use_tta=USE_TTA_DEFAULT, mode="rgb255", temperature=None):
    """
    Run single-pass or 4-view batched TTA inference and apply temperature scaling.
    Returns a 1D float64 probability vector.
    """
    if temperature is None:
        temperature = load_temperature()

    if use_tta:
        batch = generate_tta_batch(img_array, mode=mode)
        preds = model.predict(batch, batch_size=len(batch), verbose=0)
        raw_probs = np.mean(preds, axis=0)
    else:
        batch = np.expand_dims(np.asarray(img_array, dtype=np.float32), axis=0)
        raw_probs = model.predict(batch, verbose=0)[0]

    return apply_temperature_scaling(raw_probs, temperature=temperature)


def classify_confidence(score, high_threshold=HIGH_CONFIDENCE_THRESHOLD, moderate_threshold=MODERATE_CONFIDENCE_THRESHOLD):
    """Map a probability in [0, 1] to 'high', 'moderate', or 'low'."""
    value = float(score)
    if value >= high_threshold:
        return "high"
    if value >= moderate_threshold:
        return "moderate"
    return "low"
