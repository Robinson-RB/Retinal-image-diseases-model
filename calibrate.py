"""
Calibrate OOD (Out-of-Distribution) and per-class thresholds from the
already-trained model, using the same validation split that training used.

Run once after training (or after any retrain):

    py -3.12 calibrate.py

Writes updated thresholds to models/prediction_thresholds.json.
No retraining is needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

# Re-use the same split logic as train.py so we get the identical
# validation set that the model never trained on.
from train import (
    MODEL_PATH,
    PREDICTION_THRESHOLDS_PATH,
    _prediction_outputs,
    _targets_from_samples,
    make_training_dataset,
    select_thresholds,
    split_training_sources,
)


# ---------------------------------------------------------------------------
# OOD threshold: Maximum Softmax Probability (MSP) approach
# ---------------------------------------------------------------------------

def compute_ood_threshold(
    disease_probabilities: np.ndarray,  # (N, 10) — retinal val images only
    disease_targets: np.ndarray,         # (N, 10) one-hot
    *,
    coverage: float = 0.90,
) -> float:
    """
    Find the max-softmax-probability (MSP) threshold that retains
    `coverage` of the correctly-classified validation retinal images.

    At inference time:
      max_prob >= ood_threshold  →  model recognises the disease → show class
      max_prob <  ood_threshold  →  model is uncertain           → warn OOD

    Parameters
    ----------
    coverage : float
        Fraction of correctly-classified validation samples that should pass
        the threshold.  0.90 means only the least-confident 10 % are flagged
        as OOD.  Lower values make OOD detection more aggressive.
    """
    pred_classes = disease_probabilities.argmax(axis=1)
    true_classes = disease_targets.argmax(axis=1)
    correct_mask = pred_classes == true_classes
    max_probs = disease_probabilities.max(axis=1)

    correct_max_probs = max_probs[correct_mask]
    n_correct = int(correct_mask.sum())
    n_total = len(disease_probabilities)
    print(
        f"  Validation retinal samples: {n_total}  |  "
        f"correctly classified: {n_correct} ({100 * n_correct / max(1, n_total):.1f}%)"
    )

    if len(correct_max_probs) == 0:
        print("  WARNING: no correctly classified samples — using fallback threshold 0.25")
        return 0.25

    # The (1-coverage)*100 percentile of correct max-probs is our threshold.
    # E.g. coverage=0.90 → 10th percentile → 90 % of correct preds are above it.
    percentile = (1.0 - coverage) * 100.0
    threshold = float(np.percentile(correct_max_probs, percentile))
    # Clamp to a sensible range so we never trivially accept or reject everything.
    threshold = float(np.clip(threshold, 0.10, 0.75))
    return threshold


# ---------------------------------------------------------------------------
# Per-class disease thresholds: maximise F1 on the validation set
# ---------------------------------------------------------------------------

def compute_per_class_thresholds(
    class_names: list[str],
    disease_probabilities: np.ndarray,
    disease_targets: np.ndarray,
) -> dict[str, float]:
    """
    For each class, find the probability threshold that maximises F1-score
    on the validation retinal images.  These thresholds are stored in
    prediction_thresholds.json and used by the app to decide which
    alternative classes to surface.
    """
    thresholds: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        y_true = disease_targets[:, idx].astype(np.int32)
        y_prob = disease_probabilities[:, idx]
        best_f1, best_thresh = 0.0, 0.5
        for t in np.linspace(0.05, 0.95, 91):
            y_pred = (y_prob >= t).astype(np.int32)
            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec  = tp / (tp + fn) if tp + fn else 0.0
            f1   = 2.0 * prec * rec / (prec + rec) if prec + rec else 0.0
            if f1 > best_f1:
                best_f1, best_thresh = f1, float(t)
        thresholds[name] = best_thresh
    return thresholds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Eye Disease Model — Threshold Calibration")
    print("=" * 60)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run 'py -3.12 train.py' first."
        )

    print(f"\n[1/4] Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("[2/4] Reconstructing validation split (same SEED as training) ...")
    _train, validation_samples, _test, class_names = split_training_sources()
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    print(f"      Validation samples: {len(validation_samples)}")

    validation_dataset = make_training_dataset(
        validation_samples, class_to_index, shuffle=False
    )

    print("[3/4] Running model on validation set ...")
    disease_probs, eye_probs = _prediction_outputs(model, validation_dataset)
    disease_targets, eye_targets = _targets_from_samples(
        validation_samples, class_to_index
    )

    # --- Eye threshold (keep the same logic as train.py) ---
    thresholds = select_thresholds(eye_targets, eye_probs)
    print(f"\n      Eye threshold      : {thresholds['eye_threshold']:.3f}")

    # --- OOD threshold (retinal validation images only) ---
    retinal_mask = eye_targets.reshape(-1).astype(bool)
    ret_probs   = disease_probs[retinal_mask]
    ret_targets = disease_targets[retinal_mask]

    print("\n[4/4] Computing OOD threshold (coverage = 90 %) ...")
    ood_threshold = compute_ood_threshold(ret_probs, ret_targets, coverage=0.90)
    thresholds["ood_threshold"] = ood_threshold
    print(f"      OOD threshold      : {ood_threshold:.3f}")
    print(
        f"      (images where max-class probability < {ood_threshold:.2f} "
        "will be flagged as 'disease not in 10 classes')"
    )

    # --- Per-class thresholds ---
    print("\n      Per-class F1-maximising thresholds:")
    class_thresholds = compute_per_class_thresholds(
        class_names, ret_probs, ret_targets
    )
    thresholds["class_thresholds"] = class_thresholds
    for name, t in class_thresholds.items():
        print(f"        {name:<52} {t:.2f}")

    # --- Save ---
    PREDICTION_THRESHOLDS_PATH.write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n✓ Saved thresholds to {PREDICTION_THRESHOLDS_PATH}")
    print("  Restart the Flask app to pick up the new thresholds.")
    print("=" * 60)


if __name__ == "__main__":
    main()
