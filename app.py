"""Flask interface for educational eye-image classification."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from flask import Flask, abort, render_template, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "eye_cnn.keras"
PREDICTION_THRESHOLDS_PATH = PROJECT_DIR / "models" / "prediction_thresholds.json"
CLASS_NAMES_PATH = PROJECT_DIR / "class_names.json"
DESCRIPTIONS_PATH = PROJECT_DIR / "eye_descriptions.json"
REPORT_DIR = PROJECT_DIR / "reports"
IMAGE_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FORMAT_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "BMP": "image/bmp",
    "WEBP": "image/webp",
}

# Default OOD threshold used when calibrate.py has not been run yet.
# A retinal image whose max disease-class probability is below this value
# is flagged as "disease not in the 10 known classes".
DEFAULT_OOD_THRESHOLD = 0.30


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_prediction_thresholds(path: Path) -> dict[str, Any]:
    """
    Read and validate prediction_thresholds.json.

    Required keys:
      eye_threshold  – float in [0, 1]; retinal-vs-non-eye decision boundary.

    Optional keys (written by calibrate.py):
      ood_threshold       – float in [0, 1]; OOD decision boundary.
      class_thresholds    – dict[str, float]; per-class F1-tuned thresholds.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Prediction thresholds not found at {path}. "
            "Run 'py -3.12 train.py' first, then optionally 'py -3.12 calibrate.py'."
        )
    thresholds = _read_json(path)
    if not isinstance(thresholds, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    eye_threshold = thresholds.get("eye_threshold")
    if (
        not isinstance(eye_threshold, (int, float))
        or isinstance(eye_threshold, bool)
        or not 0 <= eye_threshold <= 1
    ):
        raise ValueError(f"{path} contains an invalid eye_threshold.")

    ood_threshold = thresholds.get("ood_threshold", DEFAULT_OOD_THRESHOLD)
    if not isinstance(ood_threshold, (int, float)) or not 0 <= ood_threshold <= 1:
        ood_threshold = DEFAULT_OOD_THRESHOLD

    class_thresholds = thresholds.get("class_thresholds", {})
    if not isinstance(class_thresholds, dict):
        class_thresholds = {}

    return {
        "eye_threshold": float(eye_threshold),
        "ood_threshold": float(ood_threshold),
        "class_thresholds": {k: float(v) for k, v in class_thresholds.items()},
    }


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _tta_predict(
    model: Any,
    image_array: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Test-Time Augmentation: run the model on 7 mild variants of the image
    and return the averaged (disease_probs, eye_prob) arrays.

    Averaging over flips / rotations / brightness shifts makes predictions
    more robust for images from cameras or sources not seen during training.

    Returns
    -------
    disease_probs : np.ndarray  shape (10,)
    eye_prob      : np.ndarray  shape (1,)
    """
    variants = [
        image_array,                                     # original
        np.fliplr(image_array),                          # horizontal flip
        np.flipud(image_array),                          # vertical flip
        np.rot90(image_array, k=1),                      # 90°
        np.rot90(image_array, k=3),                      # 270°
        np.clip(image_array * 1.15, 0, 255),             # brighter
        np.clip(image_array * 0.85, 0, 255),             # darker
    ]
    batch = np.stack(variants, axis=0)                   # (7, H, W, 3)
    outputs = model.predict(batch, verbose=0)
    if not isinstance(outputs, dict) or set(outputs) != {"disease_labels", "eye_image"}:
        raise ValueError(
            "The model must return 'disease_labels' and 'eye_image' outputs. "
            "Retrain with Original Dataset and COCO data."
        )
    disease_probs = np.asarray(outputs["disease_labels"], dtype=np.float32).mean(axis=0)
    eye_prob      = np.asarray(outputs["eye_image"],      dtype=np.float32).mean(axis=0)
    return disease_probs, eye_prob


def _confidence_tier(max_prob: float) -> str:
    if max_prob >= 0.60:
        return "high"
    if max_prob >= 0.35:
        return "medium"
    return "low"


def _normalised_entropy(probs: np.ndarray) -> float:
    """Return prediction entropy normalised to [0, 1] (0 = certain, 1 = uniform)."""
    entropy = -float(np.sum(probs * np.log(np.clip(probs, 1e-9, 1.0))))
    max_entropy = float(np.log(len(probs)))
    return entropy / max_entropy if max_entropy > 0 else 0.0


# ---------------------------------------------------------------------------
# Flask application factory
# ---------------------------------------------------------------------------

def create_app(
    model: Any | None = None,
    *,
    prediction_thresholds: dict[str, Any] | None = None,
) -> Flask:
    """Create the Flask app.  Inject `model` and `prediction_thresholds` in tests."""
    loaded_from_disk = model is None
    if model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Run 'py -3.12 train.py' first."
            )
        model = tf.keras.models.load_model(MODEL_PATH)
        disease_layer = model.get_layer("disease_labels")
        activation_name = getattr(disease_layer.activation, "__name__", "")
        if activation_name != "softmax":
            raise ValueError(
                "The saved model uses an unsupported output format. "
                "Run 'py -3.12 train.py' to retrain."
            )

    class_names: list[str] = _read_json(CLASS_NAMES_PATH)
    descriptions: dict[str, Any] = _read_json(DESCRIPTIONS_PATH)
    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(n, str) for n in class_names)
    ):
        raise ValueError(f"{CLASS_NAMES_PATH} must be a non-empty JSON list of strings.")
    if not isinstance(descriptions, dict):
        raise ValueError(f"{DESCRIPTIONS_PATH} must be a JSON object.")
    missing = set(class_names) - descriptions.keys()
    if missing:
        raise ValueError(
            "Missing educational descriptions for: " + ", ".join(sorted(missing))
        )

    if prediction_thresholds is None:
        if loaded_from_disk:
            prediction_thresholds = _read_prediction_thresholds(PREDICTION_THRESHOLDS_PATH)
        else:
            # Test injection: set sensible defaults
            prediction_thresholds = {
                "eye_threshold": 0.5,
                "ood_threshold": DEFAULT_OOD_THRESHOLD,
                "class_thresholds": {},
            }
    # Ensure all keys are present even when caller only passes eye_threshold
    eye_threshold = prediction_thresholds.get("eye_threshold", 0.5)
    ood_threshold = prediction_thresholds.get("ood_threshold", DEFAULT_OOD_THRESHOLD)
    class_thresholds: dict[str, float] = prediction_thresholds.get("class_thresholds", {})
    if (
        not isinstance(eye_threshold, (int, float))
        or isinstance(eye_threshold, bool)
        or not 0 <= eye_threshold <= 1
    ):
        raise ValueError("prediction_thresholds contains an invalid eye_threshold.")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    # ------------------------------------------------------------------ #
    #  Error handlers
    # ------------------------------------------------------------------ #

    @app.errorhandler(413)
    def upload_too_large(_error: Exception) -> tuple[str, int]:
        return (
            render_template(
                "index.html",
                error="The image is too large. Please upload a file smaller than 8 MB.",
                result=None,
                image_data=None,
            ),
            413,
        )

    # ------------------------------------------------------------------ #
    #  Main route
    # ------------------------------------------------------------------ #

    @app.route("/", methods=["GET", "POST"])
    def index() -> str | tuple[str, int]:
        if request.method == "GET":
            return render_template("index.html", error=None, result=None, image_data=None)

        # --- File validation ---
        uploaded_file = request.files.get("image")
        if uploaded_file is None or not uploaded_file.filename:
            return render_template(
                "index.html",
                error="Choose an image file before submitting.",
                result=None,
                image_data=None,
            ), 400
        if Path(uploaded_file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            return render_template(
                "index.html",
                error="Unsupported file type. Use JPG, PNG, BMP, or WEBP.",
                result=None,
                image_data=None,
            ), 400

        image_bytes = uploaded_file.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            return render_template(
                "index.html",
                error="The image is too large. Please upload a file smaller than 8 MB.",
                result=None,
                image_data=None,
            ), 413

        # --- Image decoding ---
        try:
            with Image.open(io.BytesIO(image_bytes)) as src:
                src.verify()
            with Image.open(io.BytesIO(image_bytes)) as src:
                if max(src.size) > 8192:
                    return render_template(
                        "index.html",
                        error="The image dimensions are too large to process.",
                        result=None,
                        image_data=None,
                    ), 400
                image_format = src.format
                mime_type = FORMAT_MIME_TYPES.get(image_format or "")
                if mime_type is None:
                    return render_template(
                        "index.html",
                        error="The uploaded file is not a supported image format.",
                        result=None,
                        image_data=None,
                    ), 400
                image = ImageOps.exif_transpose(src).convert("RGB")
                image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return render_template(
                "index.html",
                error="The selected file could not be read as a valid image.",
                result=None,
                image_data=None,
            ), 400

        # --- Model inference (with TTA) ---
        image_array = np.asarray(image, dtype=np.float32)
        disease_probs, eye_prob_arr = _tta_predict(model, image_array)

        # Validate outputs
        n_classes = len(class_names)
        if (
            disease_probs.shape != (n_classes,)
            or eye_prob_arr.shape != (1,)
            or not np.isfinite(disease_probs).all()
            or not np.isfinite(eye_prob_arr).all()
            or np.any(disease_probs < 0)
            or np.any(disease_probs > 1)
            or not np.allclose(disease_probs.sum(), 1.0, rtol=0.0, atol=1e-2)
            or np.any(eye_prob_arr < 0)
            or np.any(eye_prob_arr > 1)
        ):
            raise ValueError(
                "The model returned invalid scores. Retrain with the current training code."
            )

        eye_confidence = float(eye_prob_arr[0])

        # ------------------------------------------------------------------ #
        #  Decision tree
        # ------------------------------------------------------------------ #

        # Step 1: Is this a retinal image at all?
        if eye_confidence < eye_threshold:
            result = {
                "kind": "not_eye",
                "eye_confidence": round(eye_confidence * 100, 1),
            }

        else:
            # Step 2: Rank all 10 disease classes
            ranked = sorted(enumerate(disease_probs.tolist()), key=lambda x: -x[1])
            top_index, top_prob = ranked[0]
            max_prob = float(top_prob)

            # Step 3: Is the disease one of the 10 known classes?
            #   We require BOTH signals to fire before flagging OOD:
            #   (a) max softmax probability below OOD threshold (model is uncertain), AND
            #   (b) normalised entropy above 0.75 (mass is spread across many classes)
            #   This avoids flagging in-distribution images where the model is simply
            #   split between two similar classes (e.g. DR vs Glaucoma).
            entropy = _normalised_entropy(disease_probs)
            is_unknown_disease = max_prob < ood_threshold and entropy > 0.75

            if is_unknown_disease:
                # Retinal image, but disease does not match any of the 10 classes
                # with sufficient confidence.  Show the closest match for reference.
                result = {
                    "kind": "unknown_disease",
                    "eye_confidence": round(eye_confidence * 100, 1),
                    "closest_class": class_names[top_index],
                    "closest_confidence": round(max_prob * 100, 1),
                    "entropy_pct": round(entropy * 100, 1),
                    "ood_threshold_pct": round(ood_threshold * 100, 1),
                }

            else:
                # Known disease — build top-3 predictions
                top3 = [
                    {
                        "class_name": class_names[idx],
                        "confidence": round(conf * 100, 1),
                        "description": descriptions[class_names[idx]],
                    }
                    for idx, conf in ranked[:3]
                ]
                result = {
                    "kind": "eye",
                    "eye_confidence": round(eye_confidence * 100, 1),
                    "predictions": top3,
                    "confidence_tier": _confidence_tier(max_prob),
                    "entropy_pct": round(entropy * 100, 1),
                }

        image_data = (
            f"data:{mime_type};base64,"
            f"{base64.b64encode(image_bytes).decode('ascii')}"
        )
        return render_template("index.html", error=None, result=result, image_data=image_data)

    # ------------------------------------------------------------------ #
    #  Evaluation route
    # ------------------------------------------------------------------ #

    @app.route("/evaluation")
    def evaluation() -> str:
        metrics_path = REPORT_DIR / "test_metrics.json"
        confusion_path = REPORT_DIR / "confusion_matrix.csv"
        curves_path = REPORT_DIR / "training_curves.png"
        if not metrics_path.is_file() or not confusion_path.is_file():
            abort(404, description="Run train.py first to create evaluation reports.")
        if not curves_path.is_file():
            abort(404, description="Training curves unavailable; run train.py again.")

        metrics = _read_json(metrics_path)
        class_names_eval = metrics.get("class_names")
        if not isinstance(class_names_eval, list) or not class_names_eval:
            raise ValueError("test_metrics.json must include its class_names list.")
        with confusion_path.open(encoding="utf-8", newline="") as file:
            confusion_rows = list(csv.DictReader(file))
        if [row.get("class") for row in confusion_rows] != class_names_eval:
            raise ValueError("Confusion data does not match class_names.")

        class_metrics = []
        for row in confusion_rows:
            tp = int(row["true_positive"])
            fp = int(row["false_positive"])
            fn = int(row["false_negative"])
            support = int(row["support"])
            prec  = tp / (tp + fp) if tp + fp else 0.0
            rec   = tp / (tp + fn) if tp + fn else 0.0
            f1val = 2.0 * prec * rec / (prec + rec) if prec + rec else 0.0
            class_metrics.append(
                {
                    "name": row["class"],
                    "precision": prec,
                    "recall": rec,
                    "f1": f1val,
                    "support": support,
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "true_negative": int(row["true_negative"]),
                }
            )

        return render_template(
            "evaluation.html",
            metrics=metrics,
            class_metrics=class_metrics,
            class_names=class_names_eval,
        )

    @app.route("/evaluation/training-curves.png")
    def training_curves() -> Any:
        curves_path = REPORT_DIR / "training_curves.png"
        if not curves_path.is_file():
            abort(404, description="Training curves unavailable; run train.py first.")
        return send_file(curves_path, mimetype="image/png", conditional=True)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
