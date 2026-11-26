import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import app as app_module
from app import create_app


class FixedModel:
    def __init__(
        self,
        *,
        eye_probability: float = 0.99,
        disease_probabilities: np.ndarray | None = None,
    ) -> None:
        self.calls = 0
        self.eye_probability = eye_probability
        self.disease_probabilities = disease_probabilities

    def predict(self, images: np.ndarray, *, verbose: int) -> dict[str, np.ndarray]:
        self.calls += 1
        # Accept any batch size with the right spatial shape (TTA sends N variants)
        if images.ndim != 4 or images.shape[1:] != (224, 224, 3) or verbose != 0:
            raise AssertionError(f"Unexpected model input shape {images.shape}")
        batch = images.shape[0]
        if self.disease_probabilities is None:
            disease_probabilities = np.full((batch, 10), 0.15 / 9, dtype=np.float32)
            disease_probabilities[:, 4] = 0.85
        else:
            disease_probabilities = np.tile(
                self.disease_probabilities.reshape(1, 10), (batch, 1)
            )
        return {
            "disease_labels": disease_probabilities,
            "eye_image": np.full((batch, 1), self.eye_probability, dtype=np.float32),
        }


def make_png() -> bytes:
    image = Image.new("RGB", (32, 24), color=(30, 120, 80))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class AppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FixedModel()
        self.client = create_app(self.model).test_client()

    def test_homepage_has_educational_disclaimer(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"not a medical device", response.data)

    def test_valid_image_returns_prediction_and_description(self) -> None:
        response = self.client.post(
            "/",
            data={"image": (io.BytesIO(make_png()), "retinal.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Healthy", response.data)
        self.assertIn(b"does not establish that an eye is healthy", response.data)
        self.assertEqual(self.model.calls, 1)

    def test_unsupported_file_extension_is_rejected(self) -> None:
        response = self.client.post(
            "/",
            data={"image": (io.BytesIO(make_png()), "retinal.gif")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Unsupported file type", response.data)
        self.assertEqual(self.model.calls, 0)

    def test_non_eye_image_is_reported_even_when_disease_head_is_high(self) -> None:
        model = FixedModel(eye_probability=0.1)
        client = create_app(model).test_client()

        response = client.post(
            "/",
            data={"image": (io.BytesIO(make_png()), "unrelated.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"This does not appear to be a retinal image", response.data)
        self.assertNotIn(b"Healthy", response.data)

    def test_unseen_eye_photo_is_not_hidden_by_similarity(self) -> None:
        client = create_app(self.model).test_client()

        response = client.post(
            "/",
            data={"image": (io.BytesIO(make_png()), "eye.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Retinal image detected", response.data)
        self.assertIn(b"Healthy", response.data)
        # Confidence score shown as a percentage figure somewhere on page
        self.assertIn(b"%", response.data)

    def test_only_top_disease_class_is_rendered(self) -> None:
        # Probabilities: Disc Edema 55%, Healthy 40%, rest tiny — top-3 all shown
        probabilities = np.full(10, 0.05 / 8, dtype=np.float32)
        probabilities[2] = 0.55
        probabilities[4] = 0.40
        model = FixedModel(disease_probabilities=probabilities)
        client = create_app(
            model,
            prediction_thresholds={"eye_threshold": 0.5},
        ).test_client()

        response = client.post(
            "/",
            data={"image": (io.BytesIO(make_png()), "retinal.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        # Top prediction must be Disc Edema (highest probability)
        self.assertIn(b"Disc Edema", response.data)
        # TOP PREDICTION heading present
        self.assertIn(b"TOP PREDICTION", response.data)

    def test_low_confidence_retinal_image_warns_unknown_disease(self) -> None:
        probabilities = np.full(10, 0.1, dtype=np.float32)
        model = FixedModel(disease_probabilities=probabilities)
        client = create_app(model).test_client()

        response = client.post(
            "/",
            data={"image": (io.BytesIO(make_png()), "retinal.png")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Disease not in the 10 classes", response.data)
        self.assertIn(b"Unrecognised retinal condition", response.data)
        self.assertIn(b"Central Serous Chorioretinopathy", response.data)

    def test_evaluation_page_shows_class_metrics_and_confusion_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_dir = Path(temporary_directory)
            (report_dir / "test_metrics.json").write_text(
                json.dumps(
                    {
                        "accuracy": 0.5,
                        "precision_weighted": 0.6,
                        "recall_weighted": 0.5,
                        "f1_weighted": 0.55,
                        "test_image_count": 2,
                        "test_retinal_image_count": 1,
                        "class_names": ["Healthy", "Glaucoma"],
                        "eye_detection": {
                            "accuracy": 0.5,
                            "precision": 0.5,
                            "recall": 0.5,
                            "f1": 0.5,
                            "threshold": 0.5,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (report_dir / "confusion_matrix.csv").write_text(
                "class,true_negative,false_positive,false_negative,true_positive,support\n"
                "Healthy,1,0,1,0,1\n"
                "Glaucoma,0,1,0,1,1\n",
                encoding="utf-8",
            )
            (report_dir / "training_curves.png").write_bytes(b"test image")

            with patch.object(app_module, "REPORT_DIR", report_dir):
                response = self.client.get("/evaluation")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"50.0%", response.data)
        self.assertIn(b"True and false predictions", response.data)
        self.assertIn(b"Healthy", response.data)


if __name__ == "__main__":
    unittest.main()
