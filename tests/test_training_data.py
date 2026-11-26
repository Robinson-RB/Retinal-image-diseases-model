import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from public_data import ImageSample
from train import (
    collect_augmented_training_data,
    collect_dataset,
    make_training_dataset,
    select_thresholds,
    save_training_curves,
    split_dataset,
    split_training_sources,
)


class DatasetSplitTests(unittest.TestCase):
    def test_dataset_has_non_overlapping_stratified_70_15_15_splits(self) -> None:
        image_paths, labels, class_names = collect_dataset()
        (
            train_paths,
            validation_paths,
            test_paths,
            train_labels,
            validation_labels,
            test_labels,
        ) = split_dataset(image_paths, labels)

        self.assertEqual(
            len(train_paths) + len(validation_paths) + len(test_paths),
            len(image_paths),
        )
        self.assertAlmostEqual(len(train_paths) / len(image_paths), 0.70, delta=0.002)
        self.assertAlmostEqual(
            len(validation_paths) / len(image_paths), 0.15, delta=0.002
        )
        self.assertAlmostEqual(len(test_paths) / len(image_paths), 0.15, delta=0.002)
        self.assertFalse(set(train_paths) & set(validation_paths))
        self.assertFalse(set(train_paths) & set(test_paths))
        self.assertFalse(set(validation_paths) & set(test_paths))

        for class_name in class_names:
            self.assertIn(class_name, train_labels)
            self.assertIn(class_name, validation_labels)
            self.assertIn(class_name, test_labels)


class TrainingCurveTests(unittest.TestCase):
    def test_saves_accuracy_and_loss_plot(self) -> None:
        history = tf.keras.callbacks.History()
        history.history = {
            "disease_labels_categorical_accuracy": [0.4, 0.7],
            "val_disease_labels_categorical_accuracy": [0.3, 0.6],
            "eye_image_binary_accuracy": [0.8, 0.9],
            "val_eye_image_binary_accuracy": [0.7, 0.8],
            "loss": [1.2, 0.6],
            "val_loss": [1.5, 0.8],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "training_curves.png"
            save_training_curves(history, output_path)

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)


class AugmentedDataLeakageTests(unittest.TestCase):
    def test_excludes_augmented_variants_of_held_out_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            heldout_dir = root / "Original Dataset" / "Healthy"
            augmented_dir = root / "Augmented Dataset" / "Healthy"
            heldout_dir.mkdir(parents=True)
            augmented_dir.mkdir(parents=True)

            original = Image.new("RGB", (96, 96), color=(150, 100, 60))
            draw = ImageDraw.Draw(original)
            draw.ellipse((18, 18, 78, 78), outline=(25, 20, 15), width=5)
            draw.line((20, 25, 72, 66), fill=(40, 30, 20), width=4)
            heldout_path = heldout_dir / "heldout.png"
            original.save(heldout_path)

            flipped_path = augmented_dir / "flipped.png"
            original.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(flipped_path)
            unrelated_path = augmented_dir / "unrelated.png"
            unrelated = Image.new("RGB", (96, 96), color=(20, 160, 210))
            ImageDraw.Draw(unrelated).rectangle((12, 12, 82, 82), fill=(240, 240, 30))
            unrelated.save(unrelated_path)

            training_paths, training_labels = collect_augmented_training_data(
                ["Healthy"], [heldout_path], [], root / "Augmented Dataset"
            )

        self.assertEqual(training_paths, [unrelated_path])
        self.assertEqual(training_labels, ["Healthy"])


class SingleLabelTrainingTests(unittest.TestCase):
    def test_dataset_builds_one_hot_and_eye_targets_with_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            eye_path = root / "eye.png"
            non_eye_path = root / "table.png"
            Image.new("RGB", (20, 20), (120, 40, 20)).save(eye_path)
            Image.new("RGB", (20, 20), (20, 40, 120)).save(non_eye_path)
            samples = [
                ImageSample(eye_path, ("Healthy",), True, "test", "eye-1"),
                ImageSample(non_eye_path, (), False, "test", "table-1"),
            ]

            batch_images, targets, sample_weights = next(
                iter(
                    make_training_dataset(
                        samples,
                        {"Healthy": 0},
                        shuffle=False,
                        class_weights={"Healthy": 2.0},
                    )
                )
            )

        self.assertEqual(tuple(batch_images.shape), (2, 224, 224, 3))
        np.testing.assert_array_equal(
            targets["disease_labels"].numpy(), [[1.0], [0.0]]
        )
        np.testing.assert_array_equal(targets["eye_image"].numpy(), [[1.0], [0.0]])
        np.testing.assert_array_equal(
            sample_weights["disease_labels"].numpy(), [2.0, 0.0]
        )
        np.testing.assert_array_equal(
            sample_weights["eye_image"].numpy(), [1.0, 1.0]
        )

    def test_threshold_selection_only_controls_eye_rejection(self) -> None:
        thresholds = select_thresholds(
            np.asarray([[1], [1], [1], [0]], dtype=np.int32),
            np.asarray([[0.9], [0.8], [0.7], [0.1]]),
        )

        self.assertEqual(set(thresholds), {"eye_threshold"})
        self.assertGreaterEqual(thresholds["eye_threshold"], 0.1)
        self.assertLessEqual(thresholds["eye_threshold"], 0.99)

    def test_training_sources_use_original_and_coco(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_dir = root / "Original Dataset"
            coco_dir = root / "COCO" / "val2017"
            hard_negative_dir = root / "Hard Negative Dataset" / "moon"
            for class_index, class_name in enumerate(
                ("Glaucoma", "Healthy", "Myopia")
            ):
                class_dir = raw_dir / class_name
                class_dir.mkdir(parents=True)
                for image_index in range(12):
                    Image.new(
                        "RGB",
                        (20, 20),
                        (class_index * 40, image_index * 10, 50),
                    ).save(class_dir / f"{image_index}.jpg")
            coco_dir.mkdir(parents=True)
            for image_index in range(8):
                Image.new("RGB", (20, 20), (image_index * 10, 50, 80)).save(
                    coco_dir / f"{image_index}.jpg"
                )
            hard_negative_dir.mkdir(parents=True)
            for image_index in range(8):
                Image.new("RGB", (20, 20), (image_index * 10, 80, 120)).save(
                    hard_negative_dir / f"{image_index}.jpg"
                )

            with (
                patch("train.RAW_DIR", raw_dir),
                patch("train.AUGMENTED_DIR", root / "missing-augmented"),
                patch("train.COCO_DIR", coco_dir),
                patch("train.HARD_NEGATIVE_DIR", hard_negative_dir.parent),
            ):
                train, validation, test, class_names = split_training_sources()

        self.assertEqual(class_names, ["Glaucoma", "Healthy", "Myopia"])
        all_samples = train + validation + test
        self.assertEqual(
            {sample.source for sample in all_samples},
            {"Original Dataset", "COCO", "Hard Negative Dataset"},
        )
        self.assertTrue(
            all(not sample.labels for sample in all_samples if not sample.is_eye)
        )


if __name__ == "__main__":
    unittest.main()
