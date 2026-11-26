"""Train and evaluate a MobileNetV2 eye-image classifier."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from public_data import (
    ImageSample,
    collect_non_eye_samples,
    split_grouped_samples,
)


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Original Dataset"
AUGMENTED_DIR = PROJECT_DIR / "Augmented Dataset"
COCO_DIR = PROJECT_DIR / "COCO" / "val2017"
HARD_NEGATIVE_DIR = PROJECT_DIR / "Hard Negative Dataset"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_PATH = MODEL_DIR / "eye_cnn.keras"
PREDICTION_THRESHOLDS_PATH = MODEL_DIR / "prediction_thresholds.json"
CLASS_NAMES_PATH = PROJECT_DIR / "class_names.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGE_SIZE = (224, 224)
SEED = 42
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15
BATCH_SIZE = 32
EPOCHS = 20
FINE_TUNE_EPOCHS = 12
FINE_TUNE_LAYERS = 50
MIN_TRAIN_SAMPLES_PER_CLASS = 250
AUGMENTED_DUPLICATE_DISTANCE = 16
PHASH_IMAGE_SIZE = 32
PHASH_LOW_FREQUENCIES = 8
AUTOTUNE = tf.data.AUTOTUNE


def _make_dct_basis(size: int) -> np.ndarray:
    positions = np.arange(size, dtype=np.float32)
    basis = np.cos(
        np.pi * (2 * positions[None, :] + 1) * positions[:, None] / (2 * size)
    )
    basis[0] *= np.sqrt(1 / size)
    basis[1:] *= np.sqrt(2 / size)
    return basis


PHASH_DCT_BASIS = _make_dct_basis(PHASH_IMAGE_SIZE)


def _perceptual_hash(image: Image.Image) -> int:
    """Create a grayscale perceptual hash robust to mild color and lighting changes."""
    resized = image.convert("L").resize(
        (PHASH_IMAGE_SIZE, PHASH_IMAGE_SIZE), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(resized, dtype=np.float32)
    coefficients = PHASH_DCT_BASIS @ pixels @ PHASH_DCT_BASIS.T
    low_frequencies = coefficients[:PHASH_LOW_FREQUENCIES, :PHASH_LOW_FREQUENCIES]
    median = np.median(low_frequencies.ravel()[1:])
    value = 0
    for bit in (low_frequencies > median).ravel():
        value = (value << 1) | int(bit)
    return value


def _transformed_perceptual_hashes(path: Path) -> list[int]:
    with Image.open(path) as source_image:
        image = source_image.convert("L").resize(
            (PHASH_IMAGE_SIZE, PHASH_IMAGE_SIZE), Image.Resampling.LANCZOS
        )

    hashes = []
    for angle in (0, 90, 180, 270):
        rotated = image.rotate(angle, expand=False)
        hashes.append(_perceptual_hash(rotated))
        hashes.append(_perceptual_hash(ImageOps.mirror(rotated)))
    return hashes


def collect_augmented_training_data(
    class_names: list[str],
    validation_paths: list[Path],
    test_paths: list[Path],
    augmented_dir: Path = AUGMENTED_DIR,
) -> tuple[list[Path], list[str]]:
    """Use augmented images for training, excluding variants of held-out originals."""
    if not augmented_dir.is_dir():
        print(f"No augmented dataset found at {augmented_dir}; using original training data only.")
        return [], []

    augmented_class_dirs = {
        path.name: path for path in augmented_dir.iterdir() if path.is_dir()
    }
    if set(augmented_class_dirs) != set(class_names):
        raise ValueError(
            "Augmented dataset class folders must exactly match Original Dataset. "
            f"Missing: {sorted(set(class_names) - set(augmented_class_dirs))}; "
            f"unexpected: {sorted(set(augmented_class_dirs) - set(class_names))}."
        )

    print(
        "Checking augmented images against "
        f"{len(validation_paths) + len(test_paths)} held-out original images...",
        flush=True,
    )
    heldout_hashes: dict[str, list[int]] = {name: [] for name in class_names}
    for path in validation_paths + test_paths:
        class_name = path.parent.name
        heldout_hashes[class_name].extend(_transformed_perceptual_hashes(path))

    training_paths: list[Path] = []
    training_labels: list[str] = []
    excluded_counts: dict[str, int] = {}
    for class_name in class_names:
        class_dir = augmented_class_dirs[class_name]
        files = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        print(
            f"Checking augmented class '{class_name}' ({len(files)} images)...",
            flush=True,
        )
        class_hashes = heldout_hashes[class_name]
        excluded_count = 0
        for path in files:
            with Image.open(path) as source_image:
                candidate_hash = _perceptual_hash(source_image)
            nearest_distance = min(
                (candidate_hash ^ heldout_hash).bit_count()
                for heldout_hash in class_hashes
            )
            if nearest_distance <= AUGMENTED_DUPLICATE_DISTANCE:
                excluded_count += 1
                continue
            training_paths.append(path)
            training_labels.append(class_name)
        excluded_counts[class_name] = excluded_count

    print(
        "Augmented images excluded as held-out duplicates:",
        dict(sorted(excluded_counts.items())),
    )
    print(f"Safe augmented images added to training: {len(training_paths)}")
    return training_paths, training_labels


def collect_dataset(
    raw_dir: Path = RAW_DIR,
) -> tuple[list[Path], list[str], list[str]]:
    """Return image paths, their class names, and the sorted class-name list."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {raw_dir}. Place 'Original Dataset' beside train.py."
        )

    class_dirs = sorted(path for path in raw_dir.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class folders in {raw_dir}.")

    class_names = [path.name for path in class_dirs]
    image_paths: list[Path] = []
    labels: list[str] = []
    for class_dir in class_dirs:
        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(files) < 3:
            raise ValueError(
                f"Class '{class_dir.name}' has {len(files)} supported images; "
                "at least 3 are needed for stratified train/validation/test splits."
            )
        image_paths.extend(files)
        labels.extend([class_dir.name] * len(files))

    return image_paths, labels, class_names


def split_dataset(
    image_paths: list[Path],
    labels: list[str],
) -> tuple[list[Path], list[Path], list[Path], list[str], list[str], list[str]]:
    """Create reproducible, stratified 70/15/15 train/validation/test splits."""
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        image_paths,
        labels,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=labels,
    )
    validation_share_of_train_val = VALIDATION_FRACTION / (
        1.0 - TEST_FRACTION
    )
    train_paths, validation_paths, train_labels, validation_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=validation_share_of_train_val,
        random_state=SEED,
        stratify=train_val_labels,
    )
    return (
        train_paths,
        validation_paths,
        test_paths,
        train_labels,
        validation_labels,
        test_labels,
    )


def split_training_sources() -> tuple[
    list[ImageSample],
    list[ImageSample],
    list[ImageSample],
    list[str],
]:
    """Split the original eye images and COCO non-eye images."""
    original_paths, original_labels, original_class_names = collect_dataset(
        RAW_DIR
    )
    (
        original_train_paths,
        original_validation_paths,
        original_test_paths,
        original_train_labels,
        original_validation_labels,
        original_test_labels,
    ) = split_dataset(original_paths, original_labels)

    def original_samples(
        paths: list[Path], labels: list[str], source: str
    ) -> list[ImageSample]:
        return [
            ImageSample(
                path=path,
                labels=(label,),
                is_eye=True,
                source=source,
                group_id=f"{path.parent.name}/{path.name}",
            )
            for path, label in zip(paths, labels)
        ]

    original_train = original_samples(
        original_train_paths, original_train_labels, "Original Dataset"
    )
    original_validation = original_samples(
        original_validation_paths, original_validation_labels, "Original Dataset"
    )
    original_test = original_samples(
        original_test_paths, original_test_labels, "Original Dataset"
    )

    non_eye_samples = collect_non_eye_samples(COCO_DIR)
    if HARD_NEGATIVE_DIR.is_dir():
        hard_negative_samples = collect_non_eye_samples(
            HARD_NEGATIVE_DIR, source="Hard Negative Dataset"
        )
        non_eye_samples.extend(hard_negative_samples)
        print(
            f"Added {len(hard_negative_samples)} hard-negative images from "
            f"{HARD_NEGATIVE_DIR}."
        )
    non_eye_splits = split_grouped_samples(non_eye_samples, seed=SEED + 1)
    train_samples = original_train + non_eye_splits[0]
    validation_samples = original_validation + non_eye_splits[1]
    test_samples = original_test + non_eye_splits[2]

    augmented_paths, augmented_labels = collect_augmented_training_data(
        original_class_names,
        original_validation_paths,
        original_test_paths,
        AUGMENTED_DIR,
    )
    train_samples.extend(
        ImageSample(
            path=path,
            labels=(label,),
            is_eye=True,
            source="Augmented Dataset",
            group_id=f"{path.parent.name}/{path.name}",
        )
        for path, label in zip(augmented_paths, augmented_labels)
    )

    return train_samples, validation_samples, test_samples, original_class_names


def make_training_dataset(
    samples: list[ImageSample],
    class_to_index: dict[str, int],
    *,
    shuffle: bool,
    class_weights: dict[str, float] | None = None,
) -> tf.data.Dataset:
    """Decode images into one disease class and one eye/non-eye target."""
    disease_targets = np.zeros((len(samples), len(class_to_index)), dtype=np.float32)
    eye_targets = np.zeros((len(samples), 1), dtype=np.float32)
    disease_sample_weights = np.zeros(len(samples), dtype=np.float32)
    paths = []
    for row_index, sample in enumerate(samples):
        paths.append(str(sample.path))
        eye_targets[row_index, 0] = float(sample.is_eye)
        if sample.is_eye:
            if len(sample.labels) != 1:
                raise ValueError(
                    f"Eye training sample must have exactly one class label: {sample.path}"
                )
            label = sample.labels[0]
            if label not in class_to_index:
                raise ValueError(f"Unknown disease label '{label}' in {sample.path}.")
            disease_targets[row_index, class_to_index[label]] = 1.0
            disease_sample_weights[row_index] = (
                class_weights.get(label, 1.0) if class_weights else 1.0
            )
        elif sample.labels:
            raise ValueError(
                f"Non-eye training sample must not have disease labels: {sample.path}"
            )
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, disease_targets, eye_targets, disease_sample_weights)
    )
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(samples), seed=SEED, reshuffle_each_iteration=True
        )

    def load_image(
        path: tf.Tensor,
        disease_target: tf.Tensor,
        eye_target: tf.Tensor,
        disease_sample_weight: tf.Tensor,
    ) -> tuple[
        tf.Tensor,
        dict[str, tf.Tensor],
        dict[str, tf.Tensor],
    ]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(
            image_bytes, channels=3, expand_animations=False
        )
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, IMAGE_SIZE)
        return (
            tf.cast(image, tf.float32),
            {"disease_labels": disease_target, "eye_image": eye_target},
            {
                "disease_labels": disease_sample_weight,
                "eye_image": tf.constant(1.0, dtype=tf.float32),
            },
        )

    return (
        dataset.map(load_image, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )


def build_model(number_of_classes: int) -> tf.keras.Model:
    """Build one shared CNN with disease and eye/non-eye outputs."""
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.18),
            tf.keras.layers.RandomZoom(0.20),
            tf.keras.layers.RandomTranslation(0.10, 0.10, fill_mode="reflect"),
            tf.keras.layers.RandomBrightness(0.30, value_range=(0, 255)),
            tf.keras.layers.RandomContrast(0.35),
        ],
        name="data_augmentation",
    )
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
        name="mobilenetv2_backbone",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="fundus_image")
    images = augmentation(inputs)
    images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
    # Simulate different fundus cameras / sensor noise in [-1, 1] space
    images = tf.keras.layers.GaussianNoise(0.06)(images)
    features = base_model(images, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)

    # Dedicated regularised projection head for disease classification
    disease_hidden = tf.keras.layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="disease_projection",
    )(features)
    disease_hidden = tf.keras.layers.BatchNormalization(name="disease_bn")(disease_hidden)
    disease_hidden = tf.keras.layers.Dropout(0.4)(disease_hidden)
    disease_outputs = tf.keras.layers.Dense(
        number_of_classes, activation="softmax", name="disease_labels"
    )(disease_hidden)

    eye_output = tf.keras.layers.Dense(
        1, activation="sigmoid", name="eye_image"
    )(features)
    outputs = {"disease_labels": disease_outputs, "eye_image": eye_output}
    model = tf.keras.Model(inputs, outputs, name="eye_disease_mobilenetv2")
    compile_model(model, learning_rate=1e-3)
    return model


def compile_model(
    model: tf.keras.Model, *, learning_rate: float
) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "disease_labels": tf.keras.losses.CategoricalCrossentropy(
                label_smoothing=0.05
            ),
            "eye_image": "binary_crossentropy",
        },
        loss_weights={"disease_labels": 1.0, "eye_image": 1.0},
        weighted_metrics={
            "disease_labels": [
                tf.keras.metrics.CategoricalAccuracy(name="categorical_accuracy")
            ],
            "eye_image": [tf.keras.metrics.BinaryAccuracy(name="binary_accuracy")],
        },
    )


def fine_tune_top_layers(model: tf.keras.Model) -> None:
    """Unfreeze only the final backbone layers and keep batch norm frozen."""
    base_model = model.get_layer("mobilenetv2_backbone")
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, learning_rate=1e-5)


def save_training_curves(
    history: tf.keras.callbacks.History,
    output_path: Path,
) -> None:
    """Save disease-class accuracy, eye-detection accuracy, and loss curves."""
    history_values = history.history
    required_metrics = (
        "disease_labels_categorical_accuracy",
        "val_disease_labels_categorical_accuracy",
        "eye_image_binary_accuracy",
        "val_eye_image_binary_accuracy",
        "loss",
        "val_loss",
    )
    missing_metrics = [name for name in required_metrics if name not in history_values]
    if missing_metrics:
        raise ValueError(
            "Training history is missing required metrics: "
            + ", ".join(missing_metrics)
        )

    epochs = range(1, len(history_values["loss"]) + 1)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for axis, title, train_key, validation_key in (
        (
            axes[0],
            "Disease-class accuracy",
            "disease_labels_categorical_accuracy",
            "val_disease_labels_categorical_accuracy",
        ),
        (
            axes[1],
            "Eye / non-eye accuracy",
            "eye_image_binary_accuracy",
            "val_eye_image_binary_accuracy",
        ),
    ):
        axis.plot(epochs, history_values[train_key], label="Training")
        axis.plot(epochs, history_values[validation_key], label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Accuracy")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)
        axis.legend()

    axes[2].plot(epochs, history_values["loss"], label="Training")
    axes[2].plot(epochs, history_values["val_loss"], label="Validation")
    axes[2].set_title("Combined loss")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    figure.suptitle("Training History")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def select_thresholds(
    eye_targets: np.ndarray,
    eye_probabilities: np.ndarray,
) -> dict[str, object]:
    """Choose a validation-balanced eye/non-eye threshold."""
    candidates = np.linspace(0.10, 0.99, 90)
    eye_labels = eye_targets.reshape(-1).astype(np.int32)
    eye_scores = []
    for threshold in candidates:
        predictions = (eye_probabilities.reshape(-1) >= threshold).astype(np.int32)
        true_positive = int(np.sum((eye_labels == 1) & (predictions == 1)))
        true_negative = int(np.sum((eye_labels == 0) & (predictions == 0)))
        positive_count = int(np.sum(eye_labels == 1))
        negative_count = int(np.sum(eye_labels == 0))
        sensitivity = true_positive / positive_count if positive_count else 0.0
        specificity = true_negative / negative_count if negative_count else 0.0
        eye_scores.append((sensitivity + specificity) / 2)
    best_eye_score = max(eye_scores)
    best_eye_candidates = [
        float(candidate)
        for candidate, score in zip(candidates, eye_scores)
        if score == best_eye_score
    ]
    eye_threshold = min(best_eye_candidates, key=lambda value: abs(value - 0.5))
    return {"eye_threshold": eye_threshold}


def _prediction_outputs(
    model: tf.keras.Model, dataset: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray]:
    outputs = model.predict(dataset, verbose=1)
    if not isinstance(outputs, dict) or set(outputs) != {"disease_labels", "eye_image"}:
        raise ValueError("The trained model must return disease_labels and eye_image.")
    disease_probabilities = np.asarray(outputs["disease_labels"], dtype=np.float32)
    eye_probabilities = np.asarray(outputs["eye_image"], dtype=np.float32)
    if (
        disease_probabilities.ndim != 2
        or eye_probabilities.shape != (disease_probabilities.shape[0], 1)
        or not np.isfinite(disease_probabilities).all()
        or not np.isfinite(eye_probabilities).all()
        or np.any(disease_probabilities < 0)
        or np.any(disease_probabilities > 1)
        or not np.allclose(
            disease_probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-3
        )
        or np.any(eye_probabilities < 0)
        or np.any(eye_probabilities > 1)
    ):
        raise ValueError(
            "The trained model returned invalid scores; the disease output "
            "must use the single-class softmax."
        )
    return disease_probabilities, eye_probabilities


def _targets_from_samples(
    samples: list[ImageSample], class_to_index: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    disease_targets = np.zeros((len(samples), len(class_to_index)), dtype=np.int32)
    eye_targets = np.zeros((len(samples), 1), dtype=np.int32)
    for row_index, sample in enumerate(samples):
        eye_targets[row_index, 0] = int(sample.is_eye)
        if sample.is_eye:
            if len(sample.labels) != 1:
                raise ValueError(
                    f"Eye sample must have exactly one class label: {sample.path}"
                )
            disease_targets[row_index, class_to_index[sample.labels[0]]] = 1
    return disease_targets, eye_targets


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    train_samples, validation_samples, test_samples, class_names = (
        split_training_sources()
    )
    class_to_index = {name: index for index, name in enumerate(class_names)}
    for class_name in class_names:
        if not any(class_name in sample.labels for sample in train_samples):
            raise ValueError(
                f"No positive training examples were found for '{class_name}'."
            )

    print(f"Disease labels ({len(class_names)}): {class_names}")
    for split_name, samples in (
        ("Training", train_samples),
        ("Validation", validation_samples),
        ("Test", test_samples),
    ):
        print(
            f"{split_name} image counts by source:",
            dict(sorted(Counter(sample.source for sample in samples).items())),
        )
        print(
            f"{split_name} eye/non-eye counts:",
            dict(sorted(Counter("eye" if sample.is_eye else "non-eye" for sample in samples).items())),
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Oversample minority eye classes in the training split so every class
    # appears regularly in batches without leaking into validation/test.
    rng = random.Random(SEED)
    balanced_train_samples = [s for s in train_samples if not s.is_eye]
    for class_name in class_names:
        class_samples = [
            s for s in train_samples if s.is_eye and s.labels[0] == class_name
        ]
        while len(class_samples) < MIN_TRAIN_SAMPLES_PER_CLASS:
            class_samples.append(rng.choice(class_samples))
        balanced_train_samples.extend(class_samples)

    eye_class_counts = Counter(
        sample.labels[0] for sample in balanced_train_samples if sample.is_eye
    )
    eye_sample_count = sum(eye_class_counts.values())
    class_weights = {
        class_name: float(
            np.sqrt(eye_sample_count / (len(class_names) * count))
        )
        for class_name, count in eye_class_counts.items()
    }
    print("Balanced training eye counts:", dict(sorted(eye_class_counts.items())))
    print("Smoothed disease class weights:", class_weights)
    train_dataset = make_training_dataset(
        balanced_train_samples, class_to_index, shuffle=True, class_weights=class_weights
    )
    validation_dataset = make_training_dataset(
        validation_samples, class_to_index, shuffle=False
    )
    test_dataset = make_training_dataset(
        test_samples, class_to_index, shuffle=False
    )
    model = build_model(len(class_names))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6, verbose=1
        ),
    ]
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        shuffle=False,
        callbacks=callbacks,
    )
    warmup_best_val_loss = min(history.history["val_loss"])
    fine_tune_top_layers(model)
    fine_tuning_history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        initial_epoch=len(history.epoch),
        epochs=len(history.epoch) + FINE_TUNE_EPOCHS,
        shuffle=False,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1
            ),
        ],
    )
    if min(fine_tuning_history.history["val_loss"]) < warmup_best_val_loss:
        model.save(MODEL_PATH)
    history.history = {
        metric: history.history[metric] + fine_tuning_history.history[metric]
        for metric in history.history
    }

    training_curves_path = REPORT_DIR / "training_curves.png"
    save_training_curves(history, training_curves_path)
    training_history_path = REPORT_DIR / "training_history.json"
    training_history_path.write_text(
        json.dumps(
            {
                metric: [float(value) for value in values]
                for metric, values in history.history.items()
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    best_model = tf.keras.models.load_model(MODEL_PATH)
    validation_disease_targets, validation_eye_targets = _targets_from_samples(
        validation_samples, class_to_index
    )
    validation_disease_probabilities, validation_eye_probabilities = _prediction_outputs(
        best_model, validation_dataset
    )
    thresholds = select_thresholds(
        validation_eye_targets,
        validation_eye_probabilities,
    )
    # Calibrate OOD threshold (90% coverage on correctly classified val retinas)
    retinal_val_mask = validation_eye_targets.reshape(-1).astype(bool)
    ret_val_probs = validation_disease_probabilities[retinal_val_mask]
    ret_val_targets = validation_disease_targets[retinal_val_mask]
    correct_val = ret_val_probs.argmax(axis=1) == ret_val_targets.argmax(axis=1)
    correct_max_probs = ret_val_probs.max(axis=1)[correct_val]
    if len(correct_max_probs) > 0:
        ood_threshold = float(np.clip(np.percentile(correct_max_probs, 10.0), 0.10, 0.75))
    else:
        ood_threshold = 0.25
    thresholds["ood_threshold"] = ood_threshold
    PREDICTION_THRESHOLDS_PATH.write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    CLASS_NAMES_PATH.write_text(
        json.dumps(class_names, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    test_disease_targets, test_eye_targets = _targets_from_samples(
        test_samples, class_to_index
    )
    test_disease_probabilities, test_eye_probabilities = _prediction_outputs(
        best_model, test_dataset
    )
    test_top_classes = test_disease_probabilities.argmax(axis=1)
    test_disease_predictions = np.zeros_like(test_disease_targets)
    test_disease_predictions[np.arange(len(test_top_classes)), test_top_classes] = 1
    eye_threshold = float(thresholds["eye_threshold"])
    test_eye_predictions = (
        test_eye_probabilities.reshape(-1) >= eye_threshold
    ).astype(np.int32)
    retinal_test_mask = test_eye_targets.reshape(-1).astype(bool)
    retinal_test_targets = test_disease_targets[retinal_test_mask]
    retinal_test_predictions = test_disease_predictions[retinal_test_mask]
    accuracy = float(
        accuracy_score(retinal_test_targets, retinal_test_predictions)
    )
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        retinal_test_targets,
        retinal_test_predictions,
        average="weighted",
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1_score, _ = (
        precision_recall_fscore_support(
            retinal_test_targets,
            retinal_test_predictions,
            average="macro",
            zero_division=0,
        )
    )
    report = classification_report(
        retinal_test_targets,
        retinal_test_predictions,
        target_names=class_names,
        zero_division=0,
    )
    eye_precision, eye_recall, eye_f1, _ = precision_recall_fscore_support(
        test_eye_targets.reshape(-1),
        test_eye_predictions,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "accuracy": accuracy,
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1_score),
        "precision_macro": float(macro_precision),
        "recall_macro": float(macro_recall),
        "f1_macro": float(macro_f1_score),
        "test_image_count": len(test_samples),
        "test_retinal_image_count": int(np.sum(retinal_test_mask)),
        "class_names": class_names,
        "eye_detection": {
            "accuracy": float(accuracy_score(test_eye_targets.reshape(-1), test_eye_predictions)),
            "precision": float(eye_precision),
            "recall": float(eye_recall),
            "f1": float(eye_f1),
            "threshold": eye_threshold,
        },
        "test_images_by_source": dict(
            sorted(Counter(sample.source for sample in test_samples).items())
        ),
    }
    (REPORT_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    with (REPORT_DIR / "confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["class", "true_negative", "false_positive", "false_negative", "true_positive", "support"]
        )
        for class_index, class_name in enumerate(class_names):
            targets = retinal_test_targets[:, class_index].astype(bool)
            predictions = retinal_test_predictions[:, class_index].astype(bool)
            writer.writerow(
                [
                    class_name,
                    int(np.sum(~targets & ~predictions)),
                    int(np.sum(~targets & predictions)),
                    int(np.sum(targets & ~predictions)),
                    int(np.sum(targets & predictions)),
                    int(np.sum(targets)),
                ]
            )

    print("\nHeld-out single-label disease metrics:")
    for metric_name in (
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "f1_macro",
    ):
        print(f"{metric_name}: {metrics[metric_name]:.4f}")
    print("Eye/non-eye detection:", metrics["eye_detection"])
    print("\nClassification report:")
    print(report)
    print(f"Saved shared CNN: {MODEL_PATH}")
    print(f"Saved prediction thresholds: {PREDICTION_THRESHOLDS_PATH}")
    print(f"Saved class names: {CLASS_NAMES_PATH}")
    print(f"Saved training curves: {training_curves_path}")
    print(f"Saved training history: {training_history_path}")
    print(f"Saved reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
