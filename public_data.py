"""Readers and grouped splits for the public eye and non-eye datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class ImageSample:
    path: Path
    labels: tuple[str, ...]
    is_eye: bool
    source: str
    group_id: str


def collect_non_eye_samples(
    non_eye_dir: Path, *, source: str = "COCO"
) -> list[ImageSample]:
    """Treat images from a non-eye source as non-eye examples."""
    if not non_eye_dir.is_dir():
        raise FileNotFoundError(
            f"Non-eye image folder not found: {non_eye_dir}."
        )
    paths = sorted(
        path
        for path in non_eye_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No supported images were found under {non_eye_dir}.")
    return [
        ImageSample(
            path=path,
            labels=(),
            is_eye=False,
            source=source,
            group_id=str(path.resolve()),
        )
        for path in paths
    ]


def split_grouped_samples(
    samples: list[ImageSample],
    *,
    seed: int,
) -> tuple[list[ImageSample], list[ImageSample], list[ImageSample]]:
    """Split samples by group so related images remain in the same split."""
    groups = sorted({sample.group_id for sample in samples})
    if len(groups) < 3:
        raise ValueError("At least three independent groups are required to split data.")

    train_groups, heldout_groups = train_test_split(
        groups, test_size=0.30, random_state=seed
    )
    validation_groups, test_groups = train_test_split(
        heldout_groups, test_size=0.50, random_state=seed
    )
    group_sets = (set(train_groups), set(validation_groups), set(test_groups))
    return tuple(
        [sample for sample in samples if sample.group_id in group_set]
        for group_set in group_sets
    )
