"""PyTorch adaptation of the teacher's dataset loading helpers for the NEU-CLS steel surface defect project.

The official NEU-CLS archive is downloaded by the student and placed under data/.
This helper discovers the six class folders, removes byte-identical duplicate files,
and creates a common fixed test split plus a student-seed-specific train/validation
split. Images are returned as grayscale float tensors in the 0..255 range. An optional
central crop fraction can be applied before resizing for input-pipeline experiments.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn import functional as F
from PIL import Image

CLASS_NAMES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches",
)

CLASS_ALIASES = {
    "cr": "crazing",
    "crazing": "crazing",
    "in": "inclusion",
    "inclusion": "inclusion",
    "pa": "patches",
    "patch": "patches",
    "patches": "patches",
    "ps": "pitted_surface",
    "pittedsurface": "pitted_surface",
    "rs": "rolled_in_scale",
    "rolledinscale": "rolled_in_scale",
    "sc": "scratches",
    "scratch": "scratches",
    "scratches": "scratches",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
FIXED_TEST_SEED = 2026


def _normalise_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _discover_images(data_dir: Path) -> Tuple[Dict[str, List[Path]], int]:
    """Find images in class-named folders or files prefixed by the NEU class code."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    files_by_class: Dict[str, List[Path]] = {name: [] for name in CLASS_NAMES}
    seen_paths = set()

    for path in data_dir.rglob("*"):
        if not path.is_file() or path.suffix.casefold() not in IMAGE_SUFFIXES:
            continue
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)

        label_name = None
        for parent in path.parents:
            label_name = CLASS_ALIASES.get(_normalise_name(parent.name))
            if label_name is not None:
                break

        # Some redistributed copies place all files in one folder and use names
        # such as Cr_001.bmp, In_001.bmp, and so on.
        if label_name is None:
            prefix = path.stem.split("_")[0]
            label_name = CLASS_ALIASES.get(_normalise_name(prefix))

        if label_name is not None:
            files_by_class[label_name].append(path)

    for class_name in CLASS_NAMES:
        files_by_class[class_name] = sorted(files_by_class[class_name])

    missing = [name for name, paths in files_by_class.items() if not paths]
    if missing:
        raise FileNotFoundError(
            "Could not find images for these NEU-CLS classes: "
            + ", ".join(missing)
            + ". Extract the official NEU-CLS archive under the data/ directory. "
              "Expected folders such as Cr, In, Pa, PS, RS and Sc."
        )

    # Remove byte-identical duplicates before splitting, so identical files
    # cannot leak across train, validation and test. Conflicting labels are errors.
    digest_labels = {}
    unique_by_class: Dict[str, List[Path]] = {name: [] for name in CLASS_NAMES}
    duplicate_count = 0
    for class_name in CLASS_NAMES:
        for path in files_by_class[class_name]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            previous_label = digest_labels.get(digest)
            if previous_label is not None:
                if previous_label != class_name:
                    raise ValueError(
                        "The same image bytes were found with two different labels: "
                        f"{previous_label} and {class_name}. Please inspect the archive."
                    )
                duplicate_count += 1
                continue
            digest_labels[digest] = class_name
            unique_by_class[class_name].append(path)

    return unique_by_class, duplicate_count


class SteelDataset(Dataset):
    def __init__(self, paths, labels, image_size, crop_fraction):
        self.paths, self.labels = paths, labels
        self.image_size, self.crop_fraction = image_size, crop_fraction

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            pixels = np.array(image.convert('L'), dtype=np.float32)
        image = torch.from_numpy(pixels).unsqueeze(0)
        if self.crop_fraction < 1:
            height, width = image.shape[-2:]
            # Match the teacher's central_crop rounding rule.
            top = int((height - height * self.crop_fraction) / 2)
            left = int((width - width * self.crop_fraction) / 2)
            image = image[:, top:height-top, left:width-left]
        image = F.interpolate(image.unsqueeze(0), size=(self.image_size, self.image_size),
                              mode='bilinear', align_corners=False, antialias=True)[0]
        return image, self.labels[index]


def _make_dataset(paths, labels, image_size, batch_size, shuffle=False,
                  seed=0, crop_fraction=1.0):
    dataset = SteelDataset(paths, labels, image_size, crop_fraction)
    generator = torch.Generator().manual_seed(seed)
    # num_workers=0 avoids Windows notebook multiprocessing problems.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0)


def build_datasets(
    data_dir: str | Path,
    seed: int,
    image_size: int = 128,
    batch_size: int = 32,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.20,
    crop_fraction: float = 1.0,
):
    """Return train, validation and test PyTorch DataLoaders plus split metadata.

    crop_fraction=1.0 uses the full image; smaller values perform a centered crop
    before resizing. This is a zoom crop, not an aspect-ratio correction.

    The test partition is selected with the same fixed seed for every student.
    The remaining images are split into train and validation using the student's
    seed. With 300 images per class and default fractions, the expected split is
    204 train, 51 validation and 45 test images per class.
    """
    if image_size < 32:
        raise ValueError("image_size must be at least 32.")
    if not 0.5 <= crop_fraction <= 1.0:
        raise ValueError("crop_fraction must be between 0.5 and 1.0.")
    if not 0.0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5.")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5.")

    root = Path(data_dir)
    files_by_class, duplicate_count = _discover_images(root)

    split_paths = {"train": [], "validation": [], "test": []}
    split_labels = {"train": [], "validation": [], "test": []}
    counts = {split: {} for split in split_paths}

    for class_index, class_name in enumerate(CLASS_NAMES):
        paths = np.asarray(
            [str(path) for path in files_by_class[class_name]], dtype=object
        )
        if len(paths) < 10:
            raise ValueError(
                f"Class {class_name} has only {len(paths)} unique images; "
                "at least 10 are required for a meaningful split."
            )

        # This partition is identical for every student.
        test_rng = np.random.default_rng(FIXED_TEST_SEED + class_index * 101)
        order = test_rng.permutation(len(paths))
        n_test = max(1, int(round(len(paths) * test_fraction)))
        test_indices = order[:n_test]
        development_indices = order[n_test:]

        # Only the train/validation membership changes with the student seed.
        student_rng = np.random.default_rng(int(seed) + class_index * 1009)
        development_order = student_rng.permutation(development_indices)
        n_validation = max(
            1, int(round(len(development_indices) * validation_fraction))
        )
        validation_indices = development_order[:n_validation]
        train_indices = development_order[n_validation:]

        for split, indices in (
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        ):
            selected = paths[indices].tolist()
            split_paths[split].extend(selected)
            split_labels[split].extend([class_index] * len(selected))
            counts[split][class_name] = len(selected)

    train_ds = _make_dataset(
        split_paths["train"], split_labels["train"],
        image_size, batch_size, shuffle=True, seed=int(seed),
        crop_fraction=crop_fraction,
    )
    val_ds = _make_dataset(
        split_paths["validation"], split_labels["validation"],
        image_size, batch_size, crop_fraction=crop_fraction
    )
    test_ds = _make_dataset(
        split_paths["test"], split_labels["test"],
        image_size, batch_size, crop_fraction=crop_fraction
    )

    info = {
        "class_names": list(CLASS_NAMES),
        "counts_per_class": counts,
        "total_unique_images": sum(len(v) for v in files_by_class.values()),
        "exact_duplicate_files_removed": duplicate_count,
        "student_seed": int(seed),
        "fixed_test_seed": FIXED_TEST_SEED,
        "image_size": image_size,
        "batch_size": batch_size,
        "crop_fraction": float(crop_fraction),
    }
    return train_ds, val_ds, test_ds, info
