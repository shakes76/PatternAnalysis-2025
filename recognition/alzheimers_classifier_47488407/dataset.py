from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import WeightedRandomSampler


@dataclass
class SubjectEntry:
    subject_id: str
    image_path: Path
    label: int


@dataclass
class SliceEntry:
    subject: SubjectEntry
    slice_index: int


def load_splits(path: Path) -> Dict[str, List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required_keys = {"train", "val", "test"}
    missing_keys = required_keys - data.keys()
    if missing_keys:
        raise ValueError(f"Splits file missing keys: {sorted(missing_keys)}")

    normalized: Dict[str, List[Dict[str, str]]] = {}
    for split_name in required_keys:
        items = data[split_name]
        if not isinstance(items, list):
            raise ValueError(f"Split '{split_name}' must be a list.")
        if not items:
            raise ValueError(f"Split '{split_name}' is empty; expected at least one entry.")

        processed: List[Dict[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each split entry must be an object with id, path, and label.")
            subject_id = item.get("id") or item.get("subject_id")
            relative_path = item.get("path") or item.get("image_path")
            label = item.get("label")
            if not subject_id or not relative_path or label is None:
                raise ValueError("Each split entry requires id, path, and label.")
            processed.append(
                {"id": str(subject_id), "path": str(relative_path), "label": str(label)}
            )
        normalized[split_name] = processed

    return normalized


class AdniSlicesDataset(Dataset):
    def __init__(
        self,
        root: Path,
        splits_file: Path,
        split: str,
        transform=None,
        target_transform=None,
        label_map: Optional[Dict[str, int]] = None,
        slice_axis: int = 2,
        slice_fraction: Sequence[float] = (0.2, 0.8),
    ):
        self.root = Path(root)
        self.splits_file = Path(splits_file)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.label_map = label_map or {"CN": 0, "AD": 1}
        self.slice_axis = slice_axis
        self.slice_fraction = tuple(slice_fraction)
        if len(self.slice_fraction) != 2:
            raise ValueError("slice_fraction must contain two floats (start, end).")
        if not 0.0 <= self.slice_fraction[0] < self.slice_fraction[1] <= 1.0:
            raise ValueError("slice_fraction bounds must satisfy 0 <= start < end <= 1.")

        split_mapping = load_splits(self.splits_file)
        if split not in split_mapping:
            raise ValueError(f"Unknown split '{split}'. Expected one of {list(split_mapping)}.")

        self._raw_entries = split_mapping[split]
        self.subjects: List[SubjectEntry] = self._build_index()
        self.slice_entries: List[SliceEntry] = self._expand_slices()
        self._subject_cache: Dict[str, Tuple[nib.Nifti1Image, np.ndarray]] = {}

    def _build_index(self) -> List[SubjectEntry]:
        entries: List[SubjectEntry] = []
        for item in self._raw_entries:
            candidate = (self.root / item["path"]).expanduser()
            if not candidate.exists():
                raise FileNotFoundError(f"Missing volume for subject {item['id']}: {candidate}")
            label_str = item["label"]
            if label_str not in self.label_map:
                raise KeyError(f"Label '{label_str}' not in label_map.")
            entries.append(
                SubjectEntry(
                    subject_id=item["id"],
                    image_path=candidate,
                    label=self.label_map[label_str],
                )
            )
        if not entries:
            raise RuntimeError(f"No subjects resolved for split '{self.split}'.")
        return entries

    def _expand_slices(self) -> List[SliceEntry]:
        slices: List[SliceEntry] = []
        for subject in self.subjects:
            _, data = self._get_volume(subject)
            shape = data.shape
            axis = self.slice_axis
            if axis < 0 or axis >= len(shape):
                raise ValueError(f"slice_axis {axis} out of range for volume shape {shape}")
            total = shape[axis]
            start = max(0, int(total * self.slice_fraction[0]))
            end = min(total, int(total * self.slice_fraction[1]))
            if start >= end:
                raise ValueError(f"Invalid slice range computed for subject {subject.subject_id}")
            for idx in range(start, end):
                slices.append(SliceEntry(subject=subject, slice_index=idx))
        if not slices:
            raise RuntimeError(f"No slices generated for split '{self.split}'.")
        return slices

    def __len__(self):
        return len(self.slice_entries)

    def __getitem__(self, index):
        entry = self.slice_entries[index]
        _, volume = self._get_volume(entry.subject)
        slice_data = self._extract_slice(volume, entry.slice_index)
        slice_data = self._normalize(slice_data)
        tensor = torch.from_numpy(slice_data.astype(np.float32))
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
        if self.transform:
            tensor = self.transform(tensor)
        tensor = tensor.contiguous().to(torch.float32)
        target = entry.subject.label
        if self.target_transform:
            target = self.target_transform(target)
        return tensor, target

    def _get_volume(self, subject: SubjectEntry):
        if subject.subject_id not in self._subject_cache:
            img = nib.load(subject.image_path)
            data = img.get_fdata().astype(np.float32)
            self._subject_cache[subject.subject_id] = (img, data)
        return self._subject_cache[subject.subject_id]

    def _extract_slice(self, volume: np.ndarray, idx: int):
        if self.slice_axis == 0:
            return volume[idx, :, :]
        if self.slice_axis == 1:
            return volume[:, idx, :]
        return volume[:, :, idx]

    def _normalize(self, slice_data: np.ndarray):
        mask = slice_data > 0
        if mask.any():
            values = slice_data[mask]
            mean = values.mean()
            std = values.std() + 1e-6
            slice_data = (slice_data - mean) / std
        else:
            slice_data = slice_data - slice_data.mean()
        slice_data = np.clip(slice_data, -5.0, 5.0)
        slice_data = (slice_data + 5.0) / 10.0
        return slice_data


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int = 224):
    train_transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return {"train": train_transform, "val": eval_transform, "test": eval_transform}


def build_dataloaders(
    data_root: Path,
    splits_file: Path,
    batch_size: int,
    num_workers: int,
    transforms=None,
    target_transform=None,
    label_map: Optional[Dict[str, int]] = None,
    slice_axis: int = 2,
    slice_fraction: Sequence[float] = (0.2, 0.8),
    oversample: bool = True,
):
    data_root = Path(data_root)
    splits_file = Path(splits_file)
    if transforms is None:
        transforms = build_transforms()

    datasets = {}
    for split in ("train", "val", "test"):
        datasets[split] = AdniSlicesDataset(
            root=data_root,
            splits_file=splits_file,
            split=split,
            transform=transforms.get(split) if transforms else None,
            target_transform=target_transform,
            label_map=label_map,
            slice_axis=slice_axis,
            slice_fraction=slice_fraction,
        )

    loaders = {}
    for split, dataset in datasets.items():
        if split == "train" and oversample:
            labels = [entry.subject.label for entry in dataset.slice_entries]
            class_counts = np.bincount(labels)
            class_weights = 1.0 / (class_counts + 1e-6)
            sample_weights = [class_weights[label] for label in labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=True,
            )
        else:
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=split == "train",
                num_workers=num_workers,
                pin_memory=True,
            )

    return loaders
