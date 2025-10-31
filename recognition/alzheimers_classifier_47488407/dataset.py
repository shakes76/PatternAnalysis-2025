"""Dataset helpers for the ADNI JPEG recognition task."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torchvision.transforms as T
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.sampler import WeightedRandomSampler
from torchvision.io import read_image


@dataclass
class SubjectEntry:
    subject_id: str
    label: int
    slice_paths: List[Path]


@dataclass
class SliceEntry:
    subject: SubjectEntry
    slice_path: Path


class SubjectBalancedSampler(Sampler[int]):
    """Sample slice indices by first picking subjects nearly uniformly."""

    def __init__(
        self,
        dataset: "AdniSlicesDataset",
        num_samples: Optional[int] = None,
        subject_weights: Optional[Dict[str, float]] = None,
    ):
        self.dataset = dataset
        self.subject_to_indices: Dict[str, List[int]] = {}
        for index, entry in enumerate(dataset.slice_entries):
            subject_id = entry.subject.subject_id
            self.subject_to_indices.setdefault(subject_id, []).append(index)
        self.subject_ids = list(self.subject_to_indices.keys())
        if not self.subject_ids:
            raise RuntimeError("SubjectBalancedSampler requires at least one subject.")
        self.num_samples = num_samples or len(dataset.slice_entries)
        weight_values = []
        if subject_weights is None:
            weight_values = [1.0 for _ in self.subject_ids]
        else:
            for subject_id in self.subject_ids:
                weight_values.append(float(subject_weights.get(subject_id, 1.0)))
        weights = torch.tensor(weight_values, dtype=torch.float32)
        if torch.all(weights <= 0):
            raise ValueError("subject_weights must contain positive values.")
        self.subject_probabilities = weights / weights.sum()

    def __iter__(self):
        # Pick subjects first so each person is sampled fairly.
        generator = torch.Generator()
        generator.manual_seed(torch.initial_seed())
        subject_choices = torch.multinomial(
            self.subject_probabilities,
            self.num_samples,
            replacement=True,
            generator=generator,
        )
        for subject_idx in subject_choices.tolist():
            subject_id = self.subject_ids[subject_idx]
            slice_indices = self.subject_to_indices[subject_id]
            slice_choice = torch.randint(
                len(slice_indices),
                (1,),
                generator=generator,
            ).item()
            yield slice_indices[slice_choice]

    def __len__(self):
        return self.num_samples


def load_splits(path: Path) -> Dict[str, List[Dict[str, str]]]:
    """Load the split manifest and verify the expected keys and fields exist."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required_keys = {"train", "val", "test"}
    missing_keys = required_keys - data.keys()
    if missing_keys:
        raise ValueError(f"Splits file missing keys: {sorted(missing_keys)}")

    normalised: Dict[str, List[Dict[str, str]]] = {}
    for split_name in required_keys:
        items = data[split_name]
        if not isinstance(items, list):
            raise ValueError(f"Split '{split_name}' must be a list.")
        if not items:
            raise ValueError(f"Split '{split_name}' is empty; expected at least one entry.")

        processed: List[Dict[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each split entry must be an object with id, slices, and label.")
            subject_id = item.get("id") or item.get("subject_id")
            label = item.get("label")
            slices = item.get("slices")
            if not subject_id or label is None or not slices:
                raise ValueError("Each split entry requires id, label, and non-empty slices.")
            processed.append(
                {
                    "id": str(subject_id),
                    "label": str(label),
                    "slices": [str(slc) for slc in slices],
                }
            )
        # Normalise the JSON so downstream code can rely on consistent keys.
        normalised[split_name] = processed

    return normalised


class AdniSlicesDataset(Dataset):
    """Dataset for slice-level training while retaining subject metadata."""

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
        """Initialise the dataset for a specific split using the split manifest."""
        self.root = Path(root)
        self.splits_file = Path(splits_file)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.label_map = label_map or {"CN": 0, "AD": 1}
        self.slice_axis = slice_axis
        self.slice_fraction = tuple(slice_fraction)

        split_mapping = load_splits(self.splits_file)
        if split not in split_mapping:
            raise ValueError(f"Unknown split '{split}'. Expected one of {list(split_mapping)}.")

        self._raw_entries = split_mapping[split]
        self.subjects: List[SubjectEntry] = self._build_index()
        self.slice_entries: List[SliceEntry] = self._expand_slices()

    def _build_index(self) -> List[SubjectEntry]:
        """Resolve raw json entries into ``SubjectEntry`` records."""
        entries: List[SubjectEntry] = []
        for item in self._raw_entries:
            label_str = item["label"]
            if label_str not in self.label_map:
                raise KeyError(f"Label '{label_str}' not in label_map.")
            slice_paths = [self.root / slc for slc in item["slices"]]
            missing = [str(path) for path in slice_paths if not path.exists()]
            if missing:
                raise FileNotFoundError(
                    f"Missing slice files for subject {item['id']}: {missing[:3]}"
                )
            # Capture subject metadata once so we do not recompute it for every slice
            entries.append(
                SubjectEntry(
                    subject_id=item["id"],
                    label=self.label_map[label_str],
                    slice_paths=slice_paths,
                )
            )
        if not entries:
            raise RuntimeError(f"No subjects resolved for split '{self.split}'.")
        return entries

    def _expand_slices(self) -> List[SliceEntry]:
        """Fan out subject entries into per-slice records.

        We keep hold of the parent ``SubjectEntry`` so downstream code can still
        aggregate predictions back up to subject level.
        """
        slices: List[SliceEntry] = []
        for subject in self.subjects:
            total = len(subject.slice_paths)
            if total == 0:
                continue
            start = max(0, int(total * self.slice_fraction[0]))
            end = min(total, int(total * self.slice_fraction[1]))
            if start >= end:
                start, end = 0, total
            for idx in range(start, end):
                # Keep a link back to the source subject so later aggregation stays easy.
                slices.append(SliceEntry(subject=subject, slice_path=subject.slice_paths[idx]))
        if not slices:
            raise RuntimeError(f"No slices generated for split '{self.split}'.")
        return slices

    def __len__(self):
        """Number of slices served by this dataset."""
        return len(self.slice_entries)

    def __getitem__(self, index):
        """Return a single slice as a float tensor plus the subject label."""
        entry = self.slice_entries[index]
        img = read_image(str(entry.slice_path))
        img = img.to(torch.float32) / 255.0
        if img.shape[0] == 1:
            # Many slices are single-channel; replicate them so ConvNeXt is happy.
            img = img.repeat(3, 1, 1)
        if self.transform:
            img = self.transform(img)
        target = entry.subject.label
        if self.target_transform:
            target = self.target_transform(target)
        return img, target


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int = 224):
    """Return a small bundle of image transforms for train/val/test.

    The train pipeline adds light noise and random erasing. Keeps the
    augmentations modest so we do not wipe out subtle pathology.
    """

    class AdditiveGaussianNoise:
        def __init__(self, mean: float = 0.0, std: float = 0.01):
            self.mean = mean
            self.std = std

        def __call__(self, tensor: Tensor) -> Tensor:
            noise = torch.randn_like(tensor) * self.std + self.mean
            return torch.clamp(tensor + noise, 0.0, 1.0)

    train_transform = T.Compose(
        [
            T.Resize((image_size, image_size), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            # Light noise and erasing help the model focus on anatomy rather than scanner
            T.RandomApply([AdditiveGaussianNoise(std=0.01)], p=0.15),
            T.RandomErasing(p=0.15, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0.0),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = T.Compose(
        [
            T.Resize((image_size, image_size), antialias=True),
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
    subject_balanced: bool = True,
):
    """Construct dataloaders for each split.

    Handles simple class balancing for the training loader – handy when AD is a
    tad under-represented in the slice dump. Validation/test are left alone to
    reflect the raw distribution.
    """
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
        if split == "train":
            sampler = None
            if subject_balanced:
                subject_weights = None
                if oversample:
                    subject_label_counts = {}
                    for subject in dataset.subjects:
                        subject_label_counts[subject.label] = (
                            subject_label_counts.get(subject.label, 0) + 1
                        )
                    class_weights = {
                        label: 1.0 / (count + 1e-6)
                        for label, count in subject_label_counts.items()
                    }
                    subject_weights = {
                        subject.subject_id: class_weights[subject.label]
                        for subject in dataset.subjects
                    }
                # The sampler handles class balance without over-feeding any single subject.
                sampler = SubjectBalancedSampler(
                    dataset,
                    num_samples=len(dataset.slice_entries),
                    subject_weights=subject_weights,
                )
            elif oversample:
                labels = [entry.subject.label for entry in dataset.slice_entries]
                class_counts = np.bincount(labels)
                class_weights = 1.0 / (class_counts + 1e-6)
                sample_weights = [class_weights[label] for label in labels]
                # Fall back to slice-level balancing when subject balancing is off.
                sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                )
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                shuffle=sampler is None,
                num_workers=num_workers,
                pin_memory=True,
            )
        else:
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

    return loaders
