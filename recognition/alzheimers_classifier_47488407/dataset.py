from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset


@dataclass
class SubjectEntry:
    subject_id: str
    image_path: Path
    label: str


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
    ):
        self.root = Path(root)
        self.splits_file = Path(splits_file)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        split_mapping = load_splits(self.splits_file)
        if split not in split_mapping:
            raise ValueError(f"Unknown split '{split}'. Expected one of {list(split_mapping)}.")

        self._raw_entries = split_mapping[split]
        self.subjects: List[SubjectEntry] = self._build_index()

    def _build_index(self) -> List[SubjectEntry]:
        entries: List[SubjectEntry] = []
        for item in self._raw_entries:
            candidate = (self.root / item["path"]).expanduser()
            if not candidate.exists():
                raise FileNotFoundError(f"Missing volume for subject {item['id']}: {candidate}")
            entries.append(
                SubjectEntry(
                    subject_id=item["id"],
                    image_path=candidate,
                    label=item["label"],
                )
            )
        if not entries:
            raise RuntimeError(f"No subjects resolved for split '{self.split}'.")
        return entries

    def __len__(self):
        raise NotImplementedError("Dataset length computation not implemented yet.")

    def __getitem__(self, index):
        raise NotImplementedError("Dataset item retrieval not implemented yet.")
