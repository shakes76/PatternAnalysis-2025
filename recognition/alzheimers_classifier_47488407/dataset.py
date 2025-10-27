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
    label: int


def load_splits(path: Path) -> Dict[str, List[str]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required_keys = {"train", "val", "test"}
    missing_keys = required_keys - data.keys()
    if missing_keys:
        raise ValueError(f"Splits file missing keys: {sorted(missing_keys)}")

    for split_name in required_keys:
        if not isinstance(data[split_name], list):
            raise ValueError(f"Split '{split_name}' must be a list of subject identifiers.")
        if not data[split_name]:
            raise ValueError(f"Split '{split_name}' is empty; expected at least one subject.")

    return {key: list(value) for key, value in data.items() if key in required_keys}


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

        self.subject_ids = split_mapping[split]
        self.subjects: List[SubjectEntry] = self._build_index()

    def _build_index(self) -> List[SubjectEntry]:
        raise NotImplementedError("Index construction not implemented yet.")

    def __len__(self):
        raise NotImplementedError("Dataset length computation not implemented yet.")

    def __getitem__(self, index):
        raise NotImplementedError("Dataset item retrieval not implemented yet.")
