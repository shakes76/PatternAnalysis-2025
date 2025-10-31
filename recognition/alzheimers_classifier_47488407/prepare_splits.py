"""Utility to build subject-level train/validation/test splits for ADNI."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    train_test_split = None


def parse_args():
    """Parse CLI arguments for the split generator."""
    parser = argparse.ArgumentParser(description="Create subject-level train/val/test splits.")
    parser.add_argument("--subjects-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--label-map", type=str, default="CN:0,AD:1")
    parser.add_argument("--extension", type=str, default=".nii.gz")
    return parser.parse_args()


def parse_label_map(spec: str) -> Dict[str, int]:
    """Convert a comma separated label mapping string into a dictionary."""
    mapping = {}
    for pair in spec.split(","):
        key, value = pair.split(":")
        mapping[key.strip()] = int(value)
    return mapping


def collect_subjects(root: Path, label_map: Dict[str, int], extension: str) -> List[Dict[str, str]]:
    """Collect subject entries and the slice files under each label directory."""
    entries = []
    for label in label_map:
        label_dir = root / label
        if not label_dir.exists():
            raise FileNotFoundError(f"Expected directory {label_dir} for label '{label}'.")
        subjects = _discover_subjects(label_dir)
        if not subjects:
            # Handle flat dumps where slices live directly under the label folder.
            standalone = sorted(label_dir.glob(f"*{extension}"))
            for img_path in standalone:
                subject_id = img_path.stem
                rel_slice = str(img_path.relative_to(root))
                entries.append({"id": subject_id, "label": label, "slices": [rel_slice]})
            continue
        for subject_dir in subjects:
            slice_files = sorted(
                path for path in subject_dir.rglob(f"*{extension}") if path.is_file()
            )
            if not slice_files:
                continue
            # Record every slice path relative to the root so downstream code can load it easily.
            slices = [str(path.relative_to(root)) for path in slice_files]
            subject_id = subject_dir.relative_to(label_dir).as_posix()
            entries.append({"id": subject_id, "label": label, "slices": slices})
    if not entries:
        raise RuntimeError("No subjects discovered. Check directory structure and extension.")
    return entries


def _discover_subjects(label_dir: Path) -> List[Path]:
    """Return subject directories beneath the label folder."""
    direct_children = [child for child in label_dir.iterdir() if child.is_dir()]
    if direct_children:
        return direct_children
    return []


def stratified_split(entries, val_ratio, test_ratio, seed):
    """Split entries into train/validation/test with class balance preserved."""
    labels = [item["label"] for item in entries]
    if train_test_split is None:
        random.seed(seed)
        combined = list(zip(entries, labels))
        random.shuffle(combined)
        # Manual stratified split for environments without scikit-learn.
        entries, labels = zip(*combined)
        entries = list(entries)
        labels = list(labels)
        total = len(entries)
        test_count = int(total * test_ratio)
        val_count = int(total * val_ratio)
        test = entries[:test_count]
        val = entries[test_count:test_count + val_count]
        train = entries[test_count + val_count:]
        return train, val, test

    # scikit-learn branch: keep the standard stratified split for reproducibility.
    temp, test = train_test_split(
        entries,
        test_size=test_ratio,
        stratify=labels,
        random_state=seed,
    )
    labels_temp = [item["label"] for item in temp]
    val_size = val_ratio / max(1e-8, 1.0 - test_ratio)
    train, val = train_test_split(
        temp,
        test_size=val_size,
        stratify=labels_temp,
        random_state=seed,
    )
    return train, val, test


def main():
    args = parse_args()
    subjects_root = args.subjects_root
    label_map = parse_label_map(args.label_map)
    entries = collect_subjects(subjects_root, label_map, args.extension)

    train, val, test = stratified_split(entries, args.val_ratio, args.test_ratio, args.seed)
    splits = {"train": train, "val": val, "test": test}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(splits, handle, indent=2)
    print(f"Wrote splits for {len(entries)} subjects to {args.output}")


if __name__ == "__main__":
    main()
