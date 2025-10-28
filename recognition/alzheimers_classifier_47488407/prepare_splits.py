import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    train_test_split = None


def parse_args():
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
    mapping = {}
    for pair in spec.split(","):
        key, value = pair.split(":")
        mapping[key.strip()] = int(value)
    return mapping


def collect_subjects(root: Path, label_map: Dict[str, int], extension: str) -> List[Dict[str, str]]:
    entries = []
    for label in label_map:
        label_dir = root / label
        if not label_dir.exists():
            raise FileNotFoundError(f"Expected directory {label_dir} for label '{label}'.")
        for volume_path in sorted(label_dir.glob(f"*{extension}")):
            subject_id = volume_path.stem
            relative = volume_path.relative_to(root)
            entries.append({"id": subject_id, "path": str(relative), "label": label})
    if not entries:
        raise RuntimeError("No subjects discovered. Check directory structure and extension.")
    return entries


def stratified_split(entries, val_ratio, test_ratio, seed):
    labels = [item["label"] for item in entries]
    if train_test_split is None:
        random.seed(seed)
        combined = list(zip(entries, labels))
        random.shuffle(combined)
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
