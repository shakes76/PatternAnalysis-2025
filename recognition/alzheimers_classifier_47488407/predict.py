"""Command line inference helper for ConvNeXt ADNI checkpoints."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torchvision.io import read_image

from .dataset import build_transforms
from .modules import build_model


def parse_args():
    """Parse CLI arguments for inference."""
    parser = argparse.ArgumentParser(description="Run inference with trained ADNI ConvNeXt model.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--label-map", type=str, default="NC:0,AD:1")
    parser.add_argument("--assume-label", type=str, default=None)
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default="convnext_tiny")
    return parser.parse_args()


def resolve_device(name):
    """Return a usable torch device based on user preference and availability."""
    return torch.device(name if torch.cuda.is_available() else "cpu")


def parse_label_map(mapping: str):
    """Convert a comma separated label map string into a dictionary."""
    result = {}
    for part in mapping.split(","):
        key, value = part.split(":")
        result[key.strip()] = int(value)
    return result


def load_checkpoint(path, device):
    """Load a checkpoint file and normalise the structure."""
    state = torch.load(path, map_location=device)
    if "model_state" in state:
        return state
    return {"model_state": state}


def prepare_model(args, device, label_map):
    """Instantiate and load the model ready for evaluation."""
    checkpoint = load_checkpoint(args.checkpoint, device)
    model = build_model(model_name=args.model_name, num_classes=len(label_map))
    model.load_state_dict(checkpoint["model_state"])
    # Keep everything on the chosen device to save needless transfers mid-loop.
    model.to(device)
    model.eval()
    return model


def gather_subjects(root: Path, label_map: Dict[str, int], assume_label: Optional[str]):
    """Collect JPEG paths for each subject under the provided root directory."""
    subjects = defaultdict(lambda: {"paths": [], "label": None})

    if root.is_file():
        raise ValueError("input-path must be a directory containing JPEG slices.")

    direct_images = sorted(root.glob("*.jpeg"))
    if direct_images:
        # If slices sit directly under the folder, treat the folder name as subject id.
        label = assume_label or root.name
        if label not in label_map:
            label = assume_label or next(iter(label_map))
        subject_id = root.name
        subjects[subject_id]["label"] = label
        subjects[subject_id]["paths"].extend(direct_images)
        return subjects

    for subdir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(subdir.glob("*.jpeg"))
        if not images:
            continue
        label = subdir.name if subdir.name in label_map else assume_label
        if label is None:
            raise ValueError(
                f"Cannot determine label for directory '{subdir.name}'. "
                "Provide --assume-label or ensure directory name matches label-map."
            )
        for img in images:
            # Slice files often encode the subject id in the prefix before an underscore.
            subject_id = img.stem.split("_")[0]
            entry = subjects[subject_id]
            entry["label"] = label
            entry["paths"].append(img)

    if not subjects:
        raise RuntimeError(f"No JPEG slices found under {root}.")
    return subjects


def run_inference(args):
    """Execute slice-level inference and aggregate per subject."""
    device = resolve_device(args.device)
    label_map = parse_label_map(args.label_map)
    transforms = build_transforms(args.image_size)
    model = prepare_model(args, device, label_map)

    subjects = gather_subjects(args.input_path, label_map, args.assume_label)
    transform = transforms["val"]
    outputs = {}

    for subject_id, info in subjects.items():
        tensors = []
        for path in info["paths"]:
            img = read_image(str(path)).to(torch.float32) / 255.0
            if img.shape[0] == 1:
                # Expand grayscale slices to match the model's expected input format.
                img = img.repeat(3, 1, 1)
            # Apply the same eval transform used during validation.
            tensors.append(transform(img).unsqueeze(0))

        if not tensors:
            continue

        batch = torch.cat(tensors, dim=0).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        outputs[subject_id] = summarize_subject_probabilities(
            probs,
            info["label"],
            label_map,
        )

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        with args.save_json.open("w", encoding="utf-8") as handle:
            json.dump(outputs, handle, indent=2)

    for subject, data in outputs.items():
        # Mirror the CLI format from training logs so it’s quick to scan.
        print(
            f"{subject}: label={data['label']} "
            f"prediction={data['prediction']} "
            f"confidence={data['confidence']:.4f}"
        )


def summarize_subject_probabilities(probabilities, label_name, label_map):
    """Summarise slice probabilities into a single subject prediction."""
    mean_score = np.mean(probabilities, axis=0)
    prediction = int(np.argmax(mean_score))
    idx_to_label = {v: k for k, v in label_map.items()}
    label = idx_to_label.get(prediction, str(prediction))
    confidence = float(mean_score[prediction])
    return {
        "probabilities": mean_score.tolist(),
        "prediction": prediction,
        "label": label,
        "confidence": confidence,
        "slice_probabilities": probabilities.tolist(),
        "ground_truth": label_name,
    }


def main():
    """Entry point for the CLI."""
    args = parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
