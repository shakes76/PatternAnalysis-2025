import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .dataset import build_transforms
from .modules import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with trained ADNI ConvNeXt model.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--slice-axis", type=int, default=2)
    parser.add_argument("--slice-fraction", type=float, nargs=2, default=(0.2, 0.8))
    parser.add_argument("--label-map", type=str, default="CN:0,AD:1")
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default="convnext_tiny")
    return parser.parse_args()


def resolve_device(name):
    return torch.device(name if torch.cuda.is_available() else "cpu")


def parse_label_map(mapping: str):
    result = {}
    for part in mapping.split(","):
        key, value = part.split(":")
        result[key.strip()] = int(value)
    return result


def load_checkpoint(path, device):
    state = torch.load(path, map_location=device)
    if "model_state" in state:
        return state
    return {"model_state": state}


def prepare_model(args, device, label_map):
    checkpoint = load_checkpoint(args.checkpoint, device)
    model = build_model(model_name=args.model_name, num_classes=len(label_map))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def extract_slices(volume, axis, start, end):
    slices = []
    for idx in range(start, end):
        if axis == 0:
            slices.append(volume[idx, :, :])
        elif axis == 1:
            slices.append(volume[:, idx, :])
        else:
            slices.append(volume[:, :, idx])
    return slices


def load_volume(path):
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    return data


def run_inference(args):
    device = resolve_device(args.device)
    label_map = parse_label_map(args.label_map)
    transforms = build_transforms(args.image_size)
    model = prepare_model(args, device, label_map)

    axis = args.slice_axis
    start_ratio, end_ratio = args.slice_fraction

    if args.input_path.is_dir():
        outputs = {}
        for volume_path in sorted(args.input_path.glob("*.nii*")):
            outputs[volume_path.stem] = predict_one(
                model,
                volume_path,
                transforms["val"],
                axis,
                start_ratio,
                end_ratio,
                device,
                label_map,
            )
    else:
        outputs = {
            args.input_path.stem: predict_one(
                model,
                args.input_path,
                transforms["val"],
                axis,
                start_ratio,
                end_ratio,
                device,
                label_map,
            )
        }

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        with args.save_json.open("w", encoding="utf-8") as handle:
            json.dump(outputs, handle, indent=2)

    for subject, data in outputs.items():
        print(
            f"{subject}: label={data['label']} "
            f"prediction={data['prediction']} "
            f"confidence={data['confidence']:.4f}"
        )


def predict_one(model, volume_path, transform, axis, start_ratio, end_ratio, device, label_map):
    volume = load_volume(volume_path)
    total = volume.shape[axis]
    start = max(0, int(total * start_ratio))
    end = min(total, int(total * end_ratio))
    if start >= end:
        raise ValueError(f"Invalid slice bounds for volume {volume_path}: start={start}, end={end}")

    slices = extract_slices(volume, axis, start, end)
    tensors = []
    for slc in slices:
        slc = normalize_slice(slc)
        tensor = torch.from_numpy(slc.astype(np.float32)).unsqueeze(0).repeat(3, 1, 1)
        tensor = transform(tensor)
        tensor = tensor.unsqueeze(0)
        tensors.append(tensor)

    if not tensors:
        raise RuntimeError(f"No slices generated for {volume_path}")

    batch = torch.cat(tensors, dim=0).to(device)
    with torch.no_grad():
        outputs = model(batch)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()

    return summarize_subject_probabilities(probs, label_map)


def normalize_slice(slice_data):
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


def summarize_subject_probabilities(probabilities, label_map):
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
    }


def main():
    args = parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
