import argparse
from pathlib import Path


def run_inference(*args, **kwargs):
    raise NotImplementedError("Inference pipeline not implemented yet.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference with trained ADNI ConvNeXt model."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        required=True,
        help="Path to a NIfTI volume or directory of subject folders.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint produced by train.py.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (e.g., cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("predictions"),
        help="Directory to store inference outputs (scores, plots).",
    )
    parser.add_argument(
        "--per-subject",
        action="store_true",
        default=False,
        help="If set, aggregate slice predictions to subject-level outputs.",
    )
    return parser.parse_args()


def main():
    _args = parse_args()
    raise NotImplementedError("CLI entrypoint not implemented yet.")


if __name__ == "__main__":
    main()
