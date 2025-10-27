import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ConvNeXt-based ADNI classifier."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Path to the root directory containing the ADNI data.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        required=True,
        help="Path to JSON file describing train/val/test subject splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to store checkpoints, logs, and plots.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="convnext_tiny",
        help="ConvNeXt variant to use (timm identifier).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size per training iteration.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs to run.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Base learning rate for optimizer.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for optimizer.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
        help="Number of warmup epochs for scheduler.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of worker processes for data loading.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=False,
        help="Enable automatic mixed precision training.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Computation device to use (e.g., cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main():
    _args = parse_args()
    raise NotImplementedError("Training loop not implemented yet.")


if __name__ == "__main__":
    main()
