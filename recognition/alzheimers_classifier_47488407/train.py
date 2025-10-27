import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler

from .dataset import build_dataloaders
from .modules import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train ConvNeXt-based ADNI classifier.")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--splits", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--model-name", type=str, default="convnext_tiny")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num-classes", type=int, default=2)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference):
    candidate = torch.device(preference if torch.cuda.is_available() else "cpu")
    if candidate.type == "cuda":
        return candidate
    return torch.device("cpu")


def train(args):
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataloaders = build_dataloaders(
        data_root=Path(args.data_root),
        splits_file=Path(args.splits),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        label_map={"CN": 0, "AD": 1},
    )

    model = build_model(model_name=args.model_name, num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")

    for epoch in range(args.epochs):
        run_train_epoch(
            model=model,
            dataloader=dataloaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            use_amp=args.amp and device.type == "cuda",
        )
        run_eval_epoch(
            model=model,
            dataloader=dataloaders["val"],
            criterion=criterion,
            device=device,
            epoch=epoch,
        )
        scheduler.step()

    raise NotImplementedError("Training routines not implemented yet.")


def run_train_epoch(**kwargs):
    raise NotImplementedError


def run_eval_epoch(**kwargs):
    raise NotImplementedError


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
