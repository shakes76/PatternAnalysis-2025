import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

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
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        train_loss, train_acc = run_train_epoch(
            model=model,
            dataloader=dataloaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            use_amp=args.amp and device.type == "cuda",
        )
        val_loss, val_acc = run_eval_epoch(
            model=model,
            dataloader=dataloaders["val"],
            criterion=criterion,
            device=device,
            epoch=epoch,
        )
        scheduler.step()
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/train", train_acc, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        print(
            f"Epoch {epoch+1}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
            "best_val_acc": best_val_acc,
        }
        torch.save(state, checkpoints_dir / "last.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(state, checkpoints_dir / "best.pt")

    history_path_json = output_dir / "metrics.json"
    history_path_csv = output_dir / "metrics.csv"
    with history_path_json.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with history_path_csv.open("w", encoding="utf-8") as handle:
        handle.write("epoch,train_loss,train_acc,val_loss,val_acc,lr\n")
        for entry in history:
            handle.write(
                f"{entry['epoch']},{entry['train_loss']},{entry['train_acc']},"
                f"{entry['val_loss']},{entry['val_acc']},{entry['lr']}\n"
            )

    raise NotImplementedError("Final evaluation and test reporting not implemented yet.")


def run_train_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    scaler,
    device,
    epoch,
    use_amp,
):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * inputs.size(0)
        total_correct += (preds == targets).sum().item()
        total_samples += inputs.size(0)

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    return avg_loss, avg_acc


def run_eval_epoch(
    model,
    dataloader,
    criterion,
    device,
    epoch,
):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * inputs.size(0)
            total_correct += (preds == targets).sum().item()
            total_samples += inputs.size(0)

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    return avg_loss, avg_acc


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
