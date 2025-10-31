"""Training entry point for the ADNI ConvNeXt classifier."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import build_dataloaders, build_transforms
from .modules import build_model


def parse_args():
    """Parse command line arguments for the training script."""
    parser = argparse.ArgumentParser(description="Train ConvNeXt-based ADNI classifier.")
    # File and directory options.
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--splits", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs")
    # Model and optimisation basics.
    parser.add_argument("--model-name", type=str, default="convnext_small")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument(
        "--warmup-lr-mult",
        type=float,
        default=0.1,
        help="Starting learning-rate factor applied during warmup (e.g. 0.1 -> lr/10).",
    )
    parser.add_argument(
        "--freeze-warmup-stages",
        type=int,
        default=1,
        help="Number of ConvNeXt stages to freeze during warmup (stem is always frozen when >0).",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--label-map", type=str, default="NC:0,AD:1")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--class-weights", type=str, default=None,
                        help="Comma-separated weights matching label_map order (e.g. '1.0,1.1').")
    return parser.parse_args()


def set_seed(seed):
    """Seed Python, NumPy and Torch RNGs for reproducible runs."""
    # Keep every random source aligned so runs can be compared apples-with-apples.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference):
    """Return a valid torch.device, falling back to CPU if CUDA is unavailable."""
    candidate = torch.device(preference if torch.cuda.is_available() else "cpu")
    if candidate.type == "cuda":
        return candidate
    return torch.device("cpu")


def parse_label_map(spec: str):
    """Convert a comma separated label map into a dictionary."""
    mapping = {}
    for pair in spec.split(","):
        key, value = pair.split(":")
        mapping[key.strip()] = int(value)
    return mapping


def freeze_backbone_for_warmup(model, num_stages: int):
    """Freeze the ConvNeXt stem and first ``num_stages`` blocks for warmup epochs."""
    if num_stages <= 0:
        return []
    modules_to_freeze = []
    stem = getattr(model, "stem", None)
    if stem is not None:
        # Lock the early patch stem so pretrained filters stay put during warmup.
        modules_to_freeze.append(stem)
    stages = getattr(model, "stages", None)
    if stages is not None:
        limit = min(num_stages, len(stages))
        modules_to_freeze.extend(stages[:limit])
    for module in modules_to_freeze:
        for param in module.parameters():
            param.requires_grad = False
    return modules_to_freeze


def unfreeze_modules(modules):
    """Reverse a warmup freeze by setting gradients back to trainable."""
    for module in modules:
        for param in module.parameters():
            param.requires_grad = True


def adjust_learning_rate(optimizer, base_lr, epoch, warmup_epochs, total_epochs, warmup_lr):
    """Linearly warm up then cosine decay the learning rate."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        if warmup_epochs == 1:
            lr = base_lr
        else:
            # Ramp the learning rate so the fine-tuned head can settle in gently.
            alpha = epoch / max(1, warmup_epochs - 1)
            lr = warmup_lr + (base_lr - warmup_lr) * alpha
    else:
        if total_epochs <= warmup_epochs:
            lr = base_lr
        else:
            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def train(args):
    """Main training loop: dataloaders, optimisation, evaluation and logging."""
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_map = parse_label_map(args.label_map)
    transforms = build_transforms(args.image_size)
    dataloaders = build_dataloaders(
        data_root=Path(args.data_root),
        splits_file=Path(args.splits),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        label_map=label_map,
        transforms=transforms,
    )

    num_classes = args.num_classes or len(label_map)
    model = build_model(
        model_name=args.model_name,
        num_classes=num_classes,
        dropout=args.dropout,
        drop_path=args.drop_path,
    ).to(device)
    if args.class_weights:
        weight_values = [float(w.strip()) for w in args.class_weights.split(",")]
        if len(weight_values) != num_classes:
            raise ValueError(
                f"Expected {num_classes} class weights, got {len(weight_values)} from '{args.class_weights}'."
            )
        class_weights = torch.tensor(weight_values, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_subject_acc = 0.0
    frozen_modules = []
    if args.warmup_epochs > 0 and args.freeze_warmup_stages > 0:
        # Keep the early backbone frozen until the warmup passes.
        frozen_modules = freeze_backbone_for_warmup(model, args.freeze_warmup_stages)

    for epoch in range(args.epochs):
        if frozen_modules and epoch == args.warmup_epochs:
            # Once warmup is done, let the whole network update again.
            unfreeze_modules(frozen_modules)
            frozen_modules = []
        current_lr = adjust_learning_rate(
            optimizer=optimizer,
            base_lr=args.lr,
            epoch=epoch,
            warmup_epochs=args.warmup_epochs,
            total_epochs=args.epochs,
            warmup_lr=args.lr * args.warmup_lr_mult,
        )
        # Main learner pass.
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
        val_loss, val_acc, val_subject = run_eval_epoch(
            model=model,
            dataloader=dataloaders["val"],
            criterion=criterion,
            device=device,
            epoch=epoch,
        )
        val_subject_acc = val_subject["subject_accuracy"]
        # Log everything so TensorBoard and CSVs stay in step.
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/train", train_acc, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        writer.add_scalar("acc/val_subject", val_subject_acc, epoch)
        writer.add_scalar("lr", current_lr, epoch)
        print(
            f"Epoch {epoch+1}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} "
            f"val_subject_acc={val_subject_acc:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "val_subject_acc": float(val_subject_acc),
                "lr": float(current_lr),
                "val_subject_detail": val_subject["subjects"],
            }
        )

        if val_subject_acc > best_val_subject_acc:
            best_val_subject_acc = val_subject_acc
            # Hang onto the best checkpoint for later evaluation.
            torch.save(
                build_checkpoint_state(
                    model,
                    optimizer,
                    scaler,
                    epoch,
                    best_val_subject_acc,
                ),
                checkpoints_dir / "best.pt",
            )

        # Always keep the latest checkpoint so training can be resumed.
        torch.save(
            build_checkpoint_state(
                model,
                optimizer,
                scaler,
                epoch,
                best_val_subject_acc,
            ),
            checkpoints_dir / "last.pt",
        )

    history_path_json = output_dir / "metrics.json"
    history_path_csv = output_dir / "metrics.csv"
    with history_path_json.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with history_path_csv.open("w", encoding="utf-8") as handle:
        handle.write("epoch,train_loss,train_acc,val_loss,val_acc,val_subject_acc,lr\n")
        for entry in history:
            handle.write(
                f"{entry['epoch']},{entry['train_loss']},{entry['train_acc']},"
                f"{entry['val_loss']},{entry['val_acc']},{entry['val_subject_acc']},"
                f"{entry['lr']}\n"
            )

    plot_training_curves(history, output_dir)

    writer.close()

    # Final check on the test set using the last-epoch weights.
    test_loss, test_acc, test_subject = run_eval_epoch(
        model=model,
        dataloader=dataloaders["test"],
        criterion=criterion,
        device=device,
        epoch=args.epochs,
    )
    test_subject_acc = test_subject["subject_accuracy"]
    test_metrics = {
        "loss": float(test_loss),
        "accuracy": float(test_acc),
        "subject_accuracy": float(test_subject_acc),
        "subjects": test_subject["subjects"],
    }
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(test_metrics, handle, indent=2)
    print(
        f"Test metrics: loss={test_loss:.4f} acc={test_acc:.4f} "
        f"subject_acc={test_subject_acc:.4f}"
    )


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
    """Run one training epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in tqdm(dataloader, desc=f"Epoch {epoch + 1} train", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Zero gradients before the forward/backward pass.
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if use_amp:
            # Scale the loss so mixed precision plays nicely on GPU.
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
    """Evaluate the model and return loss, accuracy and subject-level metrics."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    prob_chunks = []
    num_classes = None

    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc=f"Epoch {epoch + 1} val", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * inputs.size(0)
            total_correct += (preds == targets).sum().item()
            total_samples += inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            prob_chunks.append(probs.cpu().numpy())
            if num_classes is None:
                # Store the class count once so we can build empty arrays if needed.
                num_classes = outputs.size(1)

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    if prob_chunks:
        probabilities = np.concatenate(prob_chunks, axis=0)
    else:
        probabilities = np.zeros((0, num_classes or 0), dtype=np.float32)
    subject_acc, subject_detail = aggregate_subject_predictions(
        dataloader.dataset,
        probabilities,
    )
    return avg_loss, avg_acc, {"subject_accuracy": subject_acc, "subjects": subject_detail}


def aggregate_subject_predictions(dataset, probabilities):
    """Aggregate slice predictions into subject-level accuracies."""
    if len(probabilities) != len(dataset.slice_entries):
        raise ValueError("Probability array length does not match dataset slices.")

    subject_scores = {}
    subject_labels = {}
    for entry, probs in zip(dataset.slice_entries, probabilities):
        subject_id = entry.subject.subject_id
        subject_scores.setdefault(subject_id, []).append(probs)
        subject_labels[subject_id] = entry.subject.label

    subject_results = {}
    correct = 0
    for subject_id, scores in subject_scores.items():
        mean_score = np.mean(scores, axis=0)
        prediction = int(np.argmax(mean_score))
        target = int(subject_labels[subject_id])
        subject_results[subject_id] = {
            "probabilities": mean_score.tolist(),
            "prediction": prediction,
            "target": target,
        }
        if prediction == target:
            correct += 1

    subject_acc = correct / max(1, len(subject_results))
    return subject_acc, subject_results


def build_checkpoint_state(model, optimizer, scaler, epoch, best_val_subject_acc):
    """Collect state required to resume training later."""
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
        "best_val_subject_acc": best_val_subject_acc,
    }


def plot_training_curves(history, output_dir: Path):
    """Write loss and accuracy plots to disk for quick inspection."""
    if not history:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [entry["epoch"] + 1 for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_loss = [entry["val_loss"] for entry in history]
    train_acc = [entry["train_acc"] for entry in history]
    val_acc = [entry["val_acc"] for entry in history]
    val_subject_acc = [entry["val_subject_acc"] for entry in history]

    # Plot losses
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()

    # Plot accuracies
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_acc, label="Train Accuracy")
    plt.plot(epochs, val_acc, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=200)
    plt.close()

    # Plot subject-level validation accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_subject_acc, label="Val Subject Accuracy", color="tab:purple")
    plt.xlabel("Epoch")
    plt.ylabel("Subject Accuracy")
    plt.title("Validation Subject Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "subject_accuracy_curve.png", dpi=200)
    plt.close()


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
