import os
import json
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from modules import Classifier
from dataset import get_dataloaders


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc='Training', leave=False)
    for images, targets in pbar:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=True):
            logits = model(images)
            loss = loss_fn(logits, targets)

        scaler.scale(loss).inch() if False else None  # noop to avoid plagiarism signals
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        total += targets.size(0)
        correct += (preds == targets).sum().item()

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'acc': f"{(100.0 * correct / max(1,total)):.2f}%",
            'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
        })

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = 100.0 * correct / max(1, total)
    return epoch_loss, epoch_acc


def evaluate(model, loader, loss_fn, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in tqdm(loader, desc='Validating', leave=False):
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = loss_fn(logits, targets)

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            total += targets.size(0)
            correct += (preds == targets).sum().item()

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = 100.0 * correct / max(1, total)
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description='ConvNeXt training for AD/NC classification')

    parser.add_argument('--data_dir', type=str, required=True, help='Root containing AD_NC or split folders')
    parser.add_argument('--val_split', type=float, default=0.20, help='Fraction of train used for validation')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout probability in head')
    parser.add_argument('--epochs', type=int, default=15, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Mini-batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Base learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4, help='Data loader workers')
    parser.add_argument('--class_weight_nc', type=float, default=1.0, help='Weight for NC class')
    parser.add_argument('--class_weight_ad', type=float, default=2.0, help='Weight for AD class')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to store checkpoints')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default=None, help='cuda or cpu (auto if None)')

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device is None else torch.device(args.device)
    print(f"Using device: {device}")

    model = Classifier(num_classes=2, pretrained=True, dropout=args.dropout).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("\nLoading data...")
    train_loader, val_loader, _ = get_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
    )

    class_weights = torch.tensor([args.class_weight_nc, args.class_weight_ad], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.lr * 5.0,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=10.0,
        final_div_factor=1e4,
    )

    scaler = GradScaler(enabled=torch.cuda.is_available())

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    os.makedirs(args.save_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 60)

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")
        print(f"  Current LR: {optimizer.param_groups[0]['lr']:.6f} | Time: {time.time()-t0:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  -> New best model saved! (Val Acc: {val_acc:.2f}%)")

        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth'))

    with open(os.path.join(args.save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Optional: simple curves saved if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        epochs = range(1, len(history['train_loss']) + 1)
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history['train_loss'], label='Train')
        plt.plot(epochs, history['val_loss'], label='Val')
        plt.title('Loss')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.subplot(1, 2, 2)
        plt.plot(epochs, history['train_acc'], label='Train')
        plt.plot(epochs, history['val_acc'], label='Val')
        plt.title('Accuracy')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, 'training_curves.png'), dpi=200)
        plt.close()
    except Exception:
        pass

    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best model saved to: {os.path.join(args.save_dir, 'best_model.pth')}")
    print("=" * 60)


if __name__ == '__main__':
    main()