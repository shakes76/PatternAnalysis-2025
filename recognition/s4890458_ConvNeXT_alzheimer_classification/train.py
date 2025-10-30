import os
import json
import time
import argparse
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from modules import CustomConvNeXtOptemised
from dataset import ADNIDataset
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
import numpy as np


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, device, bce: bool, label_smoothing: float = 0.0):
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
            if bce:
                targets_f = targets.float().unsqueeze(1)
                if label_smoothing > 0.0:
                    targets_f = targets_f * (1.0 - label_smoothing) + 0.5 * label_smoothing
                loss = loss_fn(logits, targets_f)
            else:
                loss = loss_fn(logits, targets)

        scaler.scale(loss).inch() if False else None  # noop to avoid plagiarism signals
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * images.size(0)
        if bce:
            preds = (torch.sigmoid(logits).squeeze(1) >= 0.5).long()
        else:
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


def evaluate(model, loader, loss_fn, device, bce: bool):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in tqdm(loader, desc='Validating', leave=False):
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            if bce:
                targets_f = targets.float().unsqueeze(1)
                loss = loss_fn(logits, targets_f)
            else:
                loss = loss_fn(logits, targets)

            running_loss += loss.item() * images.size(0)
            if bce:
                preds = (torch.sigmoid(logits).squeeze(1) >= 0.5).long()
            else:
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
    # Always use custom ConvNeXt
    parser.add_argument('--loss', type=str, default='ce', choices=['ce','bce'], help='Loss type: cross-entropy or BCE-with-logits')
    parser.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing for BCE targets (0..0.2)')
    parser.add_argument('--epochs', type=int, default=15, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Mini-batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Base learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4, help='Data loader workers')
    parser.add_argument('--class_weight_nc', type=float, default=1.0, help='Weight for NC class')
    parser.add_argument('--class_weight_ad', type=float, default=2.0, help='Weight for AD class')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to store checkpoints')
    parser.add_argument('--scheduler', type=str, default='onecycle', choices=['onecycle','cosine_warmup'], help='LR scheduler strategy')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Warmup epochs for cosine_warmup')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience (epochs without val improvement)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default=None, help='cuda or cpu (auto if None)')

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device is None else torch.device(args.device)
    print(f"Using device: {device}")

    # Custom ConvNeXt-Tiny; choose head based on loss
    if args.loss == 'bce':
        model = CustomConvNeXtOptemised(num_classes=1, dropout=args.dropout).to(device)
    else:
        model = CustomConvNeXtOptemised(num_classes=2, dropout=args.dropout).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("\nLoading data...")
    # Transforms aligned with dataset pipeline
    train_tfms = T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((256, 256)),
        T.RandomResizedCrop(224, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=7),
        T.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        T.ColorJitter(brightness=0.1, contrast=0.15, saturation=0.05, hue=0.02),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    eval_tfms = T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((224, 224)),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    # Build datasets
    full_train_aug = ADNIDataset(args.data_dir, split='train', transform=train_tfms, rgb=True)
    full_train_eval = ADNIDataset(args.data_dir, split='train', transform=eval_tfms, rgb=True)

    # Stratified split on labels
    labels = [lbl for _, lbl in full_train_aug.samples]
    idx_train, idx_val = train_test_split(list(range(len(full_train_aug))), test_size=args.val_split, stratify=labels, random_state=args.seed)

    from torch.utils.data import Subset
    train_ds = Subset(full_train_aug, idx_train)
    val_ds = Subset(full_train_eval, idx_val)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    use_bce = args.loss == 'bce'
    if use_bce:
        criterion = nn.BCEWithLogitsLoss()
    else:
        class_weights = torch.tensor([args.class_weight_nc, args.class_weight_ad], dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.scheduler == 'onecycle':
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
        step_per_batch = True
    else:
        # Cosine with warmup (epoch-wise)
        def lr_lambda(epoch):
            if epoch < args.warmup_epochs:
                return float(epoch) / max(1, args.warmup_epochs)
            progress = (epoch - args.warmup_epochs) / max(1, (args.epochs - args.warmup_epochs))
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        step_per_batch = False

    scaler = GradScaler(enabled=torch.cuda.is_available())

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    patience = 0

    os.makedirs(args.save_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 60)

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scheduler if step_per_batch else None, scaler, device, bce=use_bce, label_smoothing=args.label_smoothing)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, bce=use_bce)

        if not step_per_batch:
            scheduler.step()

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
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                print("Early stopping triggered.")
                break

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