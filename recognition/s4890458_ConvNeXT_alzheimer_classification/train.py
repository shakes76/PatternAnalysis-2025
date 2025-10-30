import os
import time
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from dataset import AlzheimerDataset
from modules import create_model


class Config:
    """Configuration container for training hyperparameters and paths.

    Modify attributes directly to control data locations, model variant,
    optimization hyperparameters, device, and checkpointing behavior.
    """
    def __init__(self):
        self.data_dir = 'data'
        self.batch_size = 64
        self.num_workers = 4

        self.model_name = 'convnext_base'
        self.pretrained = True
        self.dropout = 0.5

        self.epochs = 10
        self.lr = 1e-4
        self.weight_decay = 1e-4
        self.patience = 10

        self.device = 'auto'
        self.seed = 42
        self.checkpoint_dir = 'checkpoints'
        self.resume = None


def set_seed(seed):
    """Set random seeds and deterministic flags for reproducibility.

    Args:
        seed (int): Seed value used for CPU and CUDA RNGs.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str):
    """Resolve a torch device from a simple string.

    Args:
        device_str (str): One of 'auto', 'cpu', or 'cuda'.

    Returns:
        torch.device: Selected device.
    """
    if device_str == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_str)


def create_data_loaders(data_dir, batch_size, num_workers):
    """Create training and validation data loaders with transforms.

    Args:
        data_dir (str): Dataset root directory.
        batch_size (int): Mini-batch size.
        num_workers (int): DataLoader worker processes.

    Returns:
        Tuple[DataLoader, DataLoader]: Train and validation loaders.
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = AlzheimerDataset(data_dir, split='train', transform=train_transform)
    val_dataset = AlzheimerDataset(data_dir, split='test', transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Run one training epoch.

    Args:
        model (nn.Module): Model to train.
        train_loader (DataLoader): Batched training data.
        criterion (nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer.
        device (torch.device): Device for computation.

    Returns:
        Tuple[float, float]: (epoch_loss, epoch_accuracy_percent).
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate_epoch(model, val_loader, criterion, device):
    """Evaluate model for one epoch on validation data.

    Args:
        model (nn.Module): Model to evaluate.
        val_loader (DataLoader): Batched validation data.
        criterion (nn.Module): Loss function.
        device (torch.device): Device for computation.

    Returns:
        Tuple[float, float]: (epoch_loss, epoch_accuracy_percent).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(val_loader.dataset)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, checkpoint_dir, filename):
    """Persist model and optimizer state for later resumption.

    Args:
        model (nn.Module): Trained model.
        optimizer (torch.optim.Optimizer): Optimizer instance.
        scheduler (torch.optim.lr_scheduler._LRScheduler|None): LR scheduler.
        epoch (int): Epoch number to record.
        best_acc (float): Best validation accuracy so far.
        checkpoint_dir (str): Directory to save the checkpoint into.
        filename (str): Target filename (e.g., 'best_model.pth').
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_acc': best_acc
    }

    torch.save(checkpoint, os.path.join(checkpoint_dir, filename))


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    """Load a previously saved training checkpoint.

    Args:
        model (nn.Module): Model to load weights into.
        optimizer (torch.optim.Optimizer): Optimizer to restore.
        scheduler (torch.optim.lr_scheduler._LRScheduler|None): Scheduler to restore.
        checkpoint_path (str): Path to checkpoint file.
        device (torch.device): Device to map tensors to.

    Returns:
        Tuple[int, float]: (start_epoch, best_acc) from the checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint['epoch']
    best_acc = checkpoint['best_acc']

    return start_epoch, best_acc


def plot_and_save_history(history, output_dir: str, filename: str = 'training_curves.png'):
    """Plot training/validation loss and accuracy, save to disk, and print ASCII bars.

    Args:
        history (dict): Keys: 'train_loss', 'train_acc', 'val_loss', 'val_acc'.
        output_dir (str): Directory to save the figure to.
        filename (str): Name of the saved figure file.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)

        epochs = range(1, len(history['train_loss']) + 1)

        # Matplotlib figure
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history['train_loss'], label='Train Loss')
        plt.plot(epochs, history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss over Epochs')
        plt.legend()
        plt.grid(alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(epochs, history['train_acc'], label='Train Acc')
        plt.plot(epochs, history['val_acc'], label='Val Acc')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title('Accuracy over Epochs')
        plt.legend()
        plt.grid(alpha=0.3)

        out_path = os.path.join(output_dir, filename)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Saved training curves to: {out_path}")

        # "Funny" ASCII bars summary for quick glance
        def bar(val, max_len=30, max_val=100.0):
            filled = int(max(0, min(max_len, round((val / max_val) * max_len))))
            return '█' * filled + '·' * (max_len - filled)

        if len(epochs) >= 1:
            print("\nASCII Curves (last 5 epochs):")
            start = max(0, len(epochs) - 5)
            for i in range(start, len(epochs)):
                tr_acc = history['train_acc'][i]
                va_acc = history['val_acc'][i]
                tr_loss = history['train_loss'][i]
                va_loss = history['val_loss'][i]
                print(f"Ep {i+1:>3} | Acc T:{tr_acc:6.2f}% {bar(tr_acc)}  V:{va_acc:6.2f}% {bar(va_acc)} | Loss T:{tr_loss:.3f} V:{va_loss:.3f}")
    except Exception as plot_err:
        print(f"Warning: failed to plot history ({plot_err})")


if __name__ == '__main__':
    config = Config()

    set_seed(config.seed)

    device = get_device(config.device)
    print(f"Using device: {device}")

    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(config.data_dir, config.batch_size, config.num_workers)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    print(f"Creating {config.model_name} model...")
    model = create_model(
        model_name=config.model_name,
        num_classes=2,
        pretrained=config.pretrained,
        dropout=config.dropout
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss()

    if config.pretrained:
        print("Freezing backbone parameters for initial training...")
        for param in model.backbone.parameters():
            param.requires_grad = False

        optimizer = optim.AdamW(model.classifier.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    start_epoch = 0
    best_acc = 0.0

    if config.resume:
        print(f"Resuming from checkpoint: {config.resume}")
        start_epoch, best_acc = load_checkpoint(model, optimizer, scheduler, config.resume, device)

    if config.pretrained and start_epoch >= 5:
        print("Unfreezing backbone parameters...")
        for param in model.backbone.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW([
            {'params': model.backbone.parameters(), 'lr': config.lr * 0.1}, 
            {'params': model.classifier.parameters(), 'lr': config.lr}
        ], weight_decay=config.weight_decay)


    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    print("Starting training...")
    print("Epoch | Time (s) | Train Loss | Train Acc % | Val Loss | Val Acc % | LR")

    for epoch in range(start_epoch, config.epochs):
        epoch_start_time = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)

        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        epoch_time = time.time() - epoch_start_time
        current_lr = optimizer.param_groups[0]['lr']
        print(f"{epoch+1:5d} | {epoch_time:7.1f} | {train_loss:.4f}   | {train_acc:10.2f} | {val_loss:.4f} | {val_acc:9.2f} | {current_lr:.2e}")

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, optimizer, scheduler, epoch + 1, best_acc,
                          config.checkpoint_dir, 'best_model.pth')
            print(f"New best model saved with accuracy: {best_acc:.2f}%")

        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch + 1, best_acc,
                          config.checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')

    save_checkpoint(model, optimizer, scheduler, config.epochs, best_acc,
                  config.checkpoint_dir, 'final_model.pth')

    with open(os.path.join(config.checkpoint_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Save curves and print ASCII summary
    plot_and_save_history(history, config.checkpoint_dir)

    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"Checkpoints saved to: {config.checkpoint_dir}")