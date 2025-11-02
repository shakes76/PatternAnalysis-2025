import os
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt
from modules import UNet
from dataset import DataSegmenter2D, get_image_path_hip_mri
from torch.utils.data import DataLoader



# Configuration
CONFIG = {
    'batch_size': 16,
    'epochs': 20,
    'learning_rate': 1e-4,
    'image_size': (128, 128),
    'checkpoint_dir': './outputs',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


class DiceLoss(nn.Module):
    """Dice Loss for multi-class segmentation.
    
    Computes the Dice loss across all classes and averages them.
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, logits, targets):
        """
        Args:
            logits: Raw model outputs [B, C, H, W] (before softmax)
            targets: One-hot encoded ground truth [B, C, H, W]
        
        Returns:
            torch.Tensor: Dice loss value (1 - Dice Coefficient)
        """
        # Apply softmax to get probabilities
        probs = torch.softmax(logits, dim=1)
        
        # Flatten spatial dimensions
        probs = probs.view(probs.size(0), probs.size(1), -1)  # [B, C, H*W]
        targets = targets.view(targets.size(0), targets.size(1), -1)  # [B, C, H*W]
        
        # Calculate Dice per class
        intersection = (probs * targets).sum(dim=2)  # [B, C]
        union = probs.sum(dim=2) + targets.sum(dim=2)  # [B, C]
        
        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)  # [B, C]
        
        # Average across classes and batch
        dice_coeff = dice_per_class.mean()
        
        # Return Dice Loss (1 - Dice Coefficient)
        return 1.0 - dice_coeff


class ModelTrainer:
    """Training manager for U-Net segmentation."""
    
    def __init__(self, config: dict):
        self.cfg = config
        self.device = config['device']
        
        # Initialize model with 6 output channels for multi-class segmentation
        self.model = UNet(in_channels=1, out_channels=6).to(self.device)
        
        # Loss and optimizer - using combined Dice + CrossEntropy for better performance
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config['learning_rate'])
        
        # History tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_dice': [],
            'val_dice': [],
            'epochs_completed': 0
        }
        
        self.best_dice = 0.0
        
        # Setup save directory
        Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    
    def combined_loss(self, logits, targets):
        """Combine Dice Loss and CrossEntropy Loss for robust training."""
        dice = self.dice_loss(logits, targets)
        ce = self.ce_loss(logits, targets)
        # Weight the losses: 60% Dice, 40% CrossEntropy
        return 0.6 * dice + 0.4 * ce
    
    def compute_dice_metric(self, logits: torch.Tensor, targets: torch.Tensor) -> float:
        """Calculate Dice score for multi-class segmentation."""
        with torch.no_grad():
            # Get predicted classes
            preds = torch.argmax(logits, dim=1)  # [B, H, W]
            targets_class = torch.argmax(targets, dim=1)  # [B, H, W]
            
            # Calculate Dice per class and average
            num_classes = logits.shape[1]
            dice_scores = []
            
            for c in range(num_classes):
                pred_c = (preds == c).float()
                target_c = (targets_class == c).float()
                
                intersection = (pred_c * target_c).sum()
                union = pred_c.sum() + target_c.sum()
                
                if union == 0:
                    dice_scores.append(1.0 if intersection == 0 else 0.0)
                else:
                    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
                    dice_scores.append(dice.item())
            
            # Return mean Dice across all classes
            return sum(dice_scores) / len(dice_scores)
    
    def run_training_epoch(self, dataloader) -> tuple:
        """Execute one training epoch."""
        self.model.train()
        loss_accumulator = 0.0
        dice_accumulator = 0.0
        batch_count = 0
        
        for batch_num, (imgs, msks) in enumerate(dataloader, start=1):
            imgs, msks = imgs.to(self.device), msks.to(self.device)
            
            # Forward and backward
            self.optimizer.zero_grad()
            outputs = self.model(imgs)
            loss = self.combined_loss(outputs, msks)
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            loss_accumulator += loss.item()
            dice_score = self.compute_dice_metric(outputs, msks)
            dice_accumulator += dice_score
            batch_count += 1
            
            if batch_num % 10 == 0:
                print(f'    [Batch {batch_num}/{len(dataloader)}] Loss: {loss.item():.4f}, Dice: {dice_score:.4f}')
        
        avg_loss = loss_accumulator / batch_count
        avg_dice = dice_accumulator / batch_count
        return avg_loss, avg_dice
    
    def run_validation_epoch(self, dataloader) -> tuple:
        """Execute one validation epoch."""
        self.model.eval()
        loss_accumulator = 0.0
        dice_accumulator = 0.0
        batch_count = 0
        
        with torch.no_grad():
            for imgs, msks in dataloader:
                imgs, msks = imgs.to(self.device), msks.to(self.device)
                
                outputs = self.model(imgs)
                loss = self.combined_loss(outputs, msks)
                
                loss_accumulator += loss.item()
                dice_score = self.compute_dice_metric(outputs, msks)
                dice_accumulator += dice_score
                batch_count += 1
        
        avg_loss = loss_accumulator / batch_count
        avg_dice = dice_accumulator / batch_count
        return avg_loss, avg_dice
    
    def save_model(self, filename: str, is_best: bool = False):
        """Save model checkpoint."""
        save_path = Path(self.cfg['checkpoint_dir']) / filename
        
        checkpoint_data = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_dice': self.best_dice,
            'config': self.cfg
        }
        
        torch.save(checkpoint_data, save_path)
        
        if is_best:
            best_path = Path(self.cfg['checkpoint_dir']) / 'best_model.pth'
            torch.save(checkpoint_data, best_path)
            print(f'    ✓ Best model saved (Dice: {self.best_dice:.4f})')
    
    def fit(self, train_loader, val_loader):
        """Main training loop."""
        print('\n' + '='*70)
        print('HIP MRI MULTI-CLASS SEGMENTATION TRAINING')
        print('='*70)
        print(f'Device: {self.device}')
        print(f'Epochs: {self.cfg["epochs"]}')
        print(f'Batch Size: {self.cfg["batch_size"]}')
        print(f'Learning Rate: {self.cfg["learning_rate"]}')
        print('='*70 + '\n')
        
        for epoch in range(1, self.cfg['epochs'] + 1):
            print(f'Epoch {epoch}/{self.cfg["epochs"]}')
            print('-' * 50)
            
            # Train phase
            print('  Training...')
            train_loss, train_dice = self.run_training_epoch(train_loader)
            
            # Validation phase
            print('  Validating...')
            val_loss, val_dice = self.run_validation_epoch(val_loader)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_dice'].append(train_dice)
            self.history['val_dice'].append(val_dice)
            self.history['epochs_completed'] = epoch
            
            # Print epoch summary
            print(f'\n  Summary:')
            print(f'    Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}')
            print(f'    Val Loss:   {val_loss:.4f}, Val Dice:   {val_dice:.4f}')
            
            # Save best model
            is_best = val_dice > self.best_dice
            if is_best:
                self.best_dice = val_dice
                self.save_model('checkpoint_latest.pth', is_best=True)
            else:
                print(f'    Best Dice:  {self.best_dice:.4f}')
            
            print()
        
        # Training complete
        print('='*70)
        print('TRAINING COMPLETED')
        print('='*70)
        print(f'Best Validation Dice: {self.best_dice:.4f}')
        print('='*70 + '\n')


def evaluate_on_test(trainer: ModelTrainer, test_loader):
    """Final evaluation on test set."""
    print('='*70)
    print('TEST SET EVALUATION')
    print('='*70)
    
    test_dice = trainer.run_validation_epoch(test_loader)
    
    print(f'\nTest Set Dice Coefficient: {test_dice:.4f}')
    print('='*70 + '\n')
    
    return test_dice

def plot_training_curves(history, save_dir='./outputs'):
    """Plot and save training/validation loss and Dice curves."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=6)
    plt.plot(epochs, history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=6)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Plot Dice Score
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_dice'], 'b-o', label='Train Dice', linewidth=2, markersize=6)
    plt.plot(epochs, history['val_dice'], 'r-s', label='Val Dice', linewidth=2, markersize=6)
    plt.title('Training and Validation Dice Score', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Dice Score', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(save_dir) / 'training_curves.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Training curves saved to: {save_path}')
    plt.close()

def main():
    """Main execution function."""
    print('='*70)
    print('LOADING DATASETS')
    print('='*70)
    
    # Get file paths for train, validation, and test sets
    train_img_path = get_image_path_hip_mri('train', 'image')
    train_mask_path = get_image_path_hip_mri('train', 'mask')
    val_img_path = get_image_path_hip_mri('validate', 'image')
    val_mask_path = get_image_path_hip_mri('validate', 'mask')
    test_img_path = get_image_path_hip_mri('test', 'image')
    test_mask_path = get_image_path_hip_mri('test', 'mask')
    
    print(f'Train images: {train_img_path}')
    print(f'Train masks: {train_mask_path}')
    print(f'Val images: {val_img_path}')
    print(f'Val masks: {val_mask_path}')
    print(f'Test images: {test_img_path}')
    print(f'Test masks: {test_mask_path}')
    print()
    
    # Create datasets
    train_dataset = DataSegmenter2D(train_img_path, train_mask_path, augment=True)
    val_dataset = DataSegmenter2D(val_img_path, val_mask_path, augment=False)
    test_dataset = DataSegmenter2D(test_img_path, test_mask_path, augment=False)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True, 
        num_workers=0, 
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=False, 
        num_workers=0, 
        pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=False, 
        num_workers=0, 
        pin_memory=False
    )
    
    print(f'✓ Data loaded successfully')
    print(f'  Train batches: {len(train_loader)}')
    print(f'  Val batches: {len(val_loader)}')
    print(f'  Test batches: {len(test_loader)}')
    print()
    
    # Initialize trainer
    trainer = ModelTrainer(CONFIG)
    
    # Train model
    trainer.fit(train_loader, val_loader)
    
    # Evaluate on test set
    print('='*70)
    print('TEST SET EVALUATION')
    print('='*70)
    test_loss, test_dice = trainer.run_validation_epoch(test_loader)
    print(f'\nTest Loss: {test_loss:.4f}')
    print(f'Test Dice: {test_dice:.4f}')
    print('='*70 + '\n')
    
    # Plot and save training curves
    plot_training_curves(trainer.history, save_dir=CONFIG['checkpoint_dir'])
    
    # Final summary
    print('FINAL SUMMARY')
    print('='*70)
    print(f'Best Validation Dice: {trainer.best_dice:.4f}')
    print(f'Test Set Dice:        {test_dice:.4f}')
    print(f'Model saved to:       {CONFIG["checkpoint_dir"]}/best_model.pth')
    print(f'Plots saved to:       {CONFIG["checkpoint_dir"]}/training_curves.png')
    print('='*70)

if __name__ == '__main__':
    main()