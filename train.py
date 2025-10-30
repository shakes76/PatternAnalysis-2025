import os
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from modules import UNet, DiceLoss
from dataset import create_dataloaders
from datasets import create_hipmri_dataloaders


# Configuration
CONFIG = {
    'batch_size': 16,
    'epochs': 20,
    'learning_rate': 1e-4,
    'image_size': (128, 128),
    'checkpoint_dir': './outputs',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


class ModelTrainer:
    """Training manager for U-Net segmentation."""
    
    def __init__(self, config: dict):
        self.cfg = config
        self.device = config['device']
        
        # Initialize model
        self.model = UNet(in_channels=1, out_channels=1).to(self.device)
        
        # Loss and optimizer
        self.dice_criterion = DiceLoss()
        self.bce_criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config['learning_rate'])
        
        # History tracking
        self.history = {
            'train_dice': [],
            'val_dice': [],
            'epochs_completed': 0
        }
        
        self.best_dice = 0.0
        
        # Setup save directory
        Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    
    def hybrid_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Combination of BCE and Dice loss."""
        probs = torch.sigmoid(logits)
        bce = self.bce_criterion(logits, targets)
        dice = self.dice_criterion(probs, targets)
        return 0.5 * bce + 0.5 * dice
    
    def compute_dice_metric(self, logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
        """Calculate Dice score for monitoring."""
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()
            
            smooth = 1.0
            intersection = (preds * targets).sum()
            union = preds.sum() + targets.sum()
            dice = (2.0 * intersection + smooth) / (union + smooth)
            
            return dice.item()
    
    def run_training_epoch(self, dataloader) -> float:
        """Execute one training epoch."""
        self.model.train()
        dice_accumulator = 0.0
        batch_count = 0
        
        for batch_num, (imgs, msks) in enumerate(dataloader, start=1):
            imgs, msks = imgs.to(self.device), msks.to(self.device)
            
            # Forward and backward
            self.optimizer.zero_grad()
            outputs = self.model(imgs)
            loss = self.hybrid_loss(outputs, msks)
            loss.backward()
            self.optimizer.step()
            
            # Track Dice
            dice_score = self.compute_dice_metric(outputs, msks)
            dice_accumulator += dice_score
            batch_count += 1
            
            if batch_num % 10 == 0:
                print(f'    [Batch {batch_num}/{len(dataloader)}] Dice: {dice_score:.4f}')
        
        return dice_accumulator / batch_count
    
    def run_validation_epoch(self, dataloader) -> float:
        """Execute one validation epoch."""
        self.model.eval()
        dice_accumulator = 0.0
        batch_count = 0
        
        with torch.no_grad():
            for imgs, msks in dataloader:
                imgs, msks = imgs.to(self.device), msks.to(self.device)
                
                outputs = self.model(imgs)
                dice_score = self.compute_dice_metric(outputs, msks)
                dice_accumulator += dice_score
                batch_count += 1
        
        return dice_accumulator / batch_count
    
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
        print('BRAIN MRI SEGMENTATION TRAINING')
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
            train_dice = self.run_training_epoch(train_loader)
            
            # Validation phase
            print('  Validating...')
            val_dice = self.run_validation_epoch(val_loader)
            
            # Update history
            self.history['train_dice'].append(train_dice)
            self.history['val_dice'].append(val_dice)
            self.history['epochs_completed'] = epoch
            
            # Print epoch summary
            print(f'\n  Summary:')
            print(f'    Train Dice: {train_dice:.4f}')
            print(f'    Val Dice:   {val_dice:.4f}')
            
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


def main():
    """Main execution function."""
    # Load datasets
    print('Loading datasets...')
    # Use the hipmri dataloaders (fall back gracefully if signature differs)
    train_loader, val_loader, test_loader = create_hipmri_dataloaders(
        batch_size=CONFIG['batch_size'])
    print(f'✓ Data loaded successfully\n')
    
    # Initialize trainer
    trainer = ModelTrainer(CONFIG)
    
    # Train model
    trainer.fit(train_loader, val_loader)
    
    # Evaluate on test set
    test_dice = evaluate_on_test(trainer, test_loader)
    
    # Final summary
    print('FINAL SUMMARY')
    print('='*70)
    print(f'Best Validation Dice: {trainer.best_dice:.4f}')
    print(f'Test Set Dice:        {test_dice:.4f}')
    print(f'Model saved to:       {CONFIG["checkpoint_dir"]}/best_model.pth')
    print('='*70)


if __name__ == '__main__':
    main()
