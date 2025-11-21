"""
Training Pipeline for HipMRI Prostate Segmentation
===================================================

This module implements the training, validation, and testing pipeline for the
2D Improved UNet model on the HipMRI prostate segmentation dataset.

Features:
- Training with combined Dice and Cross-Entropy loss
- Validation monitoring with per-class Dice tracking
- Early stopping based on minimum Dice across all classes
- Model checkpointing
- Comprehensive evaluation metrics for all 4 classes
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from datetime import datetime
import json

from task3.dataset import create_data_loaders, HipMRIDataset
from task3.modules import ImprovedUNet, CombinedLoss, dice_coefficient, iou_score


class Trainer:
    """
    Trainer class for the 2D Improved UNet model
    """
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader,
                 val_loader,
                 test_loader,
                 device: torch.device,
                 config: dict):
        """
        Initialise the trainer
        
        Args:
            model: The Improved UNet model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to run training on
            config: Training configuration dictionary
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config
        
        # Move model to device
        self.model = self.model.to(device)
        
        # Initialise loss function with class weights if provided
        self.criterion = CombinedLoss(
            dice_weight=config['dice_weight'],
            ce_weight=config['ce_weight'],
            class_weights=config.get('class_weights', None)
        )
        
        # Initialise optimiser
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=config['patience']
        )
        
        # Initialise TensorBoard writer
        if config.get('use_tensorboard', True):
            self.writer = SummaryWriter(log_dir=config['log_dir'])
        else:
            self.writer = None
        
        # Training state
        self.current_epoch = 0
        self.best_min_dice = 0.0  # Minimum Dice across all classes
        self.best_mean_dice = 0.0
        self.best_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.val_dice_scores = []  # Per-class Dice scores
        self.patience_counter = 0
        
        # Create output directory
        os.makedirs(config['output_dir'], exist_ok=True)
        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        print(f"Checkpoint directory: {os.path.abspath(config['checkpoint_dir'])}")
        print(f"Output directory: {os.path.abspath(config['output_dir'])}")
    
    def train_epoch(self) -> float:
        """
        Train for one epoch
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch+1}/{self.config["epochs"]}')
        
        for batch_idx, (images, masks) in enumerate(progress_bar):
            # Move data to device
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            if self.model.deep_supervision and self.model.training:
                outputs, deep_sup_outputs = self.model(images)
                
                # Main loss
                main_loss = self.criterion(outputs, masks)
                
                # Deep supervision losses
                deep_sup_losses = []
                for deep_sup_out in deep_sup_outputs:
                    deep_sup_losses.append(self.criterion(deep_sup_out, masks))
                
                # Combined loss
                loss = main_loss + 0.4 * sum(deep_sup_losses)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
            
            # Update weights
            self.optimizer.step()
            
            # Update loss
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        return total_loss / num_batches
    
    def validate(self) -> tuple:
        """
        Validate the model
        
        Returns:
            Tuple of (average_loss, per_class_dice, per_class_iou)
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        # Accumulate predictions and targets for metric calculation
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc='Validating'):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                total_loss += loss.item()
                
                # Store predictions and targets
                all_preds.append(outputs)
                all_targets.append(masks)
        
        # Concatenate all predictions and targets
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Calculate per-class metrics
        per_class_dice = dice_coefficient(all_preds, all_targets)
        per_class_iou = iou_score(all_preds, all_targets)
        
        avg_loss = total_loss / num_batches
        
        return avg_loss, per_class_dice, per_class_iou
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_min_dice': self.best_min_dice,
            'best_mean_dice': self.best_mean_dice,
            'best_epoch': self.best_epoch,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], 'latest_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
            torch.save(checkpoint, best_path)
            abs_path = os.path.abspath(best_path)
            print(f"✅ Saved best model with min Dice: {self.best_min_dice:.4f}")
            print(f"   Path: {abs_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_min_dice = checkpoint['best_min_dice']
        self.best_mean_dice = checkpoint['best_mean_dice']
        self.best_epoch = checkpoint['best_epoch']
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop"""
        print("Starting training...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(self.config['epochs']):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, per_class_dice, per_class_iou = self.validate()
            self.val_losses.append(val_loss)
            self.val_dice_scores.append(per_class_dice.cpu().numpy())
            
            # Calculate metrics
            mean_dice = per_class_dice.mean().item()
            min_dice = per_class_dice.min().item()  # Minimum across all classes
            
            # Update learning rate
            self.scheduler.step(mean_dice)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Mean Dice: {mean_dice:.4f}")
            print(f"  Min Dice: {min_dice:.4f}")
            print(f"  Per-class Dice: {per_class_dice.cpu().numpy()}")
            print(f"  Learning Rate: {current_lr:.6f}")
            
            # Log to TensorBoard
            if self.writer:
                self.writer.add_scalar('Loss/Train', train_loss, epoch)
                self.writer.add_scalar('Loss/Val', val_loss, epoch)
                self.writer.add_scalar('Metrics/Mean_Dice', mean_dice, epoch)
                self.writer.add_scalar('Metrics/Min_Dice', min_dice, epoch)
                for i in range(4):
                    self.writer.add_scalar(f'Dice/Class_{i}', per_class_dice[i].item(), epoch)
            
            # Check if best model
            is_best = min_dice > self.best_min_dice
            if is_best:
                self.best_min_dice = min_dice
                self.best_mean_dice = mean_dice
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best)
            
            # Early stopping checks
            # 1. Check if threshold is met (all classes ≥ 0.75) - stop immediately
            if min_dice >= 0.75:
                print(f"\n✅ Target achieved! All classes have Dice ≥ 0.75")
                print(f"   Min Dice: {min_dice:.4f} at epoch {epoch+1}")
                print(f"   Per-class Dice: {per_class_dice.cpu().numpy()}")
                print(f"   Stopping training early since requirement is met.")
                break
            
            # 2. Check patience-based early stopping (no improvement)
            if self.config['early_stop_patience'] > 0:
                if self.patience_counter >= self.config['early_stop_patience']:
                    print(f"\nEarly stopping triggered after {epoch+1} epochs (no improvement for {self.config['early_stop_patience']} epochs)")
                    print(f"Best min Dice: {self.best_min_dice:.4f} at epoch {self.best_epoch+1}")
                    print(f"Requirement met (all classes ≥0.75)? {self.best_min_dice >= 0.75}")
                    break
        
        # Close TensorBoard writer
        if self.writer:
            self.writer.close()
        
        # Plot training curves
        self.plot_training_curves()
        
        print(f"\nTraining completed!")
        print(f"Best min Dice: {self.best_min_dice:.4f} at epoch {self.best_epoch+1}")
        print(f"Requirement met (all classes ≥0.75)? {self.best_min_dice >= 0.75}")
    
    def plot_training_curves(self):
        """Plot training and validation curves"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Loss curves
        axes[0].plot(self.train_losses, label='Train Loss')
        axes[0].plot(self.val_losses, label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Mean Dice curve
        mean_dice_over_epochs = [dice.mean() for dice in self.val_dice_scores]
        axes[1].plot(mean_dice_over_epochs, label='Mean Dice')
        axes[1].axhline(y=0.75, color='r', linestyle='--', label='Target (0.75)')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Dice Score')
        axes[1].set_title('Mean Dice Score')
        axes[1].legend()
        axes[1].grid(True)
        
        # Per-class Dice curves
        for i in range(4):
            class_dice = [dice[i] for dice in self.val_dice_scores]
            axes[2].plot(class_dice, label=f'Class {i}')
        axes[2].axhline(y=0.75, color='r', linestyle='--', label='Target (0.75)')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Dice Score')
        axes[2].set_title('Per-class Dice Scores')
        axes[2].legend()
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config['output_dir'], 'training_curves.png'))
        print(f"Saved training curves to {self.config['output_dir']}/training_curves.png")


def main():
    parser = argparse.ArgumentParser(description='Train 2D Improved UNet for HipMRI Prostate Segmentation')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='keras_slices_data',
                        help='Path to keras_slices_data directory')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--image_size', type=int, nargs=2, default=[256, 256],
                        help='Target image size (height width)')
    
    # Model arguments
    parser.add_argument('--base_channels', type=int, default=32,
                        help='Base number of channels')
    parser.add_argument('--deep_supervision', action='store_true', default=True,
                        help='Use deep supervision')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--dice_weight', type=float, default=0.5,
                        help='Weight for Dice loss')
    parser.add_argument('--ce_weight', type=float, default=0.5,
                        help='Weight for Cross-Entropy loss')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping value (0 to disable)')
    parser.add_argument('--patience', type=int, default=10,
                        help='LR scheduler patience')
    parser.add_argument('--early_stop_patience', type=int, default=20,
                        help='Early stopping patience')
    parser.add_argument('--use_class_weights', action='store_true',
                        help='Use class weights for imbalanced classes')
    
    # Checkpoint arguments
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory for results')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory for saving checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory for TensorBoard logs')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=tuple(args.image_size)
    )
    
    # Calculate class weights if requested
    class_weights = None
    if args.use_class_weights:
        print("Calculating class weights...")
        train_dataset = train_loader.dataset
        class_weights = train_dataset.get_class_weights().to(device)
        print(f"Class weights: {class_weights.cpu().numpy()}")
    
    # Create model
    model = ImprovedUNet(
        in_channels=1,
        num_classes=4,
        base_channels=args.base_channels,
        deep_supervision=args.deep_supervision
    )
    
    # Training configuration
    config = {
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'dice_weight': args.dice_weight,
        'ce_weight': args.ce_weight,
        'grad_clip': args.grad_clip,
        'patience': args.patience,
        'early_stop_patience': args.early_stop_patience,
        'class_weights': class_weights,
        'output_dir': args.output_dir,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir,
        'use_tensorboard': True
    }
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=config
    )
    
    # Load checkpoint if resuming
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()

