"""
Prediction and Evaluation Script for HipMRI Prostate Segmentation
==================================================================

This module provides functionality for making predictions with the trained
2D Improved UNet model and evaluating results on the test set.

Features:
- Load trained model and make predictions
- Calculate per-class Dice coefficients (all 4 classes)
- Visualise original images, ground truth masks, and predictions
- Save prediction results and visualisations
- Report if requirement (all classes ≥0.75 Dice) is met
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import argparse
import json
from tqdm import tqdm

from task3.dataset import HipMRIDataset, create_data_loaders
from task3.modules import ImprovedUNet, dice_coefficient, iou_score


class Predictor:
    """
    Predictor class for the 2D Improved UNet model
    """
    
    def __init__(self, model_path: str, device: torch.device, num_classes: int = 4, base_channels: int = 32, deep_supervision: bool = None):
        """
        Initialise the predictor
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on
            num_classes: Number of segmentation classes (4 for prostate)
            base_channels: Base number of channels (should match training)
            deep_supervision: Whether to use deep supervision (None = auto-detect from checkpoint)
        """
        self.device = device
        self.num_classes = num_classes
        
        # Load checkpoint first to check config
        checkpoint = torch.load(model_path, map_location=device)
        
        # Auto-detect deep_supervision from checkpoint config if not provided
        if deep_supervision is None:
            if 'config' in checkpoint and 'deep_supervision' in checkpoint['config']:
                deep_supervision = checkpoint['config']['deep_supervision']
                print(f"Auto-detected deep_supervision={deep_supervision} from checkpoint config")
            else:
                # Check if checkpoint has deep supervision layers
                has_deep_sup = any('deep_sup' in key for key in checkpoint.get('model_state_dict', {}).keys())
                deep_supervision = has_deep_sup
                print(f"Auto-detected deep_supervision={deep_supervision} from model state dict")
        
        # Load model
        self.model = ImprovedUNet(
            in_channels=1,
            num_classes=num_classes,
            base_channels=base_channels,
            deep_supervision=deep_supervision
        )
        
        # Load checkpoint state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(device)
        self.model.eval()
        
        print(f"[OK] Model loaded from: {model_path}")
        print(f"   deep_supervision: {deep_supervision}")
        if 'best_min_dice' in checkpoint:
            print(f"Training info: {checkpoint['epoch']} epochs")
            print(f"Best min Dice: {checkpoint['best_min_dice']:.4f}")
            print(f"Best mean Dice: {checkpoint['best_mean_dice']:.4f}")
        elif 'epoch' in checkpoint:
            print(f"Training info: {checkpoint['epoch']} epochs")
    
    def predict_single(self, image: torch.Tensor) -> torch.Tensor:
        """
        Make prediction for a single image
        
        Args:
            image: Input image tensor (1, H, W)
            
        Returns:
            Predicted segmentation mask (H, W)
        """
        with torch.no_grad():
            # Add batch dimension if needed
            if image.dim() == 3:
                image = image.unsqueeze(0)
            
            image = image.to(self.device)
            
            # Forward pass
            output = self.model(image)
            
            # Get predicted class
            pred_mask = torch.argmax(output, dim=1)
            
            return pred_mask.squeeze(0).cpu()
    
    def evaluate_dataset(self, data_loader, save_dir: str = None, num_samples: int = 10):
        """
        Evaluate model on a dataset and calculate metrics
        
        Args:
            data_loader: DataLoader for the dataset
            save_dir: Directory to save visualisations
            num_samples: Number of samples to visualise
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_targets = []
        
        print(f"Evaluating on {len(data_loader.dataset)} samples...")
        
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(tqdm(data_loader, desc="Evaluating")):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Store predictions and targets
                all_preds.append(outputs)
                all_targets.append(masks)
        
        # Concatenate all predictions and targets
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Calculate per-class metrics
        per_class_dice = dice_coefficient(all_preds, all_targets)
        per_class_iou = iou_score(all_preds, all_targets)
        
        # Calculate mean metrics
        mean_dice = per_class_dice.mean().item()
        min_dice = per_class_dice.min().item()
        mean_iou = per_class_iou.mean().item()
        
        # Check if requirement is met
        requirement_met = min_dice >= 0.75
        
        # Print results
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"\nPer-class Dice Coefficients:")
        for i in range(self.num_classes):
            dice_val = per_class_dice[i].item()
            # Use ASCII-safe status symbols for Windows compatibility
            status_symbol = "[OK]" if dice_val >= 0.75 else "[FAIL]"
            print(f"  Class {i}: {dice_val:.4f} {status_symbol}")
        
        print(f"\nPer-class IoU Scores:")
        for i in range(self.num_classes):
            iou_val = per_class_iou[i].item()
            print(f"  Class {i}: {iou_val:.4f}")
        
        print(f"\nSummary:")
        print(f"  Mean Dice: {mean_dice:.4f}")
        print(f"  Min Dice: {min_dice:.4f}")
        print(f"  Mean IoU: {mean_iou:.4f}")
        requirement_status = "[MET]" if requirement_met else "[NOT MET]"
        print(f"\nRequirement (all classes >=0.75 Dice): {requirement_status}")
        print("="*60)
        
        # Save results to JSON
        results = {
            'per_class_dice': per_class_dice.cpu().tolist(),
            'per_class_iou': per_class_iou.cpu().tolist(),
            'mean_dice': mean_dice,
            'min_dice': min_dice,
            'mean_iou': mean_iou,
            'requirement_met': requirement_met
        }
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            
            # Save JSON results
            results_path = os.path.join(save_dir, 'evaluation_results.json')
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {results_path}")
            
            # Save visualisations
            if save_dir:
                print(f"\n[Saving] Visualisations to: {os.path.abspath(save_dir)}")
                self.visualise_samples(data_loader, save_dir, num_samples)
            else:
                print("[WARNING] save_dir not provided, skipping visualisations")
        
        return results
    
    def visualise_samples(self, data_loader, save_dir: str, num_samples: int = 10):
        """
        Visualise predictions for sample images
        
        Args:
            data_loader: DataLoader for the dataset
            save_dir: Directory to save visualisations
            num_samples: Number of samples to visualise
        """
        self.model.eval()
        
        # Class colours for visualisation (background + 3 prostate regions)
        # Note: Variable name 'colors' kept as-is for code compatibility
        colors = [
            [0, 0, 0],      # Class 0: Black (background)
            [1, 0, 0],      # Class 1: Red
            [0, 1, 0],      # Class 2: Green
            [0, 0, 1],      # Class 3: Blue
        ]
        class_names = ['Background', 'Prostate Region 1', 'Prostate Region 2', 'Prostate Region 3']
        
        dataset = data_loader.dataset
        indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
        
        print(f"\nGenerating visualisations for {len(indices)} samples...")
        
        for idx in tqdm(indices, desc="Visualising"):
            image, mask_true = dataset[idx]
            
            # Make prediction
            pred_mask = self.predict_single(image)
            
            # Convert to numpy for visualisation
            image_np = image.squeeze().numpy()
            mask_true_np = mask_true.numpy().astype(np.uint8)
            pred_mask_np = pred_mask.numpy().astype(np.uint8)
            
            # Calculate Dice for this sample
            image_t = image.unsqueeze(0).to(self.device)
            mask_t = mask_true.unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(image_t)
                sample_dice = dice_coefficient(output, mask_t)
            
            # Create visualisation
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            
            # Original image
            axes[0].imshow(image_np, cmap='gray')
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            # Ground truth mask
            mask_true_coloured = np.zeros((*mask_true_np.shape, 3))
            for i, color in enumerate(colors):
                mask_true_coloured[mask_true_np == i] = color
            axes[1].imshow(mask_true_coloured)
            axes[1].set_title('Ground Truth')
            axes[1].axis('off')
            
            # Prediction
            pred_mask_coloured = np.zeros((*pred_mask_np.shape, 3))
            for i, color in enumerate(colors):
                pred_mask_coloured[pred_mask_np == i] = color
            axes[2].imshow(pred_mask_coloured)
            axes[2].set_title('Prediction')
            axes[2].axis('off')
            
            # Overlay
            overlay = image_np.copy()
            overlay = (overlay - overlay.min()) / (overlay.max() - overlay.min())
            overlay = np.stack([overlay, overlay, overlay], axis=-1)
            # Add coloured prediction overlay with transparency
            overlay = 0.6 * overlay + 0.4 * pred_mask_coloured
            axes[3].imshow(overlay)
            axes[3].set_title('Overlay')
            axes[3].axis('off')
            
            # Add Dice scores as text
            dice_text = f"Dice: {sample_dice[0]:.3f}, {sample_dice[1]:.3f}, {sample_dice[2]:.3f}, {sample_dice[3]:.3f}"
            fig.suptitle(f'Sample {idx} - {dice_text}', fontsize=10)
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, f'sample_{idx}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [OK] Saved: {save_path}")
        
        abs_save_dir = os.path.abspath(save_dir)
        print(f"\n[OK] Visualisations saved to: {abs_save_dir}")
        print(f"   Files: {sorted([f for f in os.listdir(save_dir) if f.startswith('sample_')])}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate 2D Improved UNet on HipMRI Prostate Segmentation')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data_dir', type=str, default='keras_slices_data',
                        help='Path to keras_slices_data directory')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'validate', 'test'],
                        help='Dataset split to evaluate on')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--image_size', type=int, nargs=2, default=[256, 256],
                        help='Target image size (height width)')
    parser.add_argument('--base_channels', type=int, default=32,
                        help='Base number of channels (should match training)')
    parser.add_argument('--deep_supervision', action='store_true', default=None,
                        help='Use deep supervision (auto-detected from checkpoint if not specified)')
    parser.add_argument('--save_dir', type=str, default='predictions',
                        help='Directory to save results and visualisations')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of samples to visualise')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create predictor (deep_supervision will be auto-detected if None)
    predictor = Predictor(
        model_path=args.model_path,
        device=device,
        num_classes=4,
        base_channels=args.base_channels,
        deep_supervision=args.deep_supervision  # None = auto-detect, True = force enable, False = force disable
    )
    
    # Create data loader
    _, _, test_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=tuple(args.image_size)
    )
    
    # Select appropriate loader based on split
    if args.split == 'train':
        train_loader, _, _ = create_data_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_size=tuple(args.image_size)
        )
        data_loader = train_loader
    elif args.split == 'validate':
        _, val_loader, _ = create_data_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_size=tuple(args.image_size)
        )
        data_loader = val_loader
    else:
        data_loader = test_loader
    
    # Evaluate
    results = predictor.evaluate_dataset(
        data_loader=data_loader,
        save_dir=args.save_dir,
        num_samples=args.num_samples
    )
    
    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    requirement_status = "[YES]" if results['requirement_met'] else "[NO]"
    print(f"All classes Dice >= 0.75: {requirement_status}")
    print(f"Minimum Dice: {results['min_dice']:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

