import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
import matplotlib.pyplot as plt

from modules import UNet
from dataset import DataSegmenter, get_image_path

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Predict Using device: {device}')


def compute_dice_score(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate Dice score for multi-class segmentation.
    
    Args:
        logits: Raw model outputs [B, C, H, W] (before softmax)
        targets: One-hot encoded ground truth [B, C, H, W]
    
    Returns:
        Mean Dice score across all classes (float)
    """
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


def evaluate_model(model_path, test_loader):
    """
    Loads a saved model and evaluates Dice score on the test dataset.
    
    Args:
        model_path (str): Path to the saved model .pth file
        test_loader (DataLoader): Test data loader
    
    Returns:
        float: Mean Dice score across test set
    """
    print("="*70)
    print("MODEL EVALUATION")
    print("="*70)
    print(f"Loading model from: {model_path}")
    
    # Load model with 6 output channels for multi-class segmentation
    model = UNet(in_channels=1, out_channels=6)
    checkpoint = torch.load(model_path, map_location=device)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from checkpoint (epoch {checkpoint.get('history', {}).get('epochs_completed', 'unknown')})")
        if 'best_dice' in checkpoint:
            print(f"Best validation Dice from training: {checkpoint['best_dice']:.4f}")
    else:
        model.load_state_dict(checkpoint)
        print("Model loaded successfully")
    
    model.to(device)
    model.eval()
    
    # Evaluate
    dice_scores = []
    
    print("\nEvaluating on test set...")
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images, masks = images.to(device), masks.to(device)
            
            # Forward pass (logits for multi-class)
            logits = model(images)
            
            # Calculate Dice for this batch
            dice = compute_dice_score(logits, masks)
            dice_scores.append(dice)
    
    # Calculate statistics
    mean_dice = np.mean(dice_scores)
    std_dice = np.std(dice_scores)
    min_dice = np.min(dice_scores)
    max_dice = np.max(dice_scores)
    
    # Report results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"Number of batches: {len(dice_scores)}")
    print(f"Mean Dice Score:   {mean_dice:.4f} ± {std_dice:.4f}")
    print(f"Min Dice Score:    {min_dice:.4f}")
    print(f"Max Dice Score:    {max_dice:.4f}")
    print("="*70 + "\n")
    
    return mean_dice


def save_prediction_visualisations(model, test_loader, output_dir='./outputs/predictions', max_samples=10):
    """
    Save prediction visualizations comparing input, ground truth, and predictions.
    
    Args:
        model: Trained model
        test_loader: DataLoader for test set
        output_dir: Directory to save visualization images
        max_samples: Maximum number of samples to visualize
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Define colors for each class
    class_colors = [
        (0.0, 0.0, 0.0),      # class 0 - black (background)
        (1.0, 0.0, 0.0),      # class 1 - red
        (0.0, 1.0, 0.0),      # class 2 - green
        (0.0, 0.0, 1.0),      # class 3 - blue
        (1.0, 1.0, 0.0),      # class 4 - yellow
        (1.0, 0.0, 1.0),      # class 5 - magenta
    ]
    
    def colorize_mask(mask_idx):
        """Convert class indices to RGB image."""
        h, w = mask_idx.shape
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        for c, color in enumerate(class_colors):
            rgb[mask_idx == c] = color
        return rgb
    
    model.eval()
    sample_count = 0
    
    print(f"\nSaving visualizations to {output_dir}...")
    
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(test_loader):
            if sample_count >= max_samples:
                break
                
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)  # [B, H, W]
            
            # Process each image in batch
            for i in range(images.shape[0]):
                if sample_count >= max_samples:
                    break
                
                # Get single sample
                img = images[i, 0].cpu().numpy()  # [H, W]
                gt_mask = torch.argmax(masks[i], dim=0).cpu().numpy()  # [H, W]
                pred_mask = preds[i].cpu().numpy()  # [H, W]
                
                # Normalize image for display
                if img.max() - img.min() > 1e-6:
                    img_display = (img - img.min()) / (img.max() - img.min())
                else:
                    img_display = img
                
                # Colorize masks
                gt_colored = colorize_mask(gt_mask)
                pred_colored = colorize_mask(pred_mask)
                
                # Create figure
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                
                axes[0].imshow(img_display, cmap='gray')
                axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
                axes[0].axis('off')
                
                axes[1].imshow(gt_colored)
                axes[1].set_title('Ground Truth', fontsize=12, fontweight='bold')
                axes[1].axis('off')
                
                axes[2].imshow(pred_colored)
                axes[2].set_title('Prediction', fontsize=12, fontweight='bold')
                axes[2].axis('off')
                
                plt.tight_layout()
                
                # Save figure
                output_path = os.path.join(output_dir, f'prediction_{sample_count:03d}.png')
                plt.savefig(output_path, dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                sample_count += 1
    
    print(f"✓ Saved {sample_count} visualization images to {output_dir}")


def main():
    """Main execution function."""
    print("="*70)
    print("LOADING TEST DATASET")
    print("="*70)
    
    # Get file paths for test set
    test_img_path = get_image_path('test', 'image')
    test_mask_path = get_image_path('test', 'mask')
    
    print(f'Test images: {test_img_path}')
    print(f'Test masks: {test_mask_path}')
    
    # Create test dataset
    test_dataset = DataSegmenter(test_img_path, test_mask_path, augment=False)
    
    # Create test dataloader
    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, 
        shuffle=False, 
        num_workers=0, 
        pin_memory=False
    )
    
    print(f'\n✓ Test data loaded successfully')
    print(f'  Test batches: {len(test_loader)}')
    print()
    
    # Evaluate the model
    model_path = './outputs/best_model.pth'
    
    # Load model for visualidation
    print("="*70)
    print("LOADING MODEL FOR VISUALIZATION")
    print("="*70)
    model = UNet(in_channels=1, out_channels=6)
    checkpoint = torch.load(model_path, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    print("Model loaded successfully\n")
    
    save_prediction_visualisations(model, test_loader, output_dir='./outputs/predictions', max_samples=5)
    
    # Evaluate Dice scores
    mean_dice = evaluate_model(model_path, test_loader)
    
    print(f"\nFinal Test Dice Score: {mean_dice:.4f}")
    print(f"Prediction images saved to: ./outputs/predictions/")


if __name__ == '__main__':
    main()