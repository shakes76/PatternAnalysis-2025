import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from modules import UNet
from dataset import DataSegmenter2D, get_image_path_hip_mri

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


def main():
    """Main execution function."""
    print("="*70)
    print("LOADING TEST DATASET")
    print("="*70)
    
    # Get file paths for test set
    test_img_path = get_image_path_hip_mri('test', 'image')
    test_mask_path = get_image_path_hip_mri('test', 'mask')
    
    print(f'Test images: {test_img_path}')
    print(f'Test masks: {test_mask_path}')
    
    # Create test dataset
    test_dataset = DataSegmenter2D(test_img_path, test_mask_path, augment=False)
    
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
    mean_dice = evaluate_model(model_path, test_loader)
    
    print(f"\nFinal Test Dice Score: {mean_dice:.4f}")


if __name__ == '__main__':
    main()