"""
HipMRI Prostate Segmentation Dataset
=====================================

This module provides data loading and preprocessing functionality for the HipMRI
prostate cancer segmentation dataset. It handles loading Nifti files (.nii.gz),
preprocessing, and data augmentation for 2D slice segmentation.

Based on the task requirement to load Nifti file format (Appendix B).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from typing import Tuple, List, Optional
import glob
import nibabel as nib
from PIL import Image
import random


class HipMRIDataset(Dataset):
    """
    HipMRI Prostate Segmentation Dataset
    
    This dataset loads 2D prostate MRI slices and their corresponding segmentation masks
    from Nifti files (.nii.gz format). The dataset contains 4 classes:
    - Class 0: Background
    - Class 1, 2, 3: Prostate regions
    """
    
    def __init__(self, 
                 data_dir: str,
                 split: str = 'train',
                 image_size: Tuple[int, int] = (256, 256),
                 augment: bool = True,
                 normalize: bool = True):
        """
        Initialise the HipMRI dataset
        
        Args:
            data_dir: Path to the keras_slices_data directory
            split: Dataset split ('train', 'validate', 'test')
            image_size: Target image size (height, width) - will resize to square
            augment: Whether to apply data augmentation (only for training)
            normalize: Whether to normalise images using z-score normalisation
        """
        self.data_dir = data_dir
        self.split = split
        self.image_size = image_size
        self.augment = augment and split == 'train'  # Only augment training data
        self.normalize = normalize
        
        # Set up paths based on split
        if split == 'train':
            self.image_dir = os.path.join(data_dir, 'keras_slices_train')
            self.mask_dir = os.path.join(data_dir, 'keras_slices_seg_train')
        elif split == 'validate':
            self.image_dir = os.path.join(data_dir, 'keras_slices_validate')
            self.mask_dir = os.path.join(data_dir, 'keras_slices_seg_validate')
        elif split == 'test':
            self.image_dir = os.path.join(data_dir, 'keras_slices_test')
            self.mask_dir = os.path.join(data_dir, 'keras_slices_seg_test')
        else:
            raise ValueError(f"Invalid split: {split}. Must be 'train', 'validate', or 'test'")
        
        # Get list of image files (Nifti .gz format)
        # Convert to absolute path to avoid working directory issues
        self.image_dir = os.path.abspath(self.image_dir)
        self.mask_dir = os.path.abspath(self.mask_dir)
        
        self.image_files = sorted(glob.glob(os.path.join(self.image_dir, '*.gz')))
        print(f"Found {len(self.image_files)} image files in {self.image_dir}")
        
        # Debug: print if no files found
        if len(self.image_files) == 0:
            print(f"⚠️  WARNING: No files found!")
            print(f"   Looking in: {self.image_dir}")
            print(f"   Directory exists: {os.path.exists(self.image_dir)}")
            if os.path.exists(self.image_dir):
                contents = os.listdir(self.image_dir)
                print(f"   Contents ({len(contents)} items): {contents[:5]}")
        
        # Verify that corresponding mask files exist
        self.valid_pairs = []
        for img_path in self.image_files:
            img_name = os.path.basename(img_path)
            # Convert case_XXX_week_Y_slice_Z.nii.gz to seg_XXX_week_Y_slice_Z.nii.gz
            mask_name = img_name.replace('case_', 'seg_')
            mask_path = os.path.join(self.mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                self.valid_pairs.append((img_path, mask_path))
            else:
                print(f"Warning: Missing mask for {img_name}")
        
        print(f"Found {len(self.valid_pairs)} valid image-mask pairs for {split} split")
        
        if len(self.valid_pairs) == 0:
            raise ValueError(f"No valid image-mask pairs found for split '{split}'")
    
    def __len__(self):
        return len(self.valid_pairs)
    
    def __getitem__(self, idx):
        """
        Get a single image-mask pair
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image, mask) tensors
            - image: (1, H, W) normalised float tensor
            - mask: (H, W) long tensor with values [0, 1, 2, 3]
        """
        img_path, mask_path = self.valid_pairs[idx]
        
        # Load Nifti files
        img_nifti = nib.load(img_path)
        mask_nifti = nib.load(mask_path)
        
        # Extract data as numpy arrays
        image = img_nifti.get_fdata(caching='unchanged')
        mask = mask_nifti.get_fdata(caching='unchanged')
        
        # Handle 3D arrays (sometimes Nifti files have extra dimension)
        if len(image.shape) == 3:
            image = image[:, :, 0]  # Take first slice
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]  # Take first slice
        
        # Ensure 2D
        assert len(image.shape) == 2, f"Expected 2D image, got shape {image.shape}"
        assert len(mask.shape) == 2, f"Expected 2D mask, got shape {mask.shape}"
        
        # Convert to PIL Image for resizing (maintains aspect ratio handling)
        image_pil = Image.fromarray((image / image.max() * 255).astype(np.uint8))
        mask_pil = Image.fromarray(mask.astype(np.uint8))
        
        # Resize to target size
        image_pil = image_pil.resize(self.image_size, Image.BILINEAR)
        mask_pil = mask_pil.resize(self.image_size, Image.NEAREST)  # Nearest neighbor for masks
        
        # Convert back to numpy
        image = np.array(image_pil, dtype=np.float32) / 255.0  # Normalise to [0, 1]
        mask = np.array(mask_pil, dtype=np.int64)
        
        # Ensure mask values are in [0, 1, 2, 3]
        mask = np.clip(mask, 0, 3)
        
        # Apply data augmentation (same seed for image and mask)
        if self.augment:
            seed = random.randint(0, 2**32)
            random.seed(seed)
            torch.manual_seed(seed)
            
            # Random horizontal flip (make copy to avoid negative strides)
            if random.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            
            # Random vertical flip (make copy to avoid negative strides)
            if random.random() < 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()
            
            # Random rotation (±15 degrees)
            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                # Convert to tensor for rotation
                image_t = torch.from_numpy(image.copy()).unsqueeze(0)
                mask_t = torch.from_numpy(mask.copy()).unsqueeze(0)
                
                image_t = TF.rotate(image_t, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
                mask_t = TF.rotate(mask_t, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)
                
                image = image_t.squeeze(0).numpy().copy()
                mask = mask_t.squeeze(0).numpy().astype(np.int64).copy()
                mask = np.clip(mask, 0, 3)
        
        # Convert to tensors (ensure contiguous array)
        image = torch.from_numpy(np.ascontiguousarray(image)).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask)).long()
        
        # Add channel dimension to image
        image = image.unsqueeze(0)  # (1, H, W)
        
        # Normalise image using z-score normalisation
        if self.normalize:
            mean = image.mean()
            std = image.std()
            if std > 0:
                image = (image - mean) / std
            else:
                image = image - mean  # Handle constant images
        
        return image, mask
    
    def get_class_weights(self):
        """
        Calculate class weights for handling class imbalance
        
        Returns:
            Tensor of class weights (4 classes)
        """
        class_counts = torch.zeros(4)
        
        print("Calculating class weights...")
        for i in range(min(len(self.valid_pairs), 1000)):  # Sample subset for speed
            _, mask_path = self.valid_pairs[i]
            mask_nifti = nib.load(mask_path)
            mask = mask_nifti.get_fdata(caching='unchanged')
            
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]
            
            mask = np.clip(mask.astype(np.int64), 0, 3)
            
            for class_id in range(4):
                class_counts[class_id] += (mask == class_id).sum()
        
        # Calculate weights (inverse frequency)
        total_pixels = class_counts.sum()
        class_weights = total_pixels / (4 * class_counts + 1e-6)
        
        return class_weights


def create_data_loaders(data_dir: str,
                       batch_size: int = 8,
                       num_workers: int = 4,
                       image_size: Tuple[int, int] = (256, 256)) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for train, validation, and test sets
    
    Args:
        data_dir: Path to the keras_slices_data directory
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        image_size: Target image size (height, width)
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Create datasets
    train_dataset = HipMRIDataset(data_dir, split='train', image_size=image_size, augment=True)
    val_dataset = HipMRIDataset(data_dir, split='validate', image_size=image_size, augment=False)
    test_dataset = HipMRIDataset(data_dir, split='test', image_size=image_size, augment=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=False
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset
    data_dir = "keras_slices_data"
    print(f"Testing dataset with data_dir: {data_dir}")
    
    # Create a test dataset
    test_dataset = HipMRIDataset(data_dir, split='train', image_size=(256, 256))
    
    print(f"Dataset size: {len(test_dataset)}")
    if len(test_dataset) > 0:
        image, mask = test_dataset[0]
        print(f"Image shape: {image.shape}")
        print(f"Mask shape: {mask.shape}")
        print(f"Image dtype: {image.dtype}, min: {image.min():.4f}, max: {image.max():.4f}")
        print(f"Mask dtype: {mask.dtype}, unique values: {torch.unique(mask)}")
        
        # Test data loaders
        train_loader, val_loader, test_loader = create_data_loaders(data_dir, batch_size=4)
        
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        
        # Test a batch
        for images, masks in train_loader:
            print(f"Batch image shape: {images.shape}")
            print(f"Batch mask shape: {masks.shape}")
            print(f"Batch mask unique values: {torch.unique(masks)}")
            break
    else:
        print("No data found!")

