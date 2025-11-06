import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import os
from pathlib import Path
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data paths
DATA_ROOT = '/home/groups/comp3710/OASIS'
TRAIN_IMG_DIR = f'{DATA_ROOT}/keras_png_slices_train'
TRAIN_SEG_DIR = f'{DATA_ROOT}/keras_png_slices_seg_train'
VAL_IMG_DIR = f'{DATA_ROOT}/keras_png_slices_validate'
VAL_SEG_DIR = f'{DATA_ROOT}/keras_png_slices_seg_validate'
TEST_IMG_DIR = f'{DATA_ROOT}/keras_png_slices_test'
TEST_SEG_DIR = f'{DATA_ROOT}/keras_png_slices_seg_test'

# Map raw PNG values to class indices. Values retrieved at runtime using PIL.
# Expect 4 unique PNG values -> classes from OASIS dataset.
LABEL_MAP = None

class OASISDataset(Dataset):
    """Custom dataset for OASIS brain MRI slices and segmentation masks"""

    def __init__(self, img_dir, seg_dir, label_map, augment=False):
        """
        Dataset constructor

        @param img_dir Directory to load input images from
        @param seg_dir Directory to load segmentation masks from
        @param label_map Dictionary to maps unique PNG values to class indices 
        @param augment Whether or not to augment training data (default: faulse)
        """
        self.img_dir = img_dir
        self.seg_dir = seg_dir
        self.label_map = label_map
        self.augment = augment
        
        # Get all image filenames
        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
        
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        # Load image
        img_name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        img = np.array(Image.open(img_path), dtype=np.float32)
        
        # Load segmentation mask
        seg_name = img_name.replace('case_', 'seg_')
        seg_path = os.path.join(self.seg_dir, seg_name)
        seg = np.array(Image.open(seg_path), dtype=np.uint8)
        
        # Map labels: [0, 85, 170, 255] -> [0, 1, 2, 3]
        seg_mapped = np.zeros_like(seg)
        for old_val, new_val in self.label_map.items():
            seg_mapped[seg == old_val] = new_val
        
        # Normalize image to [0, 1]
        img = img / 255.0
        
        # Add channel dimension
        img = np.expand_dims(img, axis=0)
        
        # Convert to tensors
        img = torch.from_numpy(img).float()
        seg = torch.from_numpy(seg_mapped).long()
        
        # Basic augmentation
        if self.augment:
            if torch.rand(1) > 0.5:
                img = torch.flip(img, dims=[2])  # Horizontal flip
                seg = torch.flip(seg, dims=[1])
        
        return img, seg

class ConvBlock(nn.Module):
    """Double convolution block: Conv-BN-ReLU-Conv-BN-ReLU"""
    
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            # First convolution layer
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), # Normalise activations to stabilize training
            nn.ReLU(inplace=True), # Nonlinearity for feature learning

            # Second convolution layer
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x) # Apply sequential block to input tensor

class AttentionBlock(nn.Module):
    """Attention gate for focusing on relevant spatial regions in U-Net skip connections"""
    
    def __init__(self, F_g, F_l, F_int):
        super(AttentionBlock, self).__init__()
        self.W_g = nn.Sequential(
            """
            @param F_g Number of feature channels in the gating signal (from decoder)
            @param F_l Number of feature channels in the skip connection (from encoder)
            @param F_int Number of intermediate channels for computing attention
            """
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # 1x1 convolution to project gating signal to intermediate feature space
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # 1x1 convolution to project encoder features to same intermediate space
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True) # Nonlinearity for combining features
        
    def forward(self, g, x):
        g1 = self.W_g(g) # Transform decoder input (context)
        x1 = self.W_x(x) # Transform encoder input (skip feature)

        # Add projected tensors and apply ReLU
        psi = self.relu(g1 + x1)
        psi = self.psi(psi) # Apply spatial attention weights

        # Apply attention mask to suppress irrelevant regions
        return x * psi # Output tensor shape: (batch, 1, H, W)
