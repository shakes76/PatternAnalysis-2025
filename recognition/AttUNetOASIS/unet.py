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