import torch
from torch.utils.data import Dataset
import nibabel as nib
import os
import numpy as np
import random


class MedicalImageDataset(Dataset):
    def __init__(self, image_dir, mask_dir, patch_size = (256,256,128), transform=None, augment=False):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.augment = augment
        self.image_filenames = sorted(os.listdir(image_dir))
        self.mask_filenames = sorted(os.listdir(mask_dir))
        self.target_size = patch_size

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_filenames[idx])

        image = nib.load(image_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()

        # Normalize the image
        image = (image - np.min(image)) / (np.max(image) - np.min(image))

        # Convert to float32
        image = image.astype(np.float32)

        mask = mask.astype(np.int64)
        mask = np.clip(mask, 0, None)

        if self.augment:
            pass

        # Add channel dimension
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        if self.transform:
            pass

        return torch.tensor(image).float(), torch.tensor(mask).long()