import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import nibabel as nib
import os
import numpy as np
import random
import re
import matplotlib.pyplot as plt
import scipy.ndimage


def stem(name: str) -> str:
    # strip extensions and common suffixes; customize as needed
    stem = re.sub(r'\.nii(\.gz)?$', '', name)
    stem = re.sub(r'_(LFOV|SEMANTIC|LABEL|MASK)$', '', stem, flags=re.IGNORECASE)
    return stem

class MedicalImageDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, augment=False,
                 normalize="minmax", cache=False, target_size=(256, 256, 128),
                 target_spacing=(1.0, 1.0, 1.0)):
        
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.augment = augment
        self.normalize = normalize
        self.cache = cache
        self.target_size = tuple(int(x) for x in target_size)
        self.target_spacing = tuple(float(x) for x in target_spacing)

        img_files = [f for f in os.listdir(image_dir) if f.endswith('.nii.gz')]
        msk_files = [f for f in os.listdir(mask_dir) if f.endswith('.nii.gz')]

        img_map = {stem(f): f for f in img_files}
        msk_map = {stem(f): f for f in msk_files}
        self.ids = sorted(set(img_map).intersection(msk_map))

        assert self.ids, "No matching image/mask ID stems found."

        self.image_files = [img_map[i] for i in self.ids]
        self.mask_files  = [msk_map[i] for i in self.ids]

        self.cache_data = {} if cache else None

    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        if self.cache and idx in self.cache_data:
            return self.cache_data[idx]

        # --- Load & canonicalize to RAS ---
        img_nii = nib.as_closest_canonical(
            nib.load(os.path.join(self.image_dir, self.image_files[idx])))
        msk_nii = nib.as_closest_canonical(
            nib.load(os.path.join(self.mask_dir, self.mask_files[idx])))

        image = img_nii.get_fdata().astype(np.float32)       # (X,Y,Z) in RAS
        mask  = msk_nii.get_fdata().astype(np.float32)

        orig_spacing = img_nii.header.get_zooms()[:3]

        # --- Resample to target spacing ---
        image, mask = self.resample_to_spacing(image, mask, orig_spacing, self.target_spacing)

        # --- Clean & normalize image ---
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        image = self.normalize_image(image)

        # --- Bring to target size via crop/pad (no extra interpolation for mask) ---
        image = self.center_crop_or_pad(image, self.target_size, fill_value=0.0)
        mask  = self.center_crop_or_pad(mask,  self.target_size, fill_value=0.0)

        # --- Augmentations (keep image/mask in sync) ---
        if self.augment:
            image, mask = self.apply_augmentation(image, mask)

        # --- Final typing ---
        mask = np.clip(mask, 0, None).round().astype(np.int64)

        # --- To tensors with correct 3D order: (C,D,H,W) for Conv3d ---
        # Current arrays are (H,W,D) after our crop/pad; make them (D,H,W)
        image = np.transpose(image, (2, 0, 1))  # (D,H,W)
        mask  = np.transpose(mask,  (2, 0, 1))  # (D,H,W)

        image_tensor = torch.from_numpy(image[None, ...]).float()  # (1,D,H,W)
        mask_tensor  = torch.from_numpy(mask).long()               # (D,H,W)

        if self.transform:
            image_tensor, mask_tensor = self.transform(image_tensor, mask_tensor)

        if self.cache:
            # Optionally cast to half to save RAM: image_tensor = image_tensor.half()
            self.cache_data[idx] = (image_tensor, mask_tensor)

        return image_tensor, mask_tensor

    # --- Normalization ---
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        # optional robust clipping
        p1, p99 = np.percentile(image, [1, 99])
        image = np.clip(image, p1, p99)
        if self.normalize == "zscore":
            std = image.std()
            if std < 1e-6:
                return np.zeros_like(image, dtype=np.float32)
            return ((image - image.mean()) / (std + 1e-8)).astype(np.float32)
        else:  # minmax
            mn, mx = image.min(), image.max()
            if mx - mn < 1e-6:
                return np.zeros_like(image, dtype=np.float32)
            return ((image - mn) / (mx - mn)).astype(np.float32)

    # --- Spacing resample ---
    def resample_to_spacing(self, image, mask, original_spacing, target_spacing):
        factors = tuple(os / ts for os, ts in zip(original_spacing, target_spacing))
        # Image: linear; Mask: nearest
        img_rs = scipy.ndimage.zoom(image, factors, order=1)
        msk_rs = scipy.ndimage.zoom(mask,  factors, order=0)
        return img_rs, msk_rs

    # --- Crop/pad to target without geometric scaling ---
    def center_crop_or_pad(self, vol: np.ndarray, target_size, fill_value=0):
        out = np.full(target_size, fill_value, dtype=vol.dtype)
        in_sz  = np.array(vol.shape)
        tgt_sz = np.array(target_size)
        # compute start indices
        in_start  = np.maximum((in_sz - tgt_sz) // 2, 0)
        out_start = np.maximum((tgt_sz - in_sz) // 2, 0)
        # compute copy sizes
        copy_sz = np.minimum(in_sz, tgt_sz)
        i0,i1,i2 = in_start
        o0,o1,o2 = out_start
        c0,c1,c2 = copy_sz
        out[o0:o0+c0, o1:o1+c1, o2:o2+c2] = vol[i0:i0+c0, i1:i1+c1, i2:i2+c2]
        return out

    # --- Augmentations ---
    def apply_augmentation(self, image, mask):
        # flips
        if random.random() < 0.5:
            axes = random.sample([0, 1, 2], k=random.randint(1, 3))
            for ax in axes:
                image = np.flip(image, axis=ax).copy()
                mask  = np.flip(mask,  axis=ax).copy()

        # rotation in a random plane
        if random.random() < 0.5:
            planes = [(0,1), (0,2), (1,2)]
            axes = random.choice(planes)
            angle = random.uniform(-20, 20)
            image = scipy.ndimage.rotate(image, angle, axes=axes, reshape=False, mode='nearest', order=1)
            mask  = scipy.ndimage.rotate(mask,  angle, axes=axes, reshape=False, mode='nearest', order=0)

        # zoom (then crop/pad back to target)
        if random.random() < 0.5:
            z = random.uniform(0.9, 1.1)
            image = scipy.ndimage.zoom(image, (z, z, z), order=1)
            mask  = scipy.ndimage.zoom(mask,  (z, z, z), order=0)
            image = self.center_crop_or_pad(image, self.target_size, 0.0)
            mask  = self.center_crop_or_pad(mask,  self.target_size, 0.0)

        # gaussian noise
        if random.random() < 0.5:
            std = random.uniform(0.005, 0.02)
            image = image + np.random.normal(0, std, image.shape).astype(np.float32)

        # intensity scaling
        if random.random() < 0.5:
            scale = random.uniform(0.9, 1.1)
            image = image * scale

        # keep image in a sane range for stability
        image = np.clip(image, image.min(), image.max())
        return image, mask
    