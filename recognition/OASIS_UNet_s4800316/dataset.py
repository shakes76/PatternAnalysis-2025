"""Dataset and dataloaders for OASIS brain MRI segmentation.

This module provides a minimal `torch.utils.data.Dataset` to read grayscale
OASIS PNG slices and their corresponding binary segmentation masks, resize them
to a fixed size, and return tensors suitable for a UNet.

- Images are loaded in grayscale and resized to `IMG_SIZE`.
- Masks are binarized after resizing (threshold 0.5).
- Directory structure is expected to match the provided OASIS splits.
"""

import os
import glob
import re
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


# Target spatial size used throughout the project (H, W)
IMG_SIZE = (128, 128)


class OASISDataset(Dataset):
    """Paired image-mask dataset for OASIS PNG slices.

    Expects filenames like `case_XXXX_slice_YYY.png` for images and
    `seg_XXXX_slice_YYY.png` for masks; pairs are matched by the
    common `XXXX_slice_YYY` identifier.
    """

    def __init__(self, image_dir: str, mask_dir: str, transform=None) -> None:
        """Initialize the dataset by scanning and pairing files.

        Args:
            image_dir: Directory containing input PNG slices.
            mask_dir: Directory containing corresponding segmentation masks.
            transform: Optional callable to apply to both image and mask
                (not used in current pipeline; kept for extensibility).
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # Find all candidate files matching expected patterns
        image_paths = glob.glob(os.path.join(image_dir, "case_*.png"))
        mask_paths = glob.glob(os.path.join(mask_dir, "seg_*.png"))

        id_pattern = re.compile(r"(\d+_slice_\d+)")

        def extract_id(path: str) -> str | None:
            """Extract the `NNNN_slice_MMM` identifier from a filename."""
            m = id_pattern.search(os.path.basename(path))
            return m.group(1) if m else None

        img_by_id = {extract_id(p): p for p in image_paths if extract_id(p) is not None}
        msk_by_id = {extract_id(p): p for p in mask_paths if extract_id(p) is not None}

        common_ids = sorted(set(img_by_id.keys()).intersection(msk_by_id.keys()))
        self.pairs: List[Tuple[str, str]] = [(img_by_id[i], msk_by_id[i]) for i in common_ids]

        if len(self.pairs) == 0:
            raise RuntimeError(f"No image/mask pairs found in {image_dir} and {mask_dir}.")

        print(f"Loaded {len(self.pairs)} image-mask pairs from {image_dir} and {mask_dir}.")

    def __len__(self) -> int:  # type: ignore[override]
        """Number of paired samples available."""
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """Load and return a single (image, mask) pair as tensors.

        Returns:
            image: Float tensor shaped `(1, H, W)` in [0, 1].
            mask: Float tensor shaped `(1, H, W)` with values {0.0, 1.0}.
        """
        img_path, msk_path = self.pairs[idx]

        # Load as single-channel grayscale
        img = Image.open(img_path).convert("L")
        msk = Image.open(msk_path).convert("L")

        # Resize images (bilinear) and masks (nearest-neighbor to avoid soft labels)
        img = TF.resize(img, IMG_SIZE, interpolation=InterpolationMode.BILINEAR)
        msk = TF.resize(msk, IMG_SIZE, interpolation=InterpolationMode.NEAREST)

        # Convert to tensors in [0, 1]
        img_t = TF.to_tensor(img).float()  # (1,H,W) in [0,1]
        msk_t = TF.to_tensor(msk).float()  # (1,H,W) in [0,1]

        # Binarize mask at 0.5 threshold
        msk_t = (msk_t > 0.5).float()

        return img_t, msk_t
    
def get_dataloaders(batch_size: int = 8) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test dataloaders for the OASIS dataset.

    Note: The base directory is specific to the COMP3710 environment.

    Args:
        batch_size: Number of samples per batch.

    Returns:
        `(train_loader, val_loader, test_loader)` with pinned memory and
        worker threads for better throughput.
    """
    base_dir = "/home/groups/comp3710/OASIS"
    train_image_dir = os.path.join(base_dir, "keras_png_slices_train")
    train_mask_dir = os.path.join(base_dir, "keras_png_slices_seg_train")
    val_image_dir = os.path.join(base_dir, "keras_png_slices_validate")
    val_mask_dir = os.path.join(base_dir, "keras_png_slices_seg_validate")
    test_image_dir = os.path.join(base_dir, "keras_png_slices_test")
    test_mask_dir = os.path.join(base_dir, "keras_png_slices_seg_test")

    train_ds = OASISDataset(train_image_dir, train_mask_dir)
    val_ds = OASISDataset(val_image_dir, val_mask_dir)
    test_ds = OASISDataset(test_image_dir, test_mask_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader
