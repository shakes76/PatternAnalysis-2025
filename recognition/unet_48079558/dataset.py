import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class OASISDataset(Dataset):
    """Dataset class for loading OASIS brain MRI slices and segmentation data"""

    def __init__(self, image_dir, mask_dir, num_classes, transform=None):
        """

        :param image_dir: Directory with input images (case_*.png)
        :param mask_dir: Directory with segmentation masks (seg_*.png)
        :param num_classes: Number of segmentation classes
        :param transform: Optionally transform images
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.num_classes = num_classes
        self.transform = transform

        # Get all image filenames
        self.image_files = [f for f in os.listdir(image_dir)]

        print(f"Loaded {len(self.image_files)} images from {image_dir}")

    def _normalise_image(self, image):
        """Normalise image to float between 0 and 1"""
        image = image.astype(np.float32)
        # Min-max normalisation (subtract min from each data point divided by range)
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        return image

    def _map_mask_to_classes(self, mask):
        """Map each grayscale mask value to a class index"""
        unique_values = np.unique(mask)

        # Sort unique_values so mapping is consistent
        value_to_class = {val: idx for idx, val in enumerate(sorted(unique_values))}

        # Apply mapping
        mapped_mask = np.zeros_like(mask, dtype=np.int64)
        for value, class_idx in value_to_class.items():
            mapped_mask[mask == value] = class_idx

        return mapped_mask

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        """
        :param index: Index of image
        :return:
            image: 3D tensor, normalised to [0, 1]
            mask: 2D tensor with class indices
            filename: string with filename
        """
        # Load image (case_*.png)
        filename = self.image_files[index]
        img_path = self.image_dir / filename
        image = np.array(Image.open(img_path))

        # Load corresponding mask (seg_*.png)
        # Replace "case" with "seg" to get mask filename
        mask_filename = filename.replace("case", "seg")
        mask_path = self.mask_dir / mask_filename
        mask = np.array(Image.open(mask_path))

        image = self._normalise_image(image)
        mask = self._map_mask_to_classes(mask)

        # Convert to tensors
        image = torch.from_numpy(image).unsqueeze(0).float()
        mask = torch.from_numpy(mask).long()

        # Apply transformations
        if self.transform:
            image, mask = self.transform(image, mask)

        return image, mask, filename


def create_data_loaders(data_root, batch_size=8, num_workers=2, num_classes=4):
    """Create data loaders for train, validation, and test sets

    :param data_root: Root directory of OASIS dataset
    :param batch_size: Batch size for data loaders
    :param num_workers: Number of workers
    :param num_classes: Number of segmentation classes (default: 4)
    :return: train_loader, val_loader, test_loader, num_classes
    """
    data_root = Path(data_root)

    # Define dataset paths
    train_image_dir = data_root / "keras_png_slices_train"
    train_mask_dir = data_root / "keras_png_slices_seg_train"

    val_image_dir = data_root / "keras_png_slices_validate"
    val_mask_dir = data_root / "keras_png_slices_seg_validate"

    test_image_dir = data_root / "keras_png_slices_test"
    test_mask_dir = data_root / "keras_png_slices_seg_test"

    # Create datasets
    print("Loading training dataset")
    train_dataset = OASISDataset(train_image_dir, train_mask_dir, num_classes=num_classes)

    print("Loading validation dataset")
    val_dataset = OASISDataset(val_image_dir, val_mask_dir, num_classes=num_classes)

    print("Loading test dataset")
    test_dataset = OASISDataset(test_image_dir, test_mask_dir, num_classes=num_classes)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    print(f"\n==================")
    print(f"Dataset Statistics")
    print(f"==================")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Segmentation classes: {num_classes}")
    print(f"Batch size: {batch_size}")
    print(f"==================\n")

    return train_loader, val_loader, test_loader, num_classes
