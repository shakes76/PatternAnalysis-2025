import os
import glob
from typing import Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode

IMAGE_DIMENSIONS = (128, 128)

class OasisDataset(Dataset):
    def __init__(self, image_folder: str, mask_folder: str, transform=None):
        self.image_paths = sorted(glob.glob(os.path.join(image_folder, "*.png")))
        self.mask_paths = sorted(glob.glob(os.path.join(mask_folder, "*.png")))
        self.transform = transform

        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError("Number of images and masks must be the same")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # Convert mask to grayscale

        # Resize images and masks to the defined dimensions
        image = F.resize(image, IMAGE_DIMENSIONS, interpolation=InterpolationMode.BILINEAR)
        mask = F.resize(mask, IMAGE_DIMENSIONS, interpolation=InterpolationMode.NEAREST)

        # Convert images and masks to tensors
        image = F.to_tensor(image)
        mask = F.to_tensor(mask)

        # Ensure mask is binary (0 or 1)
        mask = (mask > 0).float()

        if self.transform:
            image = self.transform(image)

        return image, mask
    

def create_dataloaders(batch_size: int = 8) -> Tuple[DataLoader, DataLoader, DataLoader]:
    #TODO: Update base_path to your dataset path in rangpur if needed
    base_path = "C:\\Users\\marcu\\OneDrive\\Desktop\\Courses\\COMP3710\\COMP3710-Report\\keras_png_slices_data"
    train_img_folder = os.path.join(base_path, "keras_png_slices_train")
    train_mask_folder = os.path.join(base_path, "keras_png_slices_seg_train")
    val_img_folder = os.path.join(base_path, "keras_png_slices_validate")
    val_mask_folder = os.path.join(base_path, "keras_png_slices_seg_validate")
    test_img_folder = os.path.join(base_path, "keras_png_slices_test")
    test_mask_folder = os.path.join(base_path, "keras_png_slices_seg_test")

    train_dataset = OasisDataset(train_img_folder, train_mask_folder)
    val_dataset = OasisDataset(val_img_folder, val_mask_folder)
    test_dataset = OasisDataset(test_img_folder, test_mask_folder)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = create_dataloaders(batch_size=4)
    for images, masks in train_loader:
        print(f"Image batch dimensions: {images.shape}")
        print(f"Mask batch dimensions: {masks.shape}")
        break