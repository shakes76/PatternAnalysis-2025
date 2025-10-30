import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import cv2
import numpy as np


class AlzheimerDataset(Dataset):
    """Image folder dataset for AD vs NC classification.

    Expects a directory structure: root_dir/{train|test}/{AD|NC}/*.jpeg.
    Applies optional transforms and returns (image_tensor, label_index).
    """
    def __init__(self, root_dir, split='train', transform=None):
        """Construct the dataset.

        Args:
            root_dir (str): Root path containing 'train' and 'test' folders.
            split (str): Which split to load, either 'train' or 'test'.
            transform (callable|None): Optional torchvision transform pipeline.
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])

        self.classes = ['AD', 'NC'] 
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples = []
        self._load_data()

    def _load_data(self):
        """Populate the internal list of (filepath, label) pairs."""
        split_dir = os.path.join(self.root_dir, self.split)

        for class_name in self.classes:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.exists(class_dir):
                continue

            for filename in os.listdir(class_dir):
                if filename.endswith('.jpeg') or filename.endswith('.jpg'):
                    filepath = os.path.join(class_dir, filename)
                    label = self.class_to_idx[class_name]
                    self.samples.append((filepath, label))

    def __len__(self):
        """Dataset size.

        Returns:
            int: Number of samples.
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """Get a single sample.

        Args:
            idx (int): Index of the sample.

        Returns:
            Tuple[torch.Tensor, int]: Image tensor and integer class label.
        """
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback to a blank image if loading fails
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_loaders(data_dir, batch_size=32, num_workers=8):
    """Create train and test data loaders with default transforms.

    Args:
        data_dir (str): Path to the dataset root directory.
        batch_size (int): Batch size for loaders.
        num_workers (int): Number of subprocesses for data loading.

    Returns:
        Tuple[DataLoader, DataLoader]: Train and test loaders.
    """
    train_dataset = AlzheimerDataset(data_dir, split='train')
    test_dataset = AlzheimerDataset(data_dir, split='test')

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, test_loader

class ADNIDataset(Dataset):
    """Dataset for ADNI-style directory layout with percentile clipping and recursive scan.

    Layout supported:
    - root/AD_NC/{split}/.../*.jpg|jpeg|png
    - root/{split}/.../*.jpg|jpeg|png

    Label mapping (case-insensitive, based on parent folder name):
    - 'ad' -> 1, 'nc' or 'cn' -> 0
    """
    def __init__(self, root_dir: str, split: str = 'train', transform=None, rgb: bool = True):
        super().__init__()
        base = os.path.join(root_dir, 'AD_NC') if os.path.isdir(os.path.join(root_dir, 'AD_NC')) else root_dir
        self.split_dir = os.path.join(base, split)
        self.transform = transform
        self.rgb = rgb

        # Build sample list by recursive walk, label inferred from immediate parent folder
        self.samples = []
        for dirpath, _, filenames in os.walk(self.split_dir):
            for fname in filenames:
                if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                fpath = os.path.join(dirpath, fname)
                parent = os.path.basename(os.path.dirname(fpath)).lower()
                if parent == 'ad':
                    label = 1
                elif parent in ('nc', 'cn'):
                    label = 0
                else:
                    continue
                self.samples.append((fpath, label))

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _percentile_clip_and_normalize(gray: np.ndarray) -> np.ndarray:
        # Clip to 1–99 percentiles, then min-max normalize to 0–255 uint8
        p1, p99 = np.percentile(gray, (1, 99))
        clipped = np.clip(gray, p1, p99)
        denom = (clipped.max() - clipped.min()) + 1e-8
        norm = (clipped - clipped.min()) / denom
        return (norm * 255.0).astype(np.uint8)

    def __getitem__(self, index: int):
        img_path, label = self.samples[index]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback to a blank image if loading fails
            img = np.zeros((224, 224), dtype=np.uint8)

        img = self._percentile_clip_and_normalize(img)

        if self.rgb:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        pil_img = Image.fromarray(img)

        if self.transform is not None:
            pil_img = self.transform(pil_img)

        return pil_img, label

def get_dataloaders(root_dir: str, batch_size: int = 32, num_workers: int = 4, val_split: float = 0.2):
    """Build train, validation, and test loaders matching the requested preprocessing.

    - Percentile clipping + per-image normalization inside dataset
    - Force 3-channel via transforms.Grayscale(3)
    - Train aug: lighter geometric/color jitter; Gaussian blur
    - Normalize to mean/std 0.5 for ConvNeXt compatibility
    - Eval: Resize + CenterCrop(224)
    """
    train_tfms = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7),
        transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.15, saturation=0.05, hue=0.02),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    eval_tfms = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_full_aug = ADNIDataset(root_dir, split='train', transform=train_tfms, rgb=True)
    train_full_eval = ADNIDataset(root_dir, split='train', transform=eval_tfms, rgb=True)
    test_set = ADNIDataset(root_dir, split='test', transform=eval_tfms, rgb=True)

    n = len(train_full_aug)
    n_val = max(1, int(n * val_split))
    n_train = max(1, n - n_val)
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(n, generator=g).tolist()
    idx_train, idx_val = perm[:n_train], perm[n_train:]

    from torch.utils.data import Subset
    train_set = Subset(train_full_aug, idx_train)
    val_set = Subset(train_full_eval, idx_val)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader