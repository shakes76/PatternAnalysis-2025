import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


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
    """Dataset for ADNI-style directory layout with optional grayscale handling.

    Expected layout by default: root_dir/AD_NC/{split}/{AD|NC}/*.jpeg
    If the intermediate folder `AD_NC` is absent, falls back to root_dir/{split}/{AD|NC}.
    """
    def __init__(self, root_dir: str, split: str = 'train', transform=None):
        super().__init__()
        base = os.path.join(root_dir, 'AD_NC') if os.path.isdir(os.path.join(root_dir, 'AD_NC')) else root_dir
        self.split_dir = os.path.join(base, split)
        self.transform = transform
        self.class_names = ['AD', 'NC']
        self.label_by_name = {name: idx for idx, name in enumerate(self.class_names)}

        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.1159], std=[0.2199])
            ])

        self.samples = []
        for cname in self.class_names:
            cdir = os.path.join(self.split_dir, cname)
            if not os.path.isdir(cdir):
                continue
            for fname in os.listdir(cdir):
                if fname.lower().endswith(('.jpeg', '.jpg', '.png')):
                    self.samples.append((os.path.join(cdir, fname), self.label_by_name[cname]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, label = self.samples[index]
        try:
            img = Image.open(img_path).convert('L')
        except Exception:
            img = Image.new('L', (224, 224))
        img = self.transform(img) if self.transform is not None else img
        return img, label

def get_dataloaders(root_dir: str, batch_size: int = 32, num_workers: int = 4, val_split: float = 0.2):
    """Build train, validation, and test loaders with augmentations and grayscale stats.

    Applies stronger augmentation to training data and deterministic split for validation.
    """
    train_tfms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.9, 1.1), shear=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.1159], std=[0.2199]),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.1159], std=[0.2199]),
    ])

    train_full_aug = ADNIDataset(root_dir, split='train', transform=train_tfms)
    train_full_eval = ADNIDataset(root_dir, split='train', transform=eval_tfms)
    test_set = ADNIDataset(root_dir, split='test', transform=eval_tfms)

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