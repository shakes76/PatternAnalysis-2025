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
        image = Image.open(img_path).convert('RGB')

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
