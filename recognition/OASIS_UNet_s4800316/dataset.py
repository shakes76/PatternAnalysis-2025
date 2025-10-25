import os
import glob
import re
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


IMG_SIZE: Tuple[int, int] = (128, 128)


class OASISDataset(Dataset):
    def __init__(self, image_dir: str, mask_dir: str, transform=None) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # Find all candidate files
        image_paths = glob.glob(os.path.join(image_dir, "case_*.png"))
        mask_paths = glob.glob(os.path.join(mask_dir, "seg_*.png"))

        id_pattern = re.compile(r"(\d+_slice_\d+)")

        def extract_id(path: str) -> str | None:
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
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        img_path, msk_path = self.pairs[idx]

        # Load grayscale
        img = Image.open(img_path).convert("L")
        msk = Image.open(msk_path).convert("L")

        # Resize
        img = TF.resize(img, IMG_SIZE, interpolation=InterpolationMode.BILINEAR)
        msk = TF.resize(msk, IMG_SIZE, interpolation=InterpolationMode.NEAREST)

        # To tensors in [0,1]
        img_t = TF.to_tensor(img).float()  # (1,H,W) in [0,1]
        msk_t = TF.to_tensor(msk).float()  # (1,H,W) in [0,1]

        # Binarize mask
        msk_t = (msk_t > 0.5).float()

        return img_t, msk_t