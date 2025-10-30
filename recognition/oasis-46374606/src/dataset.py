from typing import Tuple, List, Dict, Callable, Optional, Union
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def list_images(p: Path, recursive: bool = True) -> List[Path]:
    """
    Return all image files under `p` (png/jpg/tif/bmp...).
    """
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    files = p.rglob("*") if recursive else p.glob("*")
    return [f for f in sorted(files) if f.is_file() and f.suffix.lower() in exts]


def as_list(x: Union[str, List[str], None]) -> List[str]:
    """
    Normalize input to a list of strings.
    """
    if x is None:
        return []
    if isinstance(x, str):
        return [x] if x else []
    return [s for s in x if s]


def key_from_path(
    path: Path,
    strip_suffixes: List[str],
    strip_prefixes: List[str],
    to_lower: bool = True
) -> str:
    """
    Create a pairing key from filename:
    - remove configured prefixes/suffixes from stem
    - optional lowercase
    """
    stem = path.stem
    for tok in strip_prefixes:
        if stem.startswith(tok):
            stem = stem[len(tok):]
    for tok in strip_suffixes:
        if stem.endswith(tok):
            stem = stem[: -len(tok)]
    return stem.lower() if to_lower else stem


def parse_image_size(v) -> Tuple[int, int]:
    """
    Parse image_size to (H, W). Accept int or [H, W].
    """
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return int(v[0]), int(v[1])
    if isinstance(v, int):
        return v, v
    raise ValueError("data.image_size must be int or [H, W]")


class OASIS2DSegDataset(Dataset):
    """
    2D OASIS-style dataset:
      - grayscale image & mask reader with resizing
      - flexible filename pairing (strip prefixes/suffixes)
      - label remap: raw values -> dense indices 0..K-1
      - optional ignore_index for unknown raw values
    """

    def __init__(
        self,
        images_dir: Path,
        masks_dir: Path,
        image_size: Tuple[int, int] = (256, 256),
        normalize: str = "none",
        class_map: Optional[Dict[int, int]] = None,
        transforms: Optional[Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
        match_cfg: Optional[Dict] = None,
        expected_num_classes: Optional[int] = None,
        label_values: Optional[List[int]] = None,
        auto_remap_labels: bool = True,
        ignore_index: Optional[int] = None,
    ):
        match_cfg = match_cfg or {}

        # Pairing config
        recursive = bool(match_cfg.get("recursive", True))
        image_strip = as_list(match_cfg.get("image_strip", ""))
        mask_strip = as_list(match_cfg.get("mask_strip", ""))
        image_prefix_strip = as_list(match_cfg.get("image_prefix_strip", ""))
        mask_prefix_strip = as_list(match_cfg.get("mask_prefix_strip", ""))
        to_lower = bool(match_cfg.get("to_lower", True))

        # Enumerate files
        imgs = list_images(Path(images_dir), recursive)
        msks = list_images(Path(masks_dir), recursive)
        if len(imgs) == 0:
            raise FileNotFoundError(f"Image not found in {images_dir}")
        if len(msks) == 0:
            raise FileNotFoundError(f"Mask not found in {masks_dir}")

        # Build pairing key dicts
        name2img: Dict[str, Path] = {key_from_path(f, image_strip, image_prefix_strip, to_lower): f for f in imgs}
        name2msk: Dict[str, Path] = {key_from_path(f, mask_strip, mask_prefix_strip, to_lower): f for f in msks}

        # Intersect; try auto fallback if nothing matched
        common = sorted(set(name2img) & set(name2msk))
        if len(common) == 0:
            auto_prefixes = ["seg_"] if len(mask_prefix_strip) == 0 else []
            auto_suffixes = ["_mask", "_seg"] if len(mask_strip) == 0 else []
            if auto_prefixes or auto_suffixes:
                name2msk_auto = {key_from_path(f, auto_suffixes + mask_strip, auto_prefixes + mask_prefix_strip, to_lower): f for f in msks}
                common = sorted(set(name2img) & set(name2msk_auto))
                if len(common) > 0:
                    name2msk = name2msk_auto

        if len(common) == 0:
            ex_imgs = [p.stem for p in imgs[:5]]
            ex_msks = [p.stem for p in msks[:5]]
            raise AssertionError(
                "No pairable image/mask names found.\n"
                f"Images (examples): {ex_imgs}\n"
                f"Masks  (examples): {ex_msks}\n"
                "Please adjust config.data.match.* (prefix/suffix stripping)."
            )

        # Save pairs & settings
        self.images = [name2img[k] for k in common]
        self.masks = [name2msk[k] for k in common]
        self.H, self.W = image_size
        self.normalize = normalize
        self.class_map = class_map
        self.transforms = transforms

        # Label mapping state
        self.expected_num_classes = int(expected_num_classes) if expected_num_classes is not None else None
        self.label_values: Optional[List[int]] = None
        self.value2index: Optional[Dict[int, int]] = None
        self.ignore_index = int(ignore_index) if ignore_index is not None else None

        # Decide mapping: explicit / auto / none
        if label_values is not None:
            uniq = sorted(int(v) for v in label_values)
            self.label_values = uniq
            self.value2index = {v: i for i, v in enumerate(uniq)}
        elif auto_remap_labels:
            uniq_set = set()
            for p in self.masks:
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    uniq_set.update(np.unique(m).tolist())
            uniq = sorted(int(v) for v in uniq_set)
            if self.expected_num_classes is not None and len(uniq) > self.expected_num_classes:
                raise AssertionError(
                    f"[label-remap] unique raw labels={len(uniq)} exceed num_classes={self.expected_num_classes}. "
                    "Provide data.label_values (e.g. [0,63,126,189])."
                )
            self.label_values = uniq
            self.value2index = {v: i for i, v in enumerate(uniq)}
        else:
            # Assume masks are already dense indices 0..C-1
            self.label_values = None
            self.value2index = None

    def __len__(self) -> int:
        return len(self.images)


    def read_image(self, path: Path) -> np.ndarray:
        """
        Read grayscale image -> resize (bilinear). Return [H, W] uint8.
        """
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        return cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    def read_mask(self, path: Path) -> np.ndarray:
        """
        Read grayscale mask -> resize (nearest) -> apply mapping if configured.
        Return int array [H, W] with dense indices (and ignore_index if set).
        """
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        mask = cv2.resize(mask, (self.W, self.H), interpolation=cv2.INTER_NEAREST).astype(np.int64)

        # Optional raw->raw remap
        if self.class_map is not None:
            out = np.zeros_like(mask, dtype=np.int64)
            for raw, newv in self.class_map.items():
                out[mask == raw] = newv
            mask = out

        # Dense mapping raw->index, unknown -> ignore_index (or 0)
        if self.value2index is not None:
            fill = self.ignore_index if self.ignore_index is not None else 0
            out = np.full_like(mask, fill_value=fill, dtype=np.int64)
            for raw, idx in self.value2index.items():
                out[mask == raw] = idx
            mask = out

        return mask


    def img_norm(self, img_f32: np.ndarray) -> np.ndarray:
        """
        Apply normalization to image (float32, per-image).
        """
        if self.normalize == "zscore":
            m, s = img_f32.mean(), img_f32.std() + 1e-6
            return (img_f32 - m) / s
        if self.normalize == "minmax":
            mn, mx = img_f32.min(), img_f32.max()
            return (img_f32 - mn) / (mx - mn) if mx > mn else img_f32
        return img_f32


    def __getitem__(self, idx: int):
        """
        Return:
          - image: FloatTensor [1, H, W]
          - mask :  LongTensor [H, W]
        """
        img = self.read_image(self.images[idx])
        mask = self.read_mask(self.masks[idx])

        # Optional paired transforms
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        # Normalize & add channel
        img = self.img_norm(img.astype(np.float32))
        img = np.expand_dims(img, 0)

        # Safety: label range check
        if self.expected_num_classes is not None:
            allowed = set(range(self.expected_num_classes))
            if self.ignore_index is not None:
                allowed.add(self.ignore_index)
            bad = [v for v in np.unique(mask).tolist() if v not in allowed]
            if bad:
                raise AssertionError(
                    f"[dataset] invalid labels: {sorted(bad)}; "
                    f"allowed: 0..{self.expected_num_classes-1}"
                    + (f" + ignore_index={self.ignore_index}" if self.ignore_index is not None else "")
                )

        return torch.from_numpy(img), torch.from_numpy(mask)


# Data Loader
def seed_worker(worker_id: int) -> None:
    """
    Make numpy RNG per-worker deterministic.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def build_dataloaders(cfg: Dict) -> Dict[str, DataLoader]:
    """
    Build train/val/test loaders.
    - Train split locks label mapping (value2index), which is reused by val/test.
    """
    data = cfg.get("data", {})
    root = Path(data.get("root", "."))

    H, W = parse_image_size(data.get("image_size", 256))
    norm = data.get("normalize", "none")
    match_cfg = data.get("match", {})
    label_values_cfg = data.get("label_values", None)
    auto_remap_cfg = bool(data.get("auto_remap_labels", True))
    ignore_index = data.get("ignore_index", None)

    # For range assertions
    expected_num_classes = None
    if "model" in cfg and "num_classes" in cfg["model"]:
        expected_num_classes = int(cfg["model"]["num_classes"])

    # Train first (locks mapping)
    train_images_dir = root / data["train_images"]
    train_masks_dir = root / data["train_masks"]
    assert train_images_dir.is_dir() and train_masks_dir.is_dir(), f"Path not found: {train_images_dir} or {train_masks_dir}"

    train_ds = OASIS2DSegDataset(
        images_dir=train_images_dir,
        masks_dir=train_masks_dir,
        image_size=(H, W),
        normalize=norm,
        class_map=data.get("class_map", None),
        transforms=None,
        match_cfg=match_cfg,
        expected_num_classes=expected_num_classes,
        label_values=label_values_cfg,
        auto_remap_labels=auto_remap_cfg,
        ignore_index=ignore_index,
    )
    locked_label_values = train_ds.label_values if label_values_cfg is None else label_values_cfg

    # Factory for val/test (reuse mapping)
    def make(images_key: str, masks_key: str, shuffle: bool) -> DataLoader:
        images_dir = root / data[images_key]
        masks_dir = root / data[masks_key]
        assert images_dir.is_dir() and masks_dir.is_dir(), f"Path not found: {images_dir} or {masks_dir}"
        ds = OASIS2DSegDataset(
            images_dir=images_dir,
            masks_dir=masks_dir,
            image_size=(H, W),
            normalize=norm,
            class_map=data.get("class_map", None),
            transforms=None,
            match_cfg=match_cfg,
            expected_num_classes=expected_num_classes,
            label_values=locked_label_values,      # reuse TRAIN mapping
            auto_remap_labels=False,               # no drift across splits
            ignore_index=ignore_index,
        )
        return DataLoader(
            ds,
            batch_size=cfg.get("train", {}).get("batch_size", 4),
            shuffle=shuffle,
            num_workers=cfg.get("train", {}).get("num_workers", 4),
            pin_memory=True,
            worker_init_fn=seed_worker,
        )

    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds,
            batch_size=cfg.get("train", {}).get("batch_size", 4),
            shuffle=True,
            num_workers=cfg.get("train", {}).get("num_workers", 4),
            pin_memory=True,
            worker_init_fn=seed_worker,
        ),
        "val": make("val_images", "val_masks", shuffle=False),
    }
    if data.get("test_images") and data.get("test_masks"):
        loaders["test"] = make("test_images", "test_masks", shuffle=False)
    return loaders
