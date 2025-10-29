from typing import Tuple, List, Dict, Callable, Optional, Union
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ------------------------------
# File enumeration / key helpers
# ------------------------------
def list_images(p: Path, recursive: bool = True) -> List[Path]:
    """
    List PNG image files.

    Args:
        p (Path): Root directory to search.
        recursive (bool): Search subdirectories. Defaults to True.

    Returns:
        List[Path]: Sorted list of PNG file paths.
    """
    exts = {".png"}
    files = p.rglob("*") if recursive else p.glob("*")
    return [f for f in sorted(files) if f.is_file() and f.suffix.lower() in exts]


def as_list(x: Union[str, List[str], None]) -> List[str]:
    """
    Normalize inputs into a list of strings.

    Args:
        x (Union[str, List[str], None]): Input.

    Returns:
        List[str]: A list of non-empty strings.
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
    Build a matching key from filename by stripping configured prefixes/suffixes.

    Args:
        path (Path): File path.
        strip_suffixes (List[str]): Suffix tokens to remove from stem end.
        strip_prefixes (List[str]): Prefix tokens to remove from stem start.
        to_lower (bool): Lowercase result.

    Returns:
        str: Normalized key for pairing.
    """
    stem = path.stem  # filename without extension
    for tok in strip_prefixes:
        if stem.startswith(tok):
            stem = stem[len(tok):]
    for tok in strip_suffixes:
        if stem.endswith(tok):
            stem = stem[: -len(tok)]
    return stem.lower() if to_lower else stem


class OASIS2DSegDataset(Dataset):
    """
    2D OASIS-style segmentation dataset with pairing and label remapping.
    - Grayscale image/mask reading and resizing
    - Filename-based pairing with prefix/suffix stripping
    - Legacy raw->raw class_map, and dense raw->index mapping
    - Optional ignore_index for unknown raw values
    
    The development of pairing and label remapping is assisted by AI
    AI Used: Chatgpt v5.0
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
        """
        Initialize the dataset.
        """
        match_cfg = match_cfg or {}

        # Pairing rules
        recursive = bool(match_cfg.get("recursive", True))
        image_strip = as_list(match_cfg.get("image_strip", ""))
        mask_strip = as_list(match_cfg.get("mask_strip", ""))
        image_prefix_strip = as_list(match_cfg.get("image_prefix_strip", ""))
        mask_prefix_strip = as_list(match_cfg.get("mask_prefix_strip", ""))
        to_lower = bool(match_cfg.get("to_lower", True))

        # Enumerate files (PNG only)
        imgs = list_images(Path(images_dir), recursive)
        msks = list_images(Path(masks_dir), recursive)
        if len(imgs) == 0:
            raise FileNotFoundError(f"Image not found in {images_dir}")
        if len(msks) == 0:
            raise FileNotFoundError(f"Mask not found in {masks_dir}")

        # Build name->path dicts
        name2img: Dict[str, Path] = {}
        for f in imgs:
            k = key_from_path(f, image_strip, image_prefix_strip, to_lower)
            name2img[k] = f

        name2msk: Dict[str, Path] = {}
        for f in msks:
            k = key_from_path(f, mask_strip, mask_prefix_strip, to_lower)
            name2msk[k] = f

        # Pair by intersection
        common = sorted(set(name2img) & set(name2msk))
        if len(common) == 0:
            # Fallback: try common mask prefix/suffix if not provided
            auto_prefixes = ["seg_"] if len(mask_prefix_strip) == 0 else []
            auto_suffixes = ["_mask", "_seg"] if len(mask_strip) == 0 else []
            if auto_prefixes or auto_suffixes:
                name2msk_auto: Dict[str, Path] = {}
                for f in msks:
                    k = key_from_path(f, auto_suffixes + mask_strip, auto_prefixes + mask_prefix_strip, to_lower)
                    name2msk_auto[k] = f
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
                "Please configure pairing rules in config.data.match.*"
            )

        # Save paired paths and basic settings
        self.images = [name2img[k] for k in common]
        self.masks = [name2msk[k] for k in common]
        self.H, self.W = image_size
        self.normalize = normalize
        self.class_map = class_map
        self.transforms = transforms

        # Label mapping state
        self.expected_num_classes = int(expected_num_classes) if expected_num_classes is not None else None
        self.label_values: Optional[List[int]] = None            # raw pixel values observed/used
        self.value2index: Optional[Dict[int, int]] = None        # raw -> dense index 0..K-1
        self.ignore_index = int(ignore_index) if ignore_index is not None else None  # e.g., 255

        # Decide mapping: explicit / auto / none
        if label_values is not None:
            uniq = sorted(int(v) for v in label_values)
            self.label_values = uniq
            self.value2index = {v: i for i, v in enumerate(uniq)}
        elif auto_remap_labels:
            # Auto-collect unique raw values from first few masks
            sample_n = min(64, len(self.masks))
            uniq_set = set()
            for p in self.masks[:sample_n]:
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                uniq_set.update(np.unique(m).tolist())
            uniq = sorted(int(v) for v in uniq_set)
            if self.expected_num_classes is not None and len(uniq) > self.expected_num_classes:
                raise AssertionError(
                    f"[label-remap] unique mask values={len(uniq)} exceed model num_classes={self.expected_num_classes}. "
                    "Please set config.data.label_values explicitly (e.g. [0,63,126,189])."
                )
            self.label_values = uniq
            self.value2index = {v: i for i, v in enumerate(uniq)}
        else:
            # Assume already 0..C-1
            self.label_values = None
            self.value2index = None

    def __len__(self) -> int:
        """Dataset length (number of paired samples)."""
        return len(self.images)

    def read_image(self, path: Path) -> np.ndarray:
        """
        Read a grayscale image and resize with bilinear interpolation.

        Args:
            path (Path): Image path.

        Returns:
            np.ndarray: Resized grayscale image [H, W].
        """
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return img

    def read_mask(self, path: Path) -> np.ndarray:
        """
        Read a grayscale mask, resize with nearest-neighbor, and apply remapping.

        Args:
            path (Path): Mask file path.

        Returns:
            np.ndarray: Integer mask [H, W] with class indices (and possibly ignore_index).
        """
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        mask = cv2.resize(mask, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
        mask = mask.astype(np.int64)

        # Legacy raw->raw remap
        if self.class_map is not None:
            remapped = np.zeros_like(mask, dtype=np.int64)
            for k, v in self.class_map.items():
                remapped[mask == k] = v
            mask = remapped

        # Dense raw->index mapping; unknown raw -> ignore_index (or -> 0 if not set)
        if self.value2index is not None:
            fill_val = self.ignore_index if self.ignore_index is not None else 0
            out = np.full_like(mask, fill_value=fill_val, dtype=np.int64)
            for raw_val, idx in self.value2index.items():
                out[mask == raw_val] = idx
            mask = out

        return mask

    def img_norm(self, img_f32: np.ndarray) -> np.ndarray:
        """
        Apply normalization to image.

        Args:
            img_f32 (np.ndarray): float32 image [H, W].

        Returns:
            np.ndarray: Normalized image [H, W].
        """
        if self.normalize == "zscore":
            m, s = img_f32.mean(), img_f32.std() + 1e-6
            return (img_f32 - m) / s
        elif self.normalize == "minmax":
            mn, mx = img_f32.min(), img_f32.max()
            if mx > mn:
                return (img_f32 - mn) / (mx - mn)
            return img_f32
        else:
            return img_f32

    def __getitem__(self, idx: int):
        """
        Get a sample (image, mask) as torch tensors.

        Args:
            idx (int): Sample index.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - image: Float tensor [1, H, W]
                - mask : Long tensor  [H, W] with class indices (and possibly ignore_index)
        """
        img = self.read_image(self.images[idx])
        mask = self.read_mask(self.masks[idx])

        # Synchronized transforms (if any)
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        # Normalize image and add channel dim
        img = self.img_norm(img.astype(np.float32))
        img = np.expand_dims(img, 0)  # [1, H, W]

        # Boundary check (allow ignore_index if set)
        if self.expected_num_classes is not None:
            allowed = set(range(self.expected_num_classes))
            if self.ignore_index is not None:
                allowed.add(self.ignore_index)
            vals = set(np.unique(mask).tolist()) if mask.size else set()
            bad = [v for v in vals if v not in allowed]
            if bad:
                raise AssertionError(
                    f"[dataset] mask contains invalid labels: {sorted(bad)}; "
                    f"allowed: 0..{self.expected_num_classes-1}"
                    + (f" plus ignore_index={self.ignore_index}" if self.ignore_index is not None else "")
                    + ". Check data.label_values / data.auto_remap_labels / ignore_index."
                )

        return torch.from_numpy(img), torch.from_numpy(mask)


# Data loader
def parse_image_size(v) -> Tuple[int, int]:
    """
    Parse image_size config into (H, W).

    Args:
        v: Either an int (H=W=v) or a sequence [H, W].

    Returns:
        Tuple[int, int]: Parsed (H, W).
    """
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return int(v[0]), int(v[1])
    if isinstance(v, int):
        return v, v
    raise ValueError("data.image_size must be int or a 2-element list/tuple [H, W]")


def seed_worker(worker_id: int) -> None:
    """
    Set numpy RNG seed for each DataLoader worker.

    Args:
        worker_id (int): Worker index provided by DataLoader.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)


def build_dataloaders(cfg: Dict) -> Dict[str, DataLoader]:
    """
    Build PyTorch DataLoaders for train/val/test splits.
    Locks label mapping to TRAIN and reuses it for VAL/TEST (scheme A).
    """
    data = cfg.get("data", {})
    root = Path(data.get("root", "."))

    H, W = parse_image_size(data.get("image_size", 256))
    norm = data.get("normalize", "none")
    match_cfg = data.get("match", {})
    label_values_cfg = data.get("label_values", None)
    auto_remap_cfg = bool(data.get("auto_remap_labels", True))
    ignore_index = data.get("ignore_index", None)

    # Expected number of classes (for range assertion)
    expected_num_classes = None
    if "model" in cfg and "num_classes" in cfg["model"]:
        expected_num_classes = int(cfg["model"]["num_classes"])

    # Build TRAIN first to lock mapping (if user didn't provide it)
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
        label_values=label_values_cfg,        # use explicit if provided
        auto_remap_labels=auto_remap_cfg,     # else auto-collect from TRAIN
        ignore_index=ignore_index,
    )

    locked_label_values = train_ds.label_values if label_values_cfg is None else label_values_cfg

    # Factory for VAL/TEST using locked mapping (disable auto-remap)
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
            label_values=locked_label_values,  # reuse TRAIN mapping
            auto_remap_labels=False,           # avoid per-split drift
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


if __name__ == "__main__":
    """
    Self-check: build a tiny synthetic PNG dataset and verify pairing, mapping, shapes, and normalization.
    The development of this self check is assisted by AI.
    Tools: Chatgpt v5.0
    
    Steps:
      1) Create a temp dataset: train/val/test with 3 PNG image/mask pairs each.
      2) Inject an unknown raw label (200) into one *val* mask to test unknown handling.
      3) Build loaders via build_dataloaders(cfg) (scheme A: train locks mapping, reused by val/test).
      4) Print split stats, pairing sample, one batch shapes + normalization stats.
      5) Show how the unknown label is handled; print per-split mapping to ensure consistency.
    """
    import tempfile
    import shutil
    from typing import List

    def _make_dummy_png(path: Path, value: int, H: int, W: int) -> None:
        """
        Create a single-channel PNG with all pixels = `value`.
        """
        arr = np.full((H, W), value, dtype=np.uint8)
        cv2.imwrite(str(path), arr)

    def _create_toy_dataset(root: Path, H: int, W: int, pixels: List[int]) -> None:
        """
        Create train/val/test folders with 3 pairs each using `pixels` for masks.
        """
        for split in ["images/train", "masks/train", "images/val", "masks/val", "images/test", "masks/test"]:
            (root / split).mkdir(parents=True, exist_ok=True)
        for split in ["train", "val", "test"]:
            for i, v in enumerate(pixels):
                img_p = root / "images" / split / f"case_{i:03d}.png"
                msk_p = root / "masks" / split / f"seg_case_{i:03d}_mask.png"  # seg_ + _mask for pairing test
                _make_dummy_png(img_p, 128, H, W)   # images: mid-gray
                _make_dummy_png(msk_p, v,   H, W)   # masks: constant value per sample

    def _inject_unknown_val_mask(root: Path, H: int, W: int, case: str = "case_001", unknown: int = 200) -> Path:
        """
        Overwrite one VAL mask with an unknown raw value (e.g., 200) to test unknown handling.
        """
        target = root / "masks" / "val" / f"seg_{case}_mask.png"
        arr = np.full((H, W), unknown, dtype=np.uint8)
        cv2.imwrite(str(target), arr)
        return target

    def _print_split_batches(loaders: Dict[str, DataLoader]) -> None:
        """
        Print number of batches per split.
        """
        print("\n=== Building loaders ===")
        for split, loader in loaders.items():
            print(f"split={split}: batches={len(loader)}")

    def _show_pairing_and_labels(ds: "OASIS2DSegDataset") -> None:
        """
        Show pairing sanity and the collected/locked label_values.
        """
        print("\n=== Dataset pairing check (train) ===")
        print("num_pairs:", len(ds))
        print("first pair:", ds.images[0].name, "|", ds.masks[0].name)
        print("label_values (locked from TRAIN):", ds.label_values)

    def _show_one_batch(loader: DataLoader) -> None:
        """
        Fetch one batch and print basic stats.
        """
        print("\n=== One training batch ===")
        xb, yb = next(iter(loader))
        print("image batch shape:", tuple(xb.shape))  # [B, 1, H, W]
        print("mask  batch shape:", tuple(yb.shape))  # [B, H, W]
        print("mask min/max:", int(yb.min()), int(yb.max()))
        print("image mean/std:", float(xb.mean()), float(xb.std()))

    def _demo_unknown_behavior(ds_val: "OASIS2DSegDataset", name_sub: str = "case_001") -> None:
        """
        Find the modified val sample by name and show how unknown was mapped.
        """
        idx_list = [i for i, p in enumerate(ds_val.masks) if name_sub in p.name]
        if not idx_list:
            print("\n(No unknown sample found by name, did you change the filename?)")
            return
        idx = idx_list[0]
        _, y = ds_val[idx]
        print("\n=== Unknown label demo (val) ===")
        print(f"sample index: {idx}  |  mask min/max: {int(y.min())} {int(y.max())}")
        print("NOTE: with ignore_index set, unknown raw values become that index (e.g., 255) and should be ignored in loss.")

    def _print_mapping_consistency(loaders: Dict[str, DataLoader]) -> None:
        """
        Print per-split value2index to confirm locked consistency across splits.
        """
        print("\n=== Mapping consistency check ===")
        for split, loader in loaders.items():
            ds = loader.dataset  # type: ignore
            print(f"{split:>5} value2index:", ds.value2index)

    def _collect_classes(ds: "OASIS2DSegDataset") -> List[int]:
        """Collect all class indices that appear across the dataset."""
        vals = set()
        for i in range(len(ds)):
            _, y = ds[i]
            vals.update(np.unique(y.numpy()).tolist())
        return sorted(vals)

    # main flow
    tmpdir = tempfile.mkdtemp(prefix="seg2d_")
    try:
        root = Path(tmpdir)
        H, W = 64, 64
        pixels = [0, 63, 126]  # raw mask pixel values to simulate 3 classes

        # 1) build toy dataset
        _create_toy_dataset(root, H, W, pixels)

        # 2) inject an unknown raw value into one VAL mask
        _ = _inject_unknown_val_mask(root, H, W, case="case_001", unknown=200)

        # 3) config (scheme A + ignore_index)
        cfg = {
            "data": {
                "root": str(root),
                "train_images": "images/train",
                "train_masks":  "masks/train",
                "val_images":   "images/val",
                "val_masks":    "masks/val",
                "test_images":  "images/test",
                "test_masks":   "masks/test",
                "image_size": [H, W],
                "normalize": "zscore",
                "match": {
                    "recursive": True,
                    "image_prefix_strip": [],
                    "mask_prefix_strip": ["seg_"],
                    "image_strip": [],
                    "mask_strip": ["_mask", "_seg"],
                    "to_lower": True
                },
                "auto_remap_labels": True,  # or set "label_values": [0, 63, 126]
                "ignore_index": 255,        # unknown raw values -> 255 (to be ignored by loss)
            },
            "model": {"num_classes": 3},
            "train": {"batch_size": 2, "num_workers": 0}
        }

        # 4) build loaders + basic split stats
        loaders = build_dataloaders(cfg)
        _print_split_batches(loaders)

        # 5) pairing sanity + label values (locked from TRAIN)
        ds_train = loaders["train"].dataset  # type: ignore
        _show_pairing_and_labels(ds_train)

        # 6) one batch inspection
        _show_one_batch(loaders["train"])

        # 7) demonstrate how the unknown val=200 behaves under current mapping
        ds_val = loaders["val"].dataset  # type: ignore
        _demo_unknown_behavior(ds_val, "case_001")

        # 8) mapping consistency across splits (should be identical)
        _print_mapping_consistency(loaders)

        # 9) classes actually present per split
        print("\n=== Classes actually present per split ===")
        for split, loader in loaders.items():
            print(f"{split:>5} classes:", _collect_classes(loader.dataset))  # type: ignore

        print("\nSelf-check complete.\n")

    finally:
        # Comment this out if you want to inspect the temporary dataset on disk.
        shutil.rmtree(tmpdir)
