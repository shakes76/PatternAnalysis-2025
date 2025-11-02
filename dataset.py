import numpy as np
import nibabel as nib
from tqdm import tqdm
from glob import glob
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
from torchvision import transforms
import random
import argparse
from torch.utils.data import DataLoader

def to_channels(arr: np.ndarray, dtype=np.uint8, num_classes=None) -> np.ndarray:
    if num_classes is None:
        channels = np.unique(arr)
        num_classes = len(channels)
    else:
        channels = range(num_classes)

    res = np.zeros(arr.shape + (num_classes,), dtype=dtype)
    for c in np.unique(arr):
        c_as_int = int(c)
        res[..., c_as_int] = (arr == c_as_int).astype(dtype)
    return res

def load_data_2D(imageNames, normImage=False, categorical=False, dtype=np.float32,
                  getAffines=False, early_stop=False, num_classes = None):
    '''
    Load medical image data from names, cases list provided into a list for each.
    This function pre-allocates 4D arrays for conv2d to avoid excessive memory usage.
    normImage: bool (normalise the image 0.0-1.0)
    early_stop: Stop loading prematurely, leaves arrays mostly empty for quick loading and testing scripts.
    '''
    from scipy.ndimage import zoom
    
    affines = []

    # get fixed size
    num = len(imageNames)
    img = nib.load(imageNames[0])
    first_case = img.get_fdata(caching='unchanged')
    if len(first_case.shape) == 3:
        first_case = first_case[:, :, 0]  # sometimes extra dims, remove
    if categorical:
        first_case = to_channels(first_case, dtype=dtype, num_classes=num_classes)
        rows, cols, channels = first_case.shape
        images = np.zeros((num, rows, cols, channels), dtype=dtype )
    else:
        rows, cols = first_case.shape
        images = np.zeros((num, rows, cols), dtype=dtype)

    for i, inName in enumerate(tqdm(imageNames)):
        niftiImage = nib.load(inName)
        inImage = niftiImage.get_fdata(caching='unchanged') # read disk only
        affine = niftiImage.affine
        if len(inImage.shape) == 3:
            inImage = inImage[:, :, 0] # sometimes extra dims in HipMRI_study data

        # Resize image if dimensions don't match
        if inImage.shape != (rows, cols):
            zoom_factors = (rows / inImage.shape[0], cols / inImage.shape[1])
            inImage = zoom(inImage, zoom_factors, order=1)  # bilinear interpolation

        inImage = inImage.astype(dtype)
        if normImage:
            #~ inImage = inImage / np.linalg.norm ( inImage )
            #~ inImage = 255. * inImage / inImage . max ()
            inImage = (inImage - inImage.mean()) / inImage.std()
        if categorical:
            inImage = to_channels(inImage, dtype=dtype, num_classes=num_classes) # There are 6 classes in the dataset
            images[i, :, :, :] = inImage
        else :
            images[i, :, :] = inImage

        affines.append(affine)
        if i > 20 and early_stop:
            break

    if getAffines:
        return images, affines
    else:
        return images

class DataSegmenter2D(Dataset):
    """Custom PyTorch Dataset for 2D medical image segmentation with NIfTI files."""

    def __init__(self, image_path, mask_path, subset_size=None, start_index=0, augment=False):
        """
        Create a dataset from glob patterns for images and masks.
        
        Parameters:
            image_path: Glob pattern for image files (e.g., 'Data/.../train/*.nii.gz')
            mask_path: Glob pattern for mask files (e.g., 'Data/.../seg_train/*.nii.gz')
            subset_size: Optional limit on number of samples to load
            start_index: Skip samples before this index in sorted file list
            augment: Whether to apply data augmentation during __getitem__
        """
        # Collect and sort file paths
        self.image_paths = sorted(glob(image_path))
        self.mask_paths = sorted(glob(mask_path))
        self.augment = augment

        # Validate matching counts
        num_images, num_masks = len(self.image_paths), len(self.mask_paths)
        if num_images != num_masks:
            print(f"Warning. The number of images ({num_images}) does not equal the number of masks ({num_masks})")

        # Calculate initial dataset size
        self.dataset_size = min(num_images, num_masks)

        # Apply start index filtering
        self._apply_start_index_filter(start_index)
        
        # Apply subset size limiting
        self._apply_subset_size_limit(subset_size)

        # Preload data into memory as tensors
        self._preload_data_to_memory()

    def _apply_start_index_filter(self, start_index):
        """Remove samples before the specified start index."""
        if self.dataset_size <= start_index:
            print(f"Warning: start index ({start_index}) >= the size of the data ({self.dataset_size}). No data will be stored.")
        
        self.image_paths = self.image_paths[start_index:]
        self.mask_paths = self.mask_paths[start_index:]
        self.dataset_size = min(len(self.image_paths), len(self.mask_paths))
        print(f"There are {self.dataset_size} samples beyond the start index")

    def _apply_subset_size_limit(self, subset_size):
        """Limit dataset to a subset if specified."""
        if subset_size is not None and subset_size < self.dataset_size:
            original_size = self.dataset_size
            self.image_paths = self.image_paths[:subset_size]
            self.mask_paths = self.mask_paths[:subset_size]
            self.dataset_size = min(len(self.image_paths), len(self.mask_paths))
            print(f"Using subset of {subset_size} samples (out of {original_size} total)")
        else:
            print(f"Using all {self.dataset_size} samples")

    def _preload_data_to_memory(self):
        """Load all images and masks from disk into memory as PyTorch tensors."""
        # Load normalized images
        image_array = load_data_2D(self.image_paths, normImage=True)
        self.images = torch.from_numpy(image_array)
        
        # Load categorical masks (one-hot encoded with 6 classes)
        mask_array = load_data_2D(self.mask_paths, categorical=True, num_classes=6)
        self.masks = torch.from_numpy(mask_array)
        
        # Transpose masks from [B, H, W, C] to PyTorch format [B, C, H, W]
        self.masks = torch.permute(self.masks, (0, 3, 1, 2))
        
        print("Images shape: ", self.images.shape)
        print("Masks shape: ", self.masks.shape)

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        """Retrieve a single image-mask pair, optionally with augmentation."""
        image, mask = self.images[idx], self.masks[idx]

        # Ensure image has channel dimension
        if image.ndim == 2:
            image = image.unsqueeze(0)

        # Apply augmentations if enabled
        if self.augment:
            image, mask = self._apply_augmentations(image, mask)

        return image, mask

    def _apply_augmentations(self, image, mask):
        """Apply random geometric augmentations to both image and mask."""
        # Horizontal flip with 50% probability
        if random.random() > 0.5:
            image = F.hflip(image)
            mask = F.hflip(mask)

        # Vertical flip with 50% probability
        if random.random() > 0.5:
            image = F.vflip(image)
            mask = F.vflip(mask)

        # Random rotation between -15 and +15 degrees
        rotation_angle = random.uniform(-15, 15)
        image = F.rotate(image, rotation_angle, interpolation=transforms.InterpolationMode.BILINEAR)
        mask = F.rotate(mask, rotation_angle, interpolation=transforms.InterpolationMode.NEAREST)

        return image, mask


def get_image_path_hip_mri(dataset, type):
    """
    Construct glob pattern for HipMRI Study dataset files.
    
    Parameters:
        dataset: Which split to use ('train', 'validate', or 'test')
        type: Either 'image' or 'mask' for respective file types
    
    Returns:
        String glob pattern suitable for DataSegmenter2D initialization
    
    """
    # Define base directory structure
    base_path = "home/groups/comp3710/HipMRI_Study_open/keras_slices_data"
    
    # Build path based on dataset split and type
    split_mapping = {
        'train': 'train',
        'validate': 'validate',
        'test': 'test'
    }
    
    # Default to train if invalid
    split = split_mapping.get(dataset, 'train')
    
    # Construct the appropriate subdirectory
    if type == 'mask':
        subdir = f"keras_slices_seg_{split}"
    else:
        subdir = f"keras_slices_{split}"
    
    # Return full glob pattern
    return f"{base_path}/{subdir}/*.nii.gz"


if __name__ == "__main__":
    # Command-line interface for testing DataSegmenter2D
    parser = argparse.ArgumentParser(description="Quick test / demo for DataSegmenter2D")
    parser.add_argument("--dataset", choices=("train", "validate", "test"), default="train",
                        help="Which HipMRI split to use")
    parser.add_argument("--subset", type=int, default=4, help="How many samples to load (for quick tests)")
    parser.add_argument("--start", type=int, default=0, help="Start index into the sorted file list")
    parser.add_argument("--augment", action="store_true", help="Enable simple augmentations")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for the DataLoader")
    args = parser.parse_args()

    # Get file patterns for selected dataset split
    img_pattern = get_image_path_hip_mri(args.dataset, "image")
    mask_pattern = get_image_path_hip_mri(args.dataset, "mask")

    print("Image pattern:", img_pattern)
    print("Mask pattern:", mask_pattern)

    # Instantiate dataset
    ds = DataSegmenter2D(
        img_pattern, 
        mask_pattern,
        subset_size=args.subset,
        start_index=args.start,
        augment=args.augment
    )

    # Create DataLoader
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    # Test loading a batch
    try:
        batch = next(iter(dl))
        images, masks = batch
        print("Loaded batch:")
        print("  images shape:", images.shape, "dtype:", images.dtype)
        print("  masks  shape:", masks.shape,  "dtype:", masks.dtype)
        
        # Display basic statistics
        try:
            img_min, img_max, img_mean = float(images.min()), float(images.max()), float(images.mean())
            print(f"  image min/max/mean: {img_min} {img_max} {img_mean}")
            
            # Calculate class pixel counts across batch and spatial dimensions
            class_counts = masks.sum(dim=(0, 2, 3)).tolist()
            print("  mask class counts (per channel):", class_counts)
        except Exception:
            pass
    except StopIteration:
        print("No data returned by DataLoader (empty dataset).")
    except Exception as e:
        print("Error while loading a batch:", repr(e))