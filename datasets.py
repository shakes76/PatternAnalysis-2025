import numpy as np
import nibabel as nib
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import os
import pickle


def to_channels(arr: np.ndarray, dtype=np.uint8) -> np.ndarray:
    channels = np.unique(arr)
    res = np.zeros(arr.shape + (len(channels),), dtype=dtype)
    for c in channels:
        c = int(c)
        res[..., c:c+1][arr == c] = 1
    
    return res


#load medical image functions
def load_data_2D(imageNames, normImage=False, categorical=False, dtype=np.float32, 
                 getAffines=False, early_stop=False, target_size=None):
    '''
    Load medical image data from names, cases list provided into a list for each.
    
    This function pre-allocates 4D arrays for conv2d to avoid excessive memory 
        usage.
    
    normImage: bool (normalise the image 0.0-1.0)
    early_stop: Stop loading pre-naturelly, leaves arrays mostly empty, for quick 
        loading and testing scripts.
    target_size: tuple (height, width) to resize all images to this size. 
                 If None, uses the size of the first image.
    '''
    from scipy.ndimage import zoom
    
    affines = []
    
    #get fixed size
    num = len(imageNames)
    first_case = nib.load(imageNames[0]).get_fdata(caching='unchanged')
    if len(first_case.shape) == 3:
        first_case = first_case[:,:,0] #sometimes extra dims, remove
    
    # Determine target size
    if target_size is not None:
        rows, cols = target_size
    else:
        rows, cols = first_case.shape
    
    if categorical:
        first_case_resized = zoom(first_case, (rows/first_case.shape[0], cols/first_case.shape[1]), order=0)
        first_case_resized = to_channels(first_case_resized, dtype=dtype)
        channels = first_case_resized.shape[-1]
        images = np.zeros((num, rows, cols, channels), dtype=dtype)
    else:
        images = np.zeros((num, rows, cols), dtype=dtype)
    
    for i, inName in enumerate(tqdm(imageNames)):
        niftiImage = nib.load(inName)
        inImage = niftiImage.get_fdata(caching='unchanged') #read disk only
        affine = niftiImage.affine
        if len(inImage.shape) == 3:
            inImage = inImage[:,:,0] #sometimes extra dims in HipMRI_study data
        
        # Resize image if needed
        if inImage.shape != (rows, cols):
            zoom_factors = (rows/inImage.shape[0], cols/inImage.shape[1])
            inImage = zoom(inImage, zoom_factors, order=1)  # bilinear interpolation
        
        inImage = inImage.astype(dtype)
        if normImage:
            #- inImage = inImage / np.linalg.norm(inImage)
            #- inImage = 255. * inImage / inImage.max()
            inImage = (inImage - inImage.mean()) / inImage.std()
        if categorical:
            inImage = to_channels(inImage, dtype=dtype)
            images[i,:,:,:] = inImage
        else:
            images[i,:,:] = inImage
        
        affines.append(affine)
        if i > 20 and early_stop:
            break
    
    if getAffines:
        return images, affines
    else:
        return images


# HipMRI Study Open Dataset Loader
import os
import glob
from pathlib import Path


def load_hipmri_with_masks(base_dir='./hipmri_study_open/keras_slices_data',
                           normImage=True,
                           target_size=(128, 128)):
    """
    Load HipMRI dataset with corresponding segmentation masks.
    
    Expects directory structure:
        - keras_slices_train/ (images)
        - keras_slices_seg_train/ (masks)
        - keras_slices_validate/ (images)
        - keras_slices_seg_validate/ (masks)
        - keras_slices_test/ (images)
        - keras_slices_seg_test/ (masks)
    
    Mask files should have '_seg' in the filename or be in separate _seg folders.
    
    Args:
        base_dir: path to keras_slices_data directory
        normImage: whether to normalize images (masks are not normalized)
        target_size: tuple (height, width) to resize all images/masks
    
    Returns:
        (train_images, train_masks), (val_images, val_masks), (test_images, test_masks)
    """
    print("="*70)
    print("LOADING HipMRI DATASET WITH SEGMENTATION MASKS")
    print("="*70)
    print(f"Target image size: {target_size}")
    
    base_path = Path(base_dir)
    
    if not base_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base_path}")
    
    # Define folder paths for images
    train_img_dir = base_path / 'keras_slices_train'
    val_img_dir = base_path / 'keras_slices_validate'
    test_img_dir = base_path / 'keras_slices_test'
    
    # Define folder paths for masks
    train_mask_dir = base_path / 'keras_slices_seg_train'
    val_mask_dir = base_path / 'keras_slices_seg_validate'
    test_mask_dir = base_path / 'keras_slices_seg_test'
    
    print("\nScanning directories for images and masks...")
    
    # Get image files
    train_img_files = sorted(glob.glob(str(train_img_dir / '**/*.nii*'), recursive=True))
    val_img_files = sorted(glob.glob(str(val_img_dir / '**/*.nii*'), recursive=True))
    test_img_files = sorted(glob.glob(str(test_img_dir / '**/*.nii*'), recursive=True))
    
    # Get mask files
    train_mask_files = sorted(glob.glob(str(train_mask_dir / '**/*.nii*'), recursive=True))
    val_mask_files = sorted(glob.glob(str(val_mask_dir / '**/*.nii*'), recursive=True))
    test_mask_files = sorted(glob.glob(str(test_mask_dir / '**/*.nii*'), recursive=True))
    
    print(f"\nImages found:")
    print(f"  Training:   {len(train_img_files)}")
    print(f"  Validation: {len(val_img_files)}")
    print(f"  Test:       {len(test_img_files)}")
    
    print(f"\nMasks found:")
    print(f"  Training:   {len(train_mask_files)}")
    print(f"  Validation: {len(val_mask_files)}")
    print(f"  Test:       {len(test_mask_files)}")
    
    # Verify matching counts
    if len(train_img_files) != len(train_mask_files):
        print(f"Warning: Mismatch in training - {len(train_img_files)} images vs {len(train_mask_files)} masks")
    if len(val_img_files) != len(val_mask_files):
        print(f"Warning: Mismatch in validation - {len(val_img_files)} images vs {len(val_mask_files)} masks")
    if len(test_img_files) != len(test_mask_files):
        print(f"Warning: Mismatch in test - {len(test_img_files)} images vs {len(test_mask_files)} masks")
    
    # Load training data
    print("\nLoading training images...")
    train_images = load_data_2D(train_img_files, normImage=normImage, categorical=False, target_size=target_size)
    print(f"  Shape: {train_images.shape}")
    
    print("Loading training masks...")
    train_masks = load_data_2D(train_mask_files, normImage=False, categorical=False, target_size=target_size)
    print(f"  Shape: {train_masks.shape}")
    
    # Load validation data
    print("\nLoading validation images...")
    val_images = load_data_2D(val_img_files, normImage=normImage, categorical=False, target_size=target_size)
    print(f"  Shape: {val_images.shape}")
    
    print("Loading validation masks...")
    val_masks = load_data_2D(val_mask_files, normImage=False, categorical=False, target_size=target_size)
    print(f"  Shape: {val_masks.shape}")
    
    # Load test data
    print("\nLoading test images...")
    test_images = load_data_2D(test_img_files, normImage=normImage, categorical=False, target_size=target_size)
    print(f"  Shape: {test_images.shape}")
    
    print("Loading test masks...")
    test_masks = load_data_2D(test_mask_files, normImage=False, categorical=False, target_size=target_size)
    print(f"  Shape: {test_masks.shape}")
    
    print("\n" + "="*70)
    print("DATASET WITH MASKS LOADED SUCCESSFULLY")
    print("="*70)
    
    return (train_images, train_masks), (val_images, val_masks), (test_images, test_masks)


class HipMRIDataset(Dataset):
    """PyTorch Dataset for HipMRI images and segmentation masks."""
    
    def __init__(self, images, masks):
        """
        Args:
            images: numpy array of shape (N, H, W) or (N, C, H, W)
            masks: numpy array of shape (N, H, W) or (N, C, H, W)
        """
        self.images = torch.from_numpy(images).float()
        self.masks = torch.from_numpy(masks).float()
        
        # Ensure 4D tensors (N, C, H, W)
        if self.images.dim() == 3:
            self.images = self.images.unsqueeze(1)  # Add channel dimension
        if self.masks.dim() == 3:
            self.masks = self.masks.unsqueeze(1)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx], self.masks[idx]


def create_hipmri_dataloaders(base_dir='./hipmri_study_open/keras_slices_data',
                               normImage=True,
                               target_size=(128, 128),
                               batch_size=32,
                               num_workers=0,
                               shuffle_train=True,
                               cache_file='./hipmri_cache.pkl',
                               use_cache=True):
    """
    Load HipMRI data and create PyTorch DataLoaders with caching support.
    
    Args:
        base_dir: Base directory containing keras_slices_* folders
        normImage: Whether to normalize images (True) or not (False)
        target_size: Tuple of (height, width) to resize images to
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        shuffle_train: Whether to shuffle training data
        cache_file: Path to save/load cached preprocessed data
        use_cache: Whether to use cached data if available
    
    Returns:
        train_loader, val_loader, test_loader: PyTorch DataLoaders
    """
    # Try to load from cache
    if use_cache and os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}...")
        with open(cache_file, 'rb') as f:
            cached_data = pickle.load(f)
        train_imgs, train_msks = cached_data['train']
        val_imgs, val_msks = cached_data['val']
        test_imgs, test_msks = cached_data['test']
        print("✓ Cached data loaded successfully!")
    else:
        # Load the data from NIfTI files
        print("Loading data from NIfTI files (this may take a while)...")
        (train_imgs, train_msks), (val_imgs, val_msks), (test_imgs, test_msks) = load_hipmri_with_masks(
            base_dir=base_dir,
            normImage=normImage,
            target_size=target_size
        )
        
        # Save to cache for next time
        if use_cache:
            print(f"Saving data to cache: {cache_file}...")
            cache_data = {
                'train': (train_imgs, train_msks),
                'val': (val_imgs, val_msks),
                'test': (test_imgs, test_msks),
                'config': {
                    'normImage': normImage,
                    'target_size': target_size
                }
            }
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            print("✓ Data cached successfully!")
    
    # Create datasets
    train_dataset = HipMRIDataset(train_imgs, train_msks)
    val_dataset = HipMRIDataset(val_imgs, val_msks)
    test_dataset = HipMRIDataset(test_imgs, test_msks)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("Creating HipMRI DataLoaders")
    print("="*70)
    
    try:
        # Create DataLoaders
        train_loader, val_loader, test_loader = create_hipmri_dataloaders(
            base_dir='./hipmri_study_open/keras_slices_data',
            normImage=True,
            target_size=(128, 128),
            batch_size=16,
            num_workers=0,
            shuffle_train=True
        )
        
        print("\nDataLoader Information:")
        print(f"  Training batches:   {len(train_loader)}")
        print(f"  Validation batches: {len(val_loader)}")
        print(f"  Test batches:       {len(test_loader)}")
        
        # Test a batch
        images, masks = next(iter(train_loader))
        print(f"\nBatch shape:")
        print(f"  Images: {images.shape}")
        print(f"  Masks:  {masks.shape}")
        print(f"\nBatch statistics:")
        print(f"  Images: min={images.min():.3f}, max={images.max():.3f}, mean={images.mean():.3f}")
        print(f"  Masks:  min={masks.min():.3f}, max={masks.max():.3f}, unique={torch.unique(masks).tolist()}")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure the HipMRI dataset is at ./hipmri_study_open/keras_slices_data/")
        import traceback
        traceback.print_exc()

