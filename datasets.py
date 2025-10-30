import numpy as np
import nibabel as nib
from tqdm import tqdm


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


def load_hipmri_keras_slices(base_dir='./hipmri_study_open/keras_slices_data',
                             normImage=True,
                             categorical=False,
                             target_size=(128, 128)):
    """
    Load HipMRI Study Open dataset from pre-split keras_slices_data folders.
    
    The keras_slices_data directory contains:
        - keras_slices_train/
        - keras_slices_test/
        - keras_slices_validate/
    
    Args:
        base_dir: path to keras_slices_data directory
        normImage: whether to normalize images
        categorical: whether to convert to categorical/one-hot encoding
        target_size: tuple (height, width) to resize all images (default: 128x128)
    
    Returns:
        train_images, val_images, test_images
    """
    print("="*70)
    print("LOADING HipMRI KERAS SLICES DATASET")
    print("="*70)
    print(f"Target image size: {target_size}")
    
    base_path = Path(base_dir)
    
    if not base_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base_path}")
    
    # Define folder paths
    train_dir = base_path / 'keras_slices_train'
    val_dir = base_path / 'keras_slices_validate'
    test_dir = base_path / 'keras_slices_test'
    
    # Check if directories exist
    for dir_path, name in [(train_dir, 'train'), (val_dir, 'validate'), (test_dir, 'test')]:
        if not dir_path.exists():
            raise FileNotFoundError(f"{name} directory not found: {dir_path}")
    
    # Get file paths from each directory
    print("\nScanning directories...")
    train_files = sorted(glob.glob(str(train_dir / '**/*.nii*'), recursive=True))
    val_files = sorted(glob.glob(str(val_dir / '**/*.nii*'), recursive=True))
    test_files = sorted(glob.glob(str(test_dir / '**/*.nii*'), recursive=True))
    
    print(f"  Training files:   {len(train_files)}")
    print(f"  Validation files: {len(val_files)}")
    print(f"  Test files:       {len(test_files)}")
    
    if len(train_files) == 0:
        raise ValueError(f"No NIfTI files found in training directory: {train_dir}")
    
    # Load training data
    print("\nLoading training data...")
    train_images = load_data_2D(train_files, normImage=normImage, categorical=categorical, target_size=target_size)
    print(f"  Training images shape: {train_images.shape}")
    
    # Load validation data
    print("\nLoading validation data...")
    val_images = load_data_2D(val_files, normImage=normImage, categorical=categorical, target_size=target_size)
    print(f"  Validation images shape: {val_images.shape}")
    
    # Load test data
    print("\nLoading test data...")
    test_images = load_data_2D(test_files, normImage=normImage, categorical=categorical, target_size=target_size)
    print(f"  Test images shape: {test_images.shape}")
    
    print("\n" + "="*70)
    print("DATASET LOADED SUCCESSFULLY")
    print("="*70)
    
    return train_images, val_images, test_images


# Example usage
if __name__ == "__main__":
    # Example: Load HipMRI dataset from keras_slices_data
    try:
        train_data, val_data, test_data = load_hipmri_keras_slices(
            base_dir='./hipmri_study_open/keras_slices_data',
            normImage=True,
            categorical=False
        )
        
        print("\nData statistics:")
        print(f"  Training:   min={train_data.min():.3f}, max={train_data.max():.3f}, mean={train_data.mean():.3f}")
        print(f"  Validation: min={val_data.min():.3f}, max={val_data.max():.3f}, mean={val_data.mean():.3f}")
        print(f"  Test:       min={test_data.min():.3f}, max={test_data.max():.3f}, mean={test_data.mean():.3f}")
        
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure the HipMRI dataset is at ./hipmri_study_open/keras_slices_data/")
