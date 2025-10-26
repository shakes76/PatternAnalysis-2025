# HipMRI Prostate Segmentation with 2D Improved UNet

**Task 3 (Normal Difficulty) - COMP3710 Pattern Analysis**

**Student**: Jed Hoo | **UQ ID**: s4802451

---

## Problem Statement

Prostate cancer segmentation from medical imaging is a critical computer vision task that involves automatically identifying and delineating different anatomical regions within prostate MRI scans. This project implements a **2D Improved UNet** architecture to segment 2D MRI slices into 4 distinct classes: background (class 0) and three prostate regions (classes 1, 2, 3). The challenge requires achieving a **Dice similarity coefficient of ≥ 0.75 for all 4 classes individually** on the test set, ensuring balanced performance across all segmentation classes.

The dataset consists of 2D slices extracted from 3D prostate MRI volumes, stored in Nifti format (`.nii.gz`), with original dimensions of 256×128 pixels (resized to 256×256 for model consistency).

---

## Solution Overview

### How It Works

The solution implements a **2D Improved UNet** architecture that processes single-channel MRI slices through an encoder-decoder pathway with skip connections. The encoder extracts hierarchical features through four downsampling stages (32→64→128→256 channels), each incorporating residual connections and instance normalisation. The decoder reconstructs the segmentation mask through four upsampling stages, with skip connections from the encoder preserving fine-grained spatial details. Deep supervision provides auxiliary loss signals at intermediate decoder levels, improving gradient flow and accelerating convergence. The model outputs 4-channel logits corresponding to background and three prostate regions, with training optimised using a combined Dice and cross-entropy loss to handle class imbalance. During inference, the logits are converted to class predictions via argmax, achieving ≥0.75 Dice coefficient for all classes individually.

### Architecture Choice

The **2D Improved UNet** architecture was selected based on its proven effectiveness in medical image segmentation tasks. Unlike the original U-Net, the Improved UNet incorporates several key enhancements:

1. **Instance Normalisation**: Replaces batch normalisation for better performance with small batch sizes
2. **Leaky ReLU Activations**: Improves gradient flow during training (negative slope = 0.01)
3. **Residual Connections**: Added in the encoder path to facilitate deeper training
4. **Deep Supervision**: Provides auxiliary loss signals at multiple decoder levels
5. **Transposed Convolutions**: Proper learnable upsampling instead of simple interpolation

### Model Architecture

```
Input: (1, 256, 256) - Single channel MRI slice

Encoder Path:
├── ConvBlock(1→32) + MaxPool(2)
├── ConvBlock(32→64) + ResidualBlock + MaxPool(2)
├── ConvBlock(64→128) + ResidualBlock + MaxPool(2)
└── ConvBlock(128→256) + ResidualBlock + MaxPool(2)

Bottleneck:
└── ConvBlock(256→512) + ConvBlock(512→512) + ResidualBlock

Decoder Path (with skip connections):
├── Upsample + Skip(256) + ConvBlock(512→256)
├── Upsample + Skip(128) + ConvBlock(256→128)
├── Upsample + Skip(64) + ConvBlock(128→64)
└── Upsample + Skip(32) + ConvBlock(64→32)

Output: (4, 256, 256) - 4-class segmentation logits
```

**Total Parameters**: ~14 million trainable parameters

### Key Innovations & Design Decisions

1. **Combined Loss Function**: Dice Loss (0.5 weight) + Cross-Entropy Loss (0.5 weight)
   - Dice loss directly optimises the segmentation overlap metric
   - Cross-entropy provides pixel-level supervision for better convergence

2. **Per-Class Monitoring**: Tracks Dice coefficient for each class separately
   - Critical for ensuring all classes meet the ≥0.75 threshold
   - Early stopping based on minimum Dice across all classes

3. **Z-Score Normalisation**: Per-image normalisation to handle intensity variations
   - `(x - mean) / std` ensures consistent input distribution

4. **Data Augmentation**: Random flips and rotations (±15°) with synchronized mask transforms
   - Increases dataset diversity without corrupting label-image alignment

---

## Hyperparameters

### Training Configuration

| Hyperparameter | Value | Justification |
|---------------|-------|---------------|
| **Learning Rate** | 1e-4 | Standard starting rate for Adam optimiser in medical imaging |
| **Batch Size** | 8 | Balance between memory constraints and gradient stability |
| **Optimiser** | Adam | Adaptive learning rate, good for medical segmentation |
| **Weight Decay** | 1e-5 | L2 regularisation to prevent overfitting |
| **Epochs** | 100 (max) | With early stopping (patience=20), typically stops earlier |
| **Dice Weight** | 0.5 | Equal balance with cross-entropy |
| **CE Weight** | 0.5 | Equal balance with Dice |
| **LR Scheduler** | ReduceLROnPlateau | Reduces LR by 50% when validation plateaus (patience=10) |
| **Early Stop Patience** | 20 epochs | Prevents overfitting, stops if no improvement |
| **Gradient Clipping** | 1.0 | Prevents exploding gradients |
| **Deep Supervision** | Enabled | Additional training signals at decoder levels |

### Model Architecture Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Base Channels** | 32 | Starting number of feature channels |
| **Input Channels** | 1 | Single-channel grayscale MRI |
| **Output Classes** | 4 | Background + 3 prostate regions |
| **Image Size** | 256×256 | Resized from original 256×128 |

---

## Dataset & Data Splits

### Dataset Information

The **HipMRI Study on Prostate Cancer** dataset contains:
- **Format**: Nifti compressed files (`.nii.gz`)
- **Original Dimensions**: 256×128 pixels per slice
- **Resized To**: 256×256 pixels (square format for model consistency)
- **Total Samples**: 12,660 2D slices

### Train/Validation/Test Split

| Split | Samples | Percentage | Directory Structure |
|-------|---------|------------|---------------------|
| **Training** | 11,460 | ~90.5% | `keras_slices_train/` + `keras_slices_seg_train/` |
| **Validation** | 660 | ~5.2% | `keras_slices_validate/` + `keras_slices_seg_validate/` |
| **Test** | 540 | ~4.3% | `keras_slices_test/` + `keras_slices_seg_test/` |

**Split Justification**:
- **90/5/5 split** is standard for medical imaging datasets with sufficient data
- Training set is large enough (~11k samples) to learn robust features
- Validation set (660 samples) is sufficient for reliable early stopping decisions
- Test set (540 samples) provides statistically meaningful evaluation
- **Note**: The dataset is pre-split - no manual splitting required
- **Note**: Some test samples (case_040) lack corresponding masks and are automatically skipped (441 valid test pairs remain)

### Preprocessing Pipeline

1. **Nifti Loading**: Load `.nii.gz` files using `nibabel` library (Brett et al., 2020)
2. **Resizing**: Bilinear interpolation for images, nearest-neighbor for masks (256×128 → 256×256)
3. **Normalisation**: Z-score normalisation per image: `(x - μ) / σ` (standard technique for medical imaging)
4. **Label Clipping**: Ensure mask values are strictly in [0, 1, 2, 3]

**Reference**: Brett, M., Markiewicz, C. J., Hanke, M., et al. (2020). "nibabel: Neuroimaging informatics technology initiative." *Journal of Open Source Software*, 5(52), 2599.

### Data Augmentation (Training Only)

Data augmentation is applied during training to improve generalisation (Shorten & Khoshgoftaar, 2019):

- **Random Horizontal Flip**: 50% probability
- **Random Vertical Flip**: 50% probability  
- **Random Rotation**: ±15 degrees, 50% probability
- **Synchronized Transforms**: Same transformation applied to both image and mask to preserve spatial correspondence

**Reference**: Shorten, C., & Khoshgoftaar, T. M. (2019). "A survey on Image Data Augmentation for Deep Learning." *Journal of Big Data*, 6(1), 60.

---

## File Structure

```
task3/
├── modules.py                              # 2D Improved UNet architecture, loss functions, metrics
├── dataset.py                              # Nifti data loading, preprocessing, augmentation
├── train.py                               # Training pipeline, validation, early stopping
├── predict.py                             # Inference, evaluation, visualisation
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── Task3_Prostate2D_Segmentation.ipynb    # Jupyter notebook for Colab/interactive use
│
├── keras_slices_data/                     # Dataset directory (excluded from git)
│   ├── keras_slices_train/                # Training images (*.nii.gz)
│   ├── keras_slices_seg_train/            # Training masks (*.nii.gz)
│   ├── keras_slices_validate/             # Validation images
│   ├── keras_slices_seg_validate/         # Validation masks
│   ├── keras_slices_test/                 # Test images
│   └── keras_slices_seg_test/             # Test masks
│
├── checkpoints/                           # Model weights (excluded from git, except best_model.pth location)
│   └── best_model.pth                    # Trained model checkpoint
│
├── outputs/                               # Training outputs (excluded from git, except training_curves.png)
│   ├── training_curves.png               # Training progress visualisation (included in submission)
│   └── label_inspection.png              # Dataset inspection image
│
└── predictions/                           # Inference results (excluded from git, except sample images)
    ├── evaluation_results.json            # Evaluation metrics
    └── sample_*.png                       # Sample prediction visualisations (included in submission)
```

**Note**: The directory structure follows conventional machine learning project organisation with clear separation of code, data, outputs, and results.

---

## Installation & Dependencies

### Requirements

Install all dependencies using:

```bash
pip install -r requirements.txt
```

### Dependency List (with versions)

| Package | Minimum Version | Purpose |
|---------|----------------|---------|
| `torch` | 1.9.0 | Deep learning framework |
| `torchvision` | 0.10.0 | Image transforms |
| `nibabel` | 3.0.0 | Nifti file loading (task requirement) |
| `numpy` | 1.21.0 | Numerical operations |
| `matplotlib` | 3.4.0 | Visualisations |
| `Pillow` | 8.3.0 | Image processing |
| `tqdm` | 4.62.0 | Progress bars |
| `tensorboard` | 2.7.0 | Training monitoring (optional) |

See `requirements.txt` for exact version specifications.

---

## Usage & Reproducibility

### Step 1: Prepare Dataset

Place the HipMRI dataset in the following structure:

```
task3/
└── keras_slices_data/
    ├── keras_slices_train/          # Training images (*.nii.gz)
    ├── keras_slices_seg_train/       # Training masks (*.nii.gz)
    ├── keras_slices_validate/        # Validation images
    ├── keras_slices_seg_validate/    # Validation masks
    ├── keras_slices_test/            # Test images
    └── keras_slices_seg_test/        # Test masks
```

### Step 2: Train the Model

```bash
python train.py \
    --data_dir keras_slices_data \
    --batch_size 8 \
    --epochs 100 \
    --learning_rate 1e-4 \
    --checkpoint_dir checkpoints \
    --output_dir outputs
```

**Key Arguments**:
- `--data_dir`: Path to dataset directory
- `--batch_size`: Batch size (default: 8)
- `--epochs`: Maximum epochs (default: 100)
- `--learning_rate`: Initial learning rate (default: 1e-4)
- `--early_stop_patience`: Early stopping patience (default: 20)
- `--use_class_weights`: Enable if severe class imbalance

### Step 3: Evaluate on Test Set

```bash
python predict.py \
    --model_path checkpoints/best_model.pth \
    --data_dir keras_slices_data \
    --split test \
    --save_dir predictions \
    --num_samples 10
```

**Output**: 
- `predictions/evaluation_results.json` - Per-class Dice scores
- `predictions/sample_*.png` - Visualisation images

### Using the Jupyter Notebook (Google Colab)

For interactive use, see `Task3_Prostate2D_Segmentation.ipynb` which provides:
- Automatic dataset extraction from zip
- Training cell with argument configuration
- Inference cell with visualisation
- Results visualisation cell

### Testing Reproducibility (Fresh Clone Test)

To verify the project works on a fresh clone:

**Windows:**
```bash
task3\test_fresh_clone.bat
```

**Linux/Mac:**
```bash
bash task3/test_fresh_clone.sh
```

This script verifies:
- All required files are present
- Dependencies can be installed
- Modules import correctly
- Scripts accept command-line arguments correctly

---

## Example Input/Output

### Input Image
- **Format**: Nifti compressed (`.nii.gz`)
- **Dimensions**: 256×128 original → 256×256 resized
- **Type**: Grayscale MRI slice (single channel)
- **Intensity Range**: Variable (normalised per-image)

### Output Segmentation
- **Format**: 4-channel logits → argmax → class map
- **Classes**:
  - Class 0 (Black): Background
  - Class 1 (Red): Prostate Region 1
  - Class 2 (Green): Prostate Region 2  
  - Class 3 (Blue): Prostate Region 3

### Example Code Snippet

```python
from task3.predict import Predictor
import torch

# Load trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
predictor = Predictor(
    model_path='checkpoints/best_model.pth',
    device=device,
    num_classes=4,
    base_channels=32
)

# Make prediction on single image
from task3.dataset import HipMRIDataset
dataset = HipMRIDataset('keras_slices_data', split='test', augment=False)
image, mask = dataset[0]  # Get first test sample

prediction = predictor.predict_single(image)  # Returns: (256, 256) class map
```

### Visualisation Output

The `predict.py` script generates side-by-side visualisations saved as `sample_*.png`:
- **Panel 1**: Original MRI image (grayscale)
- **Panel 2**: Ground truth segmentation (colour-coded)
- **Panel 3**: Model prediction (colour-coded)
- **Panel 4**: Overlay of prediction on original image

Each visualisation includes per-class Dice scores in the title.

---

## Results & Performance

### Target Metrics

**Requirement**: All 4 classes must individually achieve Dice ≥ 0.75 on test set.

**Status**: ✅ **REQUIREMENT MET** - All classes achieved ≥0.75 Dice on test set.

### Training Results

The model was trained and achieved the target requirement in just **2 epochs** with early stopping:

**Epoch 1**:
- Train Loss: 0.4781
- Validation Loss: 0.1262
- Mean Dice: 0.8657
- Min Dice: 0.7283 (below threshold)
- Per-class Dice:
  - Class 0 (Background): 0.9398
  - Class 1 (Prostate Region 1): 0.9572
  - Class 2 (Prostate Region 2): 0.8373
  - Class 3 (Prostate Region 3): 0.7283 ❌ (below 0.75 threshold)

**Epoch 2** (Final Model):
- Train Loss: 0.1736
- Validation Loss: 0.0906
- Mean Dice: 0.9152
- Min Dice: 0.8086 ✅ (above 0.75 threshold)
- Per-class Dice:
  - Class 0 (Background): 0.9819 ✅
  - Class 1 (Prostate Region 1): 0.9731 ✅
  - Class 2 (Prostate Region 2): 0.8973 ✅
  - Class 3 (Prostate Region 3): 0.8086 ✅

**Early Stopping Triggered**: Training automatically stopped at epoch 2 when all classes achieved ≥0.75 Dice.

### Test Set Performance

Evaluation on the test set (441 valid samples, after excluding case_040 samples with missing masks):

```
Per-class Dice Coefficients (Test Set):
  Class 0 (Background):  0.9878 [OK] (≥0.75)
  Class 1 (Region 1):   0.9776 [OK] (≥0.75)
  Class 2 (Region 2):   0.8933 [OK] (≥0.75)
  Class 3 (Region 3):   0.8828 [OK] (≥0.75)

Mean Dice: 0.9354
Min Dice: 0.8828
Requirement Status: [MET] ✅
```

All classes comfortably exceed the 0.75 threshold, with Class 3 (the most challenging class) achieving 0.8828 Dice.

### Training Progress

The training generates:
- **Training curves**: Saved to `outputs/training_curves.png`
  - Loss curves (train vs validation)
  - Mean Dice over epochs
  - Per-class Dice scores over epochs
  - See "Figures & Visualisations" section below for the actual plot
- **TensorBoard logs**: Saved to `logs/` (optional)
- **Best model checkpoint**: `checkpoints/best_model.pth`

**Note**: The training curves figure is included in this repository at `task3/outputs/training_curves.png` and is referenced in the README figures section.

### Model Efficiency

- **Total Parameters**: 14,035,088
- **Training Time**: ~5.5 minutes (2 epochs on Google Colab A100 GPU)
- **Training Environment**: Google Colab with NVIDIA A100 GPU (40GB VRAM)
- **Convergence**: Achieved target in 2 epochs (very fast convergence)
- **Model Size**: Efficient architecture suitable for medical imaging applications

---

## What Didn't Work & Lessons Learned

### Initial Challenges

1. **Relative vs Absolute Paths**
   - **Problem**: Checkpoint saving location depended on working directory
   - **Solution**: Used absolute paths for checkpoint directories, added path resolution

2. **Deep Supervision Mismatch**
   - **Problem**: Checkpoint trained with `deep_supervision=True` but inference used `False`
   - **Solution**: Added auto-detection of deep supervision from checkpoint state dict

3. **Negative Stride Error**
   - **Problem**: NumPy flip operations created views with negative strides, PyTorch couldn't convert
   - **Solution**: Added `.copy()` after flip operations to ensure contiguous arrays

4. **Class Imbalance**
   - **Problem**: Background (class 0) dominates, prostate regions are small
   - **Solution**: Combined Dice + Cross-entropy loss, per-class monitoring to ensure all classes improve

5. **Missing Masks in Test Set**
   - **Problem**: Some test samples (case_040) lack corresponding masks
   - **Solution**: Dataset loader automatically skips invalid pairs with warnings

### Design Decisions That Worked Well

1. **Early Stopping on Threshold**: Stops immediately when all classes reach ≥0.75
2. **Per-Class Monitoring**: Essential for ensuring balanced performance
3. **Z-Score Normalisation**: Handles variable MRI intensities effectively
4. **Data Augmentation**: Significantly improved generalisation

---

## Code Documentation

### Module: `modules.py`

Contains the Improved UNet architecture and loss functions:
- `ImprovedUNet`: Main model class with deep supervision support
- `CombinedLoss`: Dice + Cross-entropy loss
- `dice_coefficient()`: Per-class Dice calculation
- `iou_score()`: Intersection over Union metric

### Module: `dataset.py`

Handles data loading and preprocessing:
- `HipMRIDataset`: PyTorch Dataset class for Nifti files
- `create_data_loaders()`: Creates train/val/test DataLoaders
- `get_class_weights()`: Calculates class weights for imbalance

### Module: `train.py`

Training pipeline and management:
- `Trainer`: Complete training management class
- `train_epoch()`: Single epoch training loop
- `validate()`: Validation with per-class metrics
- `save_checkpoint()`: Model checkpoint saving
- `main()`: Command-line training entry point

### Module: `predict.py`

Inference and evaluation:
- `Predictor`: Model inference class
- `evaluate_dataset()`: Full dataset evaluation
- `visualise_samples()`: Generate prediction visualisations
- `main()`: Command-line inference entry point

All functions and classes include comprehensive docstrings explaining parameters, return values, and usage.

---

## Figures & Visualisations

### Required Figures

The following visualisations are generated during training/inference:

1. **Training Curves** (`outputs/training_curves.png`):
   
   ![Training Curves](outputs/training_curves.png)
   
   The training curves show:
   - **Top Panel**: Training vs Validation Loss over epochs
   - **Middle Panel**: Mean Dice Score over epochs (red dashed line at 0.75 threshold)
   - **Bottom Panel**: Per-Class Dice Scores for all 4 classes (red dashed line at 0.75 threshold)
   
   This figure demonstrates the model's learning progress and shows that all classes achieve the required ≥0.75 Dice threshold.

2. **Sample Predictions** (`predictions/sample_*.png`):
   
   The inference script generates side-by-side visualisations for 10 random test samples:
   - **Panel 1**: Original MRI slice (grayscale)
   - **Panel 2**: Ground truth segmentation (colour-coded: Black=Background, Red/Green/Blue=Prostate regions)
   - **Panel 3**: Model prediction (colour-coded same as ground truth)
   - **Panel 4**: Overlay of prediction on original image (transparent overlay)
   
   Each visualisation includes per-class Dice scores in the title.
   
   **Example Prediction Visualisations:**
   
   ![Sample Prediction 1](predictions/sample_166.png)
   *Sample prediction showing high-quality segmentation across all classes*
   
   ![Sample Prediction 2](predictions/sample_311.png)
   *Another example demonstrating accurate prostate region segmentation*
   
   ![Sample Prediction 3](predictions/sample_447.png)
   *Model successfully identifying all three prostate regions with high Dice scores*

3. **Architecture Diagram**: See "Model Architecture" section above for text-based diagram

### Generating Visualisations

**Recommended: Use the Jupyter Notebook** (`Task3_Prostate2D_Segmentation.ipynb`):
1. Open the notebook and run **Cell 8** (Inference cell)
   - Automatically finds `checkpoints/best_model.pth`
   - Runs evaluation on test set
   - Generates 10 sample visualisations
2. Run **Cell 9** (Visualisation cell) to view results

**Command Line Alternative**:
```bash
# From project root (set PYTHONPATH first)
python task3/predict.py \
    --model_path task3/checkpoints/best_model.pth \
    --data_dir task3/keras_slices_data \
    --split test \
    --save_dir task3/predictions \
    --num_samples 10
```

The visualisations will be saved to `task3/predictions/` directory as `sample_0.png` through `sample_9.png`.

---

## References

1. **Brett, M., Markiewicz, C. J., Hanke, M., et al. (2020)**. "nibabel: Neuroimaging informatics technology initiative." *Journal of Open Source Software*, 5(52), 2599.

2. **Shorten, C., & Khoshgoftaar, T. M. (2019)**. "A survey on Image Data Augmentation for Deep Learning." *Journal of Big Data*, 6(1), 60.

3. **Isensee, F., et al. (2019)**. "nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation." *arXiv preprint arXiv:1809.10486*.

4. **Ronneberger, O., Fischer, P., & Brox, T. (2015)**. "U-Net: Convolutional Networks for Biomedical Image Segmentation." *MICCAI 2015*.

5. **HipMRI Study on Prostate Cancer Dataset**: Available on Rangpur (see COMP3710 task sheet for link).

---

## License & Attribution

This project is part of COMP3710 Pattern Analysis coursework at The University of Queensland.

**Author**: Jed Hoo  
**Student ID**: s4802451  
**Date**: 2025

---

## Contact

For questions or issues, please contact the author at jed.hoo@student.uq.edu.au.

---

**Submission Checklist**:
- [x] `modules.py` - Model architecture implemented
- [x] `dataset.py` - Data loading with Nifti format support
- [x] `train.py` - Training pipeline with early stopping
- [x] `predict.py` - Inference with visualisations
- [x] `README.md` - Comprehensive documentation
- [x] `requirements.txt` - Dependencies listed
- [x] Code docstrings - All functions documented
- [x] Figures - Training curves and sample predictions
- [x] Reproducibility - Clear instructions provided
