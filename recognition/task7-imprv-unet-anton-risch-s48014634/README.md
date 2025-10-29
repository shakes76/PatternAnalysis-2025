---
title: 3D Improved UNet for Prostate Segmentation
author: Anton Risch
id: 48014634
date: 2025-10-31
---

## about

This project implements a 3D improved UNet architecture for prostate segmentation using MR images. The goal is to get a minimum Dice similarity coefficient of 0.7 on the test set for prostate segmentation tasks.

The implementation focuses on 3D medical image processing with proper data preprocessing, normalisation, and orientation correction to handle MR images retrieved from different protocols and scanners.

## dataset and preprocessing

### data format

- nifti files (.nii.gz) containing 3D MR volumes and corresponding labels
- volume dimensions of 256×256×128 (height x width x dim)
- total samples of 211 volumes across 38 unique cases
- data split of 163 training volumes (77% of 211), 48 test volumes (23% of 211)

_Dataset: Dowling, J., & Greer, P. (2021). Labelled weekly MR images of the male pelvis. v2. CSIRO. Data Collection. https://doi.org/10.25919/45t8-p065_

### preprocessing pipeline

#### normalisation

- All MR images are normalised to have zero mean and unit variance before being used in training.
- This ensures input ranges are consistent despite differences in acquisition protocols or scanners, helping models generalise and preventing gradient instability during training.

#### orientation correction

- RAS+ orientation to standardise coordinate system using SimpleITK
- applies DICOM orientation filter to make sure the spatial orientation is consistent
- creates affine matrices for spatial transformations

#### data augmentation

- random rotations to apply during training
- random scaling to ensure volume scaling robustness
- random elastic deformations to mimic realistic anatomical variations
- gamma correction to augment intensity values
- mirroring with left-right flipping to increase data diversity

### train/test split justification

- case-based splitting to avoid data leaks between train/test sets
- 20% test ratio provides sufficient test samples for reliable evaluation
- random seed (420) to ensure reproducible splits across runs
- stratified approach maintains distribution of cases across splits

## usage

### basic data loading

```python
from dataset import Dataset

# initialise dataset
dataset = Dataset("data")

# load all 3d data with normalisation and orientation correction
mr_images, labels = dataset.load_images_3D(normImage=True, orient=True)

# create train/test split
train_cases, test_cases = dataset.create_train_test_split(test_ratio=0.2)
train_mr, train_labels = dataset.load_images_3D(
    case_ids=train_cases, normImage=True, orient=True)
test_mr, test_labels = dataset.load_images_3D(
    case_ids=test_cases, normImage=True, orient=True)
```

### testing data loading

```bash
python3 test/load_data.py
```

## training

### running training

To train the 3D UNet model on the full dataset:

```bash
python3 train.py
```

### training configuration

The training script uses the following hyperparameters (configurable in `train.py`):

- Model configuration:

  - Input channels: 1 (single-channel MR images)
  - Output classes: 6 (background, bladder, body, bone, rectum, prostate)
  - Initial features: 64 (reduce to 32 if GPU memory limited)

- Training hyperparameters:

  - Batch size: 2 (due to 3D volume memory requirements)
  - Learning rate: 1e-4 (Adam optimiser)
  - Weight decay: 1e-5 (L2 regularisation)
  - Number of epochs: 100
  - Early stopping: 15 epochs of no improvement

- Loss function: multiclass Dice Loss (handles class imbalance)
- Optimiser: Adam with ReduceLROnPlateau scheduler
- Scheduler: reduces learning rate by 0.5 when validation scores plateaus

### how to do a quick test run

For a quick test run to verify the pipeline works:

1. In `train.py`, modify `NUM_EPOCHS = 100` to `NUM_EPOCHS = 3`
2. In `train.py`, modify `INIT_FEATURES = 64` to `INIT_FEATURES = 32`
3. Run: `python3 train.py`

### outputs

After training is done, you'll find:

- Model checkpoint: `checkpoints/unet3d_best.pth` (best model based on validation Dice)
- Training plots: `plots/training_curves.png` (loss and Dice score over epochs)
- Per-class evaluation: `plots/per_class_dice.png` (Dice score for each class)

### expected performance

The model should (hopefully) achieve:

- Minimum target: Dice coefficient >= 0.7 for all classes

## requirements

- torch (for deep learning)
- torchvision (for image processing)
- matplotlib (for plotting)
- pillow (for image processing)
- nibabel (for nifti file handling)
- tqdm (progress bars)
- SimpleITK (orientation correction)
- numpy (numerical operations)
- pathlib (file path handling)

## installation

If you want to use a virtual environment, create one with:

```bash
python -m venv .venv
```

Then activate it with:

```bash
source .venv/bin/activate
```

To install the requirements, run:

```bash
pip install -r requirements.txt
```

## project structure

```bash
├── data/
│   ├── semantic_MRs/          # put the MR images here
│   └── semantic_labels/       # put the corresponding labels here
├── test/
│   └── load_data.py           # data loading test script
├── requirements.txt
├── dataset.py                 # data loading and preprocessing
├── modules.py                 # 3D improved UNet
├── train.py                   # training script
├── predict.py                 # prediction script
├── utils.py                   # utility stuff lives here
└── README.md
```

## references

Dai, W., Woo, B., Liu, S., Marques, M., Engstrom, C. B., Greer, P. B., Crozier, S., Dowling, J. A., & Chandra, S. S. (2021). CAN3D: Fast 3D medical image segmentation via compact context aggregation. _arXiv preprint arXiv:2109.05443v2_.

Isensee, F., Kickingereder, P., Wick, W., Bendszus, M., & Maier-Hein, K. H. (2018). Brain tumor segmentation and radiomics survival prediction: Contribution to the BRATS 2017 challenge. _arXiv preprint arXiv:1802.10508_.

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. _arXiv preprint arXiv:1505.04597v1_.

SimpleITK. (n.d.). _SimpleITK documentation_. Retrieved from https://simpleitk.readthedocs.io/en/master/

PyTorch. (n.d.). _PyTorch deep learning framework_. Retrieved from https://pytorch.org/

Nibabel. (n.d.). _Nibabel: Python library for neuroimaging data_. Retrieved from https://nipy.org/nibabel/

Tqdm. (n.d.). _Tqdm: Progress bar library for Python_. Retrieved from https://tqdm.github.io/
