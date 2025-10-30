---
title: 3D Improved UNet for HipMRI Study
author: Anton Risch
id: 48014634
date: 2025-10-31
---

## about

This project implements a 3D improved UNet architecture for multi-class segmentation of pelvic MR images from the HipMRI Study. The model segments 6 anatomical structures (background, bladder, body, bone, rectum, and prostate), with prostate as the primary target. The goal is to achieve a minimum Dice similarity score of 0.7 for all labels on the test set. The implementation includes proper data preprocessing, normalisation, and orientation correction to handle MR images from different protocols and scanners.

## how it works

The Improved 3D UNet extends the standard UNet architecture with two key improvements: residual connections and deep supervision. The network follows an encoder-decoder structure where the encoder progressively downsamples the input volume through four levels, extracting hierarchical features at multiple scales. At each encoder level, two residual blocks - each containing two 3D convolutional layers with batch normalisation and ReLU activation - enable better gradient flow during backpropagation. This addresses the vanishing gradient problem common in deep networks (He et al., 2015).

The decoder upsamples these features back to the original image size. Skip connections directly combine information from the encoder with decoder features at each level, preserving detailed spatial information that would otherwise be lost. This is especially important for medical image segmentation where precise boundary localisation is crucial to obtain accurate segmentations.

Deep supervision creates additional segmentation outputs at four intermediate decoder stages during training. Each intermediate output contributes 25% weight to the loss function, while the final output contributes 100% weight. This approach helps the network learn better at all levels, particularly for identifying boundaries and small structures like the prostate. This is especially useful when some anatomical structures are much larger than others (leading to class imbalance), or when structures vary in shape across different patients. During training, all outputs are used to calculate the loss, while during inference only the final output is used, keeping prediction efficient.

## dataset and preprocessing

### data format

- nifti files (.nii.gz) containing 3D MR volumes and corresponding labels
- volume dimensions of 256×256×128 (height x width x dim)
- average voxel spacing of approximately 1.68 × 1.68 × 1.56 mm (used for surface distance metrics, Dowling & Greer, 2021)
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
python test/load_data.py
```

## prediction

### running predictions

To make predictions using a trained model:

```bash
python predict.py
```

This script will:

1. Load the best model checkpoint from `checkpoints/unet3d_best.pth`
2. Load test data (using the same train/test split as training)
3. Create predictions for sample volumes
4. Calculate evaluation metrics:
   - Dice Similarity Coefficient (DSC): volume overlap
   - Mean Surface Distance (MSD): average distance between segmentation surfaces
   - Hausdorff Distance (HD): maximum distance between segmentation boundaries (with 95th percentile)
5. Create visualisations showing input MR images, ground truth, and predictions
6. Save visualisations to `predictions/` directory

### prediction outputs

After running `predict.py`, you'll have:

- Per-sample evaluations printed to the console
- Visualisation images saved to `predictions/prediction_sample_*.png`
  - Shows 2D slices from the 3D volume with overlay of ground truth and predictions
  - Multiple slices to visualise segmentation quality across the volume

## training

### training configuration

**Training Environment:** The model was trained on a local PC with a single Nvidia RTX 4060 Ti GPU (16GB VRAM) and 32GB of system RAM. All hyperparameters are hardcoded in `train.py`.

To see example usage of the GPU, see the following image:

![GPU Usage](public/cuda-gpu-4060ti-expected-usage.png)

The training script uses the following hyperparameters (configured in `train.py`):

- Model configuration:

  - Architecture: Improved 3D UNet with residual connections and deep supervision
  - Input channels: 1 (single-channel MR images)
  - Output classes: 6 (background, bladder, body, bone, rectum, prostate)
  - Initial features: 16 (configurable: increase to 32 or 64 for more capacity if GPU memory allows)
  - Encoder/decoder: 2 residual blocks per level with skip connections
  - Deep supervision: Auxiliary outputs at 4 decoder levels (weights: 0.25 each, final output: 1.0)

- Training hyperparameters:
  - Batch size: 1 (due to 3D volume memory requirements)
- Learning rate: 1e-4 (Adam optimiser)
- Weight decay: 1e-5 (L2 regularisation)
- Number of epochs: 100
- Early stopping: 10 epochs of no improvement

- Loss function: Deep Supervision Dice Loss (multiclass Dice loss with weighted auxiliary outputs for deep supervision - handles class imbalance and provides additional training signals)
- Optimiser: Adam with ReduceLROnPlateau scheduler
- Scheduler: reduces learning rate by 0.5 when validation scores plateaus

- Reproducibility: Random seed (420) is set for PyTorch, NumPy, and CUDA operations

### how to do a quick test run

For a quick test run to verify the pipeline works:

1. In `train.py`, modify `NUM_EPOCHS = 100` to `NUM_EPOCHS = 3`
2. In `train.py`, modify `INIT_FEATURES = 16` to `INIT_FEATURES = 8` (further reduce if memory is an issue, keep it base 2)
3. Run: `python train.py`

### running training

All hyperparameters are hardcoded in `train.py`. To train the 3D UNet model on the full dataset, run:

```bash
python train.py
```

### outputs

After training is done, you'll find:

- Model checkpoint: `checkpoints/unet3d_best.pth` (best model based on validation Dice)
- Training plots: `plots/training_curves_*.png` (loss and Dice score over epochs)
- Per-class evaluation: `plots/per_class_dice_*.png` (Dice score for each class)
- Training log: `logs/train_*.txt` (detailed training log)

### Improved 3D UNet Results

The Improved 3D UNet with residual connections and deep supervision was trained and evaluated. The model achieved strong results. See summary below:

**Summary of Results**

- **Overall Dice Score:** 0.9383 (greater than 0.7 requirement)
- **Per-class Dice Scores:**
  - Background: 0.9981
  - Bladder: 0.9886
  - Body: 0.9309
  - Bone: 0.9564
  - Rectum: 0.8825
  - Prostate: 0.8732

All individual classes obtained a Dice score greater than 0.7, meeting the minimum requirement. The improved architecture with residual connections and deep supervision provides enhanced gradient flow during training, enabling the network to learn more effectively at all decoder levels. Deep supervision particularly helps with identifying boundaries and small structures like the prostate. This is highlighted in the strong overall performance (93.91% average Dice score) and consistent results across all classes, with the smallest structure (prostate) achieving a Dice score of 88.51% despite class imbalance challenges.

**Figure 1. Training Curves**  
 ![Training curves](public/improved/training_curves.png)

**Figure 2. Per-class Dice Scores**  
 ![Per-class Dice scores](public/improved/per_class_dice.png)

**Detailed Training Log:**  
 [public/improved/train-2025-10-30-121801.log](public/improved/train-2025-10-30-121801.log)

**Prediction Results on Test Set:**

The improved UNet was evaluated on the test set, showing consistent performance:

- **Average Overall Dice Score:** 0.9391
- **Per-class Average Dice Scores:**
  - Background: 0.9986
  - Bladder: 0.9900
  - Body: 0.9349
  - Bone: 0.9524
  - Rectum: 0.8733
  - Prostate: 0.8851

**Surface Distance Metrics:**

The model was also evaluated using surface distance metrics for contour error assessment:

- **Mean Surface Distance (MSD):**
  - Background: 0.0793 mm
  - Bladder: 0.5064 mm
  - Body: 1.0656 mm
  - Bone: 0.8165 mm
  - Rectum: 1.3149 mm
  - Prostate: 1.2676 mm
- **Hausdorff Distance (HD95):**
  - Background: 0.5200 mm
  - Bladder: 2.2926 mm
  - Body: 3.0148 mm
  - Bone: 2.3642 mm
  - Rectum: 5.6982 mm
  - Prostate: 3.8000 mm

**Figure 3. Sample Prediction Visualisations**  
![Prediction Sample 1](public/improved/prediction_sample_1.png)  
![Prediction Sample 2](public/improved/prediction_sample_2.png)  
![Prediction Sample 3](public/improved/prediction_sample_3.png)

**Prediction Log:**  
 [public/improved/predict-2025-10-30-225003.log](public/improved/predict-2025-10-30-225003.log)

## requirements

The project requires the following python packages. See `requirements.txt` for exact versions to ensure reproducibility:

- torch (for deep learning)
- torchvision (for image processing)
- matplotlib (for plotting)
- pillow (for image processing)
- nibabel (for nifti file handling)
- tqdm (progress bars)
- SimpleITK (orientation correction)
- numpy (numerical operations)
- pathlib (file path handling)
- scipy (for evaluation metrics and training data image augmentation)

All dependencies with specific versions are listed in `requirements.txt`. For reproducibility, it is recommended to use Python 3.12+ and install the exact versions specified in `requirements.txt`.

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
├── predict.py                 # prediction script for inference and visualisation
├── utils.py                   # utility functions (dice score calculation)
├── checkpoints/               # trained model checkpoints
├── plots/                     # directory where plots are saved during experiments
├── logs/                      # directory where logs are written
└── README.md
```

## references

Dai, W., Woo, B., Liu, S., Marques, M., Engstrom, C. B., Greer, P. B., Crozier, S., Dowling, J. A., & Chandra, S. S. (2021). CAN3D: Fast 3D medical image segmentation via compact context aggregation. _arXiv preprint_, arXiv:2109.05443v2.

Isensee, F., Kickingereder, P., Wick, W., Bendszus, M., & Maier-Hein, K. H. (2018). Brain tumor segmentation and radiomics survival prediction: Contribution to the BRATS 2017 challenge. _arXiv preprint_, arXiv:1802.10508. (Uses Dice, MSD, and Hausdorff Distance metrics for medical image segmentation evals)

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. _arXiv preprint_, arXiv:1505.04597v1.

He, K., Zhang, X., Ren, S., & Sun, J. (2015). Deep residual learning for image recognition. _arXiv preprint_, arXiv:1512.03385.

SimpleITK. (n.d.). _SimpleITK documentation_. Retrieved from https://simpleitk.readthedocs.io/en/master/

PyTorch. (n.d.). _PyTorch deep learning framework_. Retrieved from https://pytorch.org/

Nibabel. (n.d.). _Nibabel: Python library for neuroimaging data_. Retrieved from https://nipy.org/nibabel/

Tqdm. (n.d.). _Tqdm: Progress bar library for Python_. Retrieved from https://tqdm.github.io/
