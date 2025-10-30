

# 2D OASIS Brain Dataset Segmentation With Improved UNet

The first stage I am aiming to solve the 2D OASIS brain data set with **improved UNet**. If possible I will then try to solve the HipMRI Study/3D Data.

**Aims:** The goal for 2D OASIS problem should have all labels with a minimum Dice similarity coefficient of 0.9 on the test set.

## Design Overview

The first idea is to build up a normal UNet with all functions processed successfully as a baseline. And then make improvements on its original structure.

**Architecture:**

* Downsampling (encoder): `MaxPool 2×2 → Double Convolution 32→64→128→256→512`; extracts higher-level semantics and expands the effective receptive field.

  * Double Convolution: `3×3 Conv → Normalization → ReLU → 3×3 Conv → Normalization → ReLU`; use `padding=1` to keep H/W unchanged and capture local patterns (input H/W ideally divisible by `16` for four pools).
* Upsampling (decoder): `2D Transposed Convolution (2×2) → Concatenate (skip) → Double Convolution 512→256→128→64→32`; restores spatial detail while fusing encoder features (ensure skip tensors align via resize/crop if needed).
* Bottleneck: `DoubleConv @512`; aggregates deepest context before decoding.
* Outconv (Head): `1×1 Conv → num_classes`; outputs per-pixel logits without changing spatial resolution.
* Inference activations: multi-class → `softmax`; binary → `sigmoid` (+ threshold).

**Loss (baseline):** Cross-Entropy + Soft Dice per class, averaged.

* Multi-class logits → softmax for Dice term.
* Ignore pixels with value 255 in both CE and Dice masks.

### Improvement

* Residual blocks: Replace DoubleConv with a residual block which improves gradient flow and boundary consistency. (modules.py)
* Instance Normalization: Swap BatchNorm for InstanceNorm. It makes the training process more stable. (modules.py)
* Spatial Dropout: Add Dropout2d inside blocks to reduce overfitting in deeper stages.
* Deep supervision: Add 1×1 heads at multiple decoder scales and upsample to full size for better gradient flow, faster convergence, improved accuracy, and a regularization effect.

### src/modules.py
Implemented a baseline 2D U-Net (encoder–decoder with skip connections).
Implemented improvement features (Residual blocks, IN, Dropout, Deep supervision).

### src/dataset.py
Implemented train/val/test loaders that pair image–mask by filename stem, preprocess to [H × W], and normalize intensities. Labels are mapped to contiguous IDs [0..C-1] and 255 is reserved as ignore_index. Includes a self-check mode to verify pairing, label mapping, and basic stats.

### src/train.py
Runs the training/validation loop for 2D U-Net with CE + Dice and AdamW (optional AMP on CUDA). Automatically selects device (CUDA → MPS → CPU), reads YAML config, logs per-epoch metrics, and saves best.ckpt by validation min-Dice with curves plotted.

### src/predict.py
Restores the model from the training checkpoint and performs batch inference, producing semantic masks (and optional overlays). Reuses the saved config to ensure preprocessing consistency.

# Project Structure
```
oasis-46374606/
├── README.md
├── .gitignore
├── configs/
│   └── default.yaml (For Oasis 2D)
├── OASIS (Dataset)/
│   ├── keras_png_slices_seg_test/
│   ├── keras_png_slices_seg_train/
│   ├── keras_png_slices_seg_validate/
│   ├── keras_png_slices_test/
│   ├── keras_png_slices_train/
│   ├── keras_png_slices_validate/
├── runs (ignored)/
│   ├── preds/ (images)
│   ├── best.ckpt
│   ├── curves.png
│   ├── history.json
├── src/
│   ├── modules.py
│   ├── train.py
│   ├── predict.py
│   ├── dataset.py
├── curves.png (Please ignore, Only used for insertion of image into readme)
├── summary_panel.png (Please ignore, Only used for insertion of image into readme) 
```

After downloading the dataset, create a dataset folder and name it **OASIS**. (If you want to customize your own name for it, remember to update the path fields inside `configs/default.yaml`.) The `configs` folder has been created with basic configs in `default.yaml`.

```
train_images: "OASIS/keras_png_slices_train"
train_masks:  "OASIS/keras_png_slices_seg_train"
val_images:   "OASIS/keras_png_slices_validate"
val_masks:    "OASIS/keras_png_slices_seg_validate"
test_images:  "OASIS/keras_png_slices_test"
test_masks:   "OASIS/keras_png_slices_seg_test"
```

Runs a simple configuration check at the root directory (oasis-46374606) `\PatternAnalysis-2025\recognition\oasis-46374606>`

Basic configuration check: `python src/train.py --config configs/default.yaml --dry-run`

**Expected Result:**

```bash
Path Check:
root: .  ->  Path exists
train_images: OASIS\keras_png_slices_train  ->  Exist
train_masks : OASIS\keras_png_slices_seg_train  ->  Exist
val_images  : OASIS\keras_png_slices_validate  ->  Exist
val_masks   : OASIS\keras_png_slices_seg_validate  ->  Exist
test_images : OASIS\keras_png_slices_test  ->  Exist
test_masks  : OASIS\keras_png_slices_seg_test  ->  Exist
  seed           : 44
  device         : cuda is available
  img_size       : 256
  in_channels    : 1
  num_classes    : 4
  base_channels  : 32
  batch_size     : 4
  lr             : 0.001
Config all set
```

Dataloader & OASIS2D Dataset Pairing Check (self check implemented inside the file): `python src\dataset.py`

Example Result:
```bash
=== Building loaders ===
split=train: batches=2
split=val: batches=2
split=test: batches=2

=== Dataset pairing check (train) ===
num_pairs: 3
first pair: case_000.png | seg_case_000_mask.png
label_values (locked from TRAIN): [0, 63, 126]

=== One training batch ===
image batch shape: (2, 1, 64, 64)
mask  batch shape: (2, 64, 64)
mask min/max: 0 1
image mean/std: 0.0 0.0

=== Unknown label demo (val) ===
sample index: 1  |  mask min/max: 255 255
NOTE: with ignore_index set, unknown raw values become that index (e.g., 255) and should be ignored in loss.

=== Mapping consistency check ===
train value2index: {0: 0, 63: 1, 126: 2}
  val value2index: {0: 0, 63: 1, 126: 2}
 test value2index: {0: 0, 63: 1, 126: 2}

=== Classes actually present per split ===
train classes: [0, 1, 2]
  val classes: [0, 2, 255]
 test classes: [0, 1, 2]

Self-check complete.
```

Sanity check before training: `python src/train.py --config configs/default.yaml --dry-run`

Example Result:
```bash
== Path sanity check ==
root: .  ->  EXISTS
train_images: OASIS\keras_png_slices_train  ->  EXISTS
train_masks : OASIS\keras_png_slices_seg_train  ->  EXISTS
val_images  : OASIS\keras_png_slices_validate  ->  EXISTS
val_masks   : OASIS\keras_png_slices_seg_validate  ->  EXISTS
test_images : OASIS\keras_png_slices_test  ->  EXISTS
test_masks  : OASIS\keras_png_slices_seg_test  ->  EXISTS
== Config summary ==
  seed           : 44
  device         : cuda
  image_size     : 256
  in_channels    : 1
  num_classes    : 4
  base_channels  : 32
  batch_size     : 4
  lr             : 0.001
  epochs         : 50
  amp            : True
  augment        : True
  save_dir       : runs
[info] train size=9664 | batch_size=4 | expected_train_batches=2416 (drop_last=False)
[info]   val size=1120 | batch_size=4 | expected_val_batches=280
Sanity checks passed. Exiting.
```

Training: `python src/train.py --config configs/default.yaml`
After training, at the terminal you should be able to see the result at the of end outputs.

Example outputs
```
[epoch 50] seen_train=9664/9664 (100.0%) | batches=2416
seen_val=1120/1120 (100.0%) | batches=280
[E050] loss=0.0933 | val(mean/min)=0.9756/0.9563 | val_per_class=[1.000 0.956 0.967 0.980] | 111.0s
[viz] curves saved to C:'your path'\PatternAnalysis-2025\recognition\oasis-46374606\runs\curves.png
[TEST] Per-class Dice: 0.9995 0.9603 0.9643 0.9782
[TEST] Mean Dice: 0.9756 | Min Dice: 0.9603
```

And under direct runs/ you should see
```
runs/
  /best.ckpt
  /last.ckpt
  /curves.png
  /history.json
```

Make prediction: `python src\predict.py --ckpt runs\best.ckpt --input OASIS\keras_png_slices_test --output runs\test_eval --overlay`

Run the command above; it will save the predicted masks, colorized masks, overlays, and summary_panel.png and metrics of output result in runs\test_eval.

## Training Curves
![image](curves.png)


## Prediction
![image](summary_panel.png)