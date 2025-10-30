# 2D OASIS Brain Dataset with UNet
The first stage I am aiming to solve the 2D OASIS brain data set with **improved UNet**.

If possbile I will then try to solve the 3D dataset with the 3D improved UNet.

Aims: The goal for 2D OASIS problem should have all labels with a minimum Dice similarity coefficient of 0.9 on the test set.

The src fold has been created with required files:
- modules.py
- dataset.py
- train.py
- predict.py
- README.MD

The configs fold has been created with basic configs in `default.yaml`.

Basic configuration check: `python src/train.py --config configs/default.yaml --dry-run`

Except Result:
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
  device         : cuda is avaliable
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
  bilinear       : True
  batch_size     : 4
  lr             : 0.001
  epochs         : 50
  amp            : True
  augment        : True
  save_dir       : runs
Sanity checks passed. Exiting.
```


## Design Overview
The first idea is to build up a normal UNet with all functions processed successfuly and then make improvements on its original strucutre.
-> Encoder (Downsample: DoubleConv + MaxPool ×4; channels 32→64→128→256→512)
-> Bottleneck (DoubleConv @512)
-> Decoder (Upsample: TransposedConv ×4 + skip concat; channels 512→256→128→64→32)
-> OutConv 1×1 -> Logits (num_classes)

- Double Convolution: `3×3 Conv → Normalization → ReLU → 3×3 Conv → Normalization → ReLU`; use `padding=1` to keep H/W unchanged and capture local patterns.
- Downsampling (encoder): `MaxPool 2×2 → Double Convolution`; extracts higher-level semantics and expands the effective receptive field.
- Upsampling (decoder): `2D Transposed Convolution → Concatenate (skip) → Double Convolution`; restores spatial detail while fusing encoder features.
- Output projection: `1×1 Conv → num_classes`; maps features to per-class logits.
- Inference activations: multi-class → `softmax`; binary → `sigmoid` (+ threshold).


## Channel Plan & Spatial Scales
- Encoder (channels ↑, resolution ↓): `32 → 64 → 128 → 256 → 512`
- Decoder (channels ↓, resolution ↑): `512 → 256 → 128 → 64 → 32`
- Skip connections: at each decoder level, concatenate (along channels) with the encoder feature map of the same spatial size before the Double Convolution.
- Size alignment: ensure input H/W are divisible by `2^4=16` (for four pools), or crop/resize so encoder–decoder sizes match.

### modules.py
It involves a baseline 2D UNet (encoder - decoder with skip connections).


### src/dataset.py
It involves a dataloader for train/val/test by paired their image-mask by filename stem. It preprocessing the images into [H x W], and normalize image intensities. The train is shuffled and used for optimization, val/test are used for evaluation only.


### src/train.py
It runs a 2D Unet training loop with CE + Dice loss and optimizer adamW (optional amp on cuda). The device is auto select with CUDA -> MPS -> CPU. It reads YAML config, logs per-epoch metrics, and saves best.ckpt by validation min-Dice.


### src/predict.py
Loads the train.py checkpoint to restore the UNet and perform batch inference, producing semantic segmentation masks.

# Improvement