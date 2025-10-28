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

## Design Overview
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


# Improvement