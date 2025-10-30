# 2D Improved UNet
The first stage I am aiming to solve the 2D OASIS brain data set with **improved UNet**. If possible I will then try to solve the HipMRI Study/3D Data.

**Aims:** Segment the 2D OASIS brain dataset with an **improved U-Net**, targeting **minimum per-class Dice ≥ 0.90 on the test set**.
And if time permits, I will extend to HipMRI/3D.

## Design Overview
The first idea is to build up a baseline UNet with skip connections. And then make improvements on its original structure.

**Architecture:**
- Downsampling (encoder): `MaxPool 2×2 → Double Convolution 32→64→128→256→512`; extracts higher-level semantics and expands the effective receptive field.
  - Double Convolution: `3×3 Conv → Normalization → ReLU → 3×3 Conv → Normalization → ReLU`; use `padding=1` to keep H/W unchanged and capture local patterns (input H/W ideally divisible by `16` for four pools).
- Upsampling (decoder): `2D Transposed Convolution (2×2) → Concatenate (skip) → Double Convolution 512→256→128→64→32`; restores spatial detail while fusing encoder features (ensure skip tensors align via resize/crop if needed).
- Bottleneck: `DoubleConv @512`; aggregates deepest context before decoding.
- Outconv (Head): `1×1 Conv → num_classes`; outputs per-pixel logits without changing spatial resolution.
- Inference activations: multi-class → `softmax`; binary → `sigmoid` (+ threshold).

**Loss (baseline):** Cross-Entropy + Soft Dice per class, averaged.
- Multi-class logits → softmax for Dice term.
- Ignore pixels with value 255 in both CE and Dice masks.

### Improvement (Implemented in src/modules.py)
- Residual blocks: Replace DoubleConv with a residual block which improves gradient flow and boundary consistency.
* Instance Normalization: Swap BatchNorm for InstanceNorm. It makes the training process more stable.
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

## Project Structure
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
│   ├── preds/ (images/metrices/summary panel)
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
├── metrics.csv (saves my local output prediction result, it can be found in runs/preds after running)
```

After downloading the dataset, create a dataset folder and name it **OASIS**. (If you rename the dataset folder, also update paths in `configs/default.yaml`.)
```
train_images: "OASIS/keras_png_slices_train"
train_masks:  "OASIS/keras_png_slices_seg_train"
val_images:   "OASIS/keras_png_slices_validate"
val_masks:    "OASIS/keras_png_slices_seg_validate"
test_images:  "OASIS/keras_png_slices_test"
test_masks:   "OASIS/keras_png_slices_seg_test"
```

The `configs` folder has contains basic configurations in `default.yaml`.


# Commands to Run
All the commands are required to run at the root directory. `\PatternAnalysis-2025\recognition\oasis-46374606>`

Config sanity check (path & shape): `python src/train.py --config configs/default.yaml --dry-run`

**Example outputs:**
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
---

Before training, you should create a `runs` folder follow the same structure above.

Training: `python src/train.py --config configs/default.yaml`

**Example outputs**
```
[E050] loss=0.0918 | val(mean/min)=0.9758/0.9566 | val_per_class=[1.000 0.957 0.967 0.980] | 125.5s
[viz] curves saved to C:'Your path'\recognition\oasis-46374606\runs\curves.png
[TEST] Per-class Dice: 0.9995 0.9613 0.9666 0.9797
[TEST] Mean Dice: 0.9767 | Min Dice: 0.9613
```

It will saves a checkpoint in directory runs, and you should be able to see:
```
runs/
  /best.ckpt
  /curves.png
  /history.json
```
**You need create a runs folder to save the checkpoint for predict.** Due to some errors, I am uable to create an empty `runs` folder and upload into Github.

---

One time evaluation: `python src\train.py --config configs\default.yaml --ckpt runs\best.ckpt`
Load the existing checkpoint (runs\best.ckpt) and run a one-shot evaluation.

Example outputs
```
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
[info]   val size=1120   | batch_size=4 | expected_val_batches=280
Per-class Dice: 0.9995 0.9613 0.9666 0.9797
Mean Dice: 0.9767 | Min Dice: 0.9613
```

---

Prediction: `python src\predict.py --ckpt runs\best.ckpt --input OASIS\keras_png_slices_test --output runs\preds --overlay`

This command saves the predicted masks, colorized masks, and overlay visualizations to runs\preds. It also writes summary_panel.png and the evaluation metrics into runs\preds.

**Example outputs**
```
[eval] using GT dir: OASIS\keras_png_slices_seg_test
Saved outputs to: C:\'Your path'\PatternAnalysis-2025\recognition\oasis-46374606\runs\preds
Summary panel saved to: C:'Your path'\PatternAnalysis-2025\recognition\oasis-46374606\runs\preds\summary_panel.png
[eval] per-class dice: c0=0.9995, c1=0.9682, c2=0.9668, c3=0.9800
[eval] mean_dice=0.9786  min_dice=0.9668
[eval] metrics saved to: C:'Your path'\PatternAnalysis-2025\recognition\oasis-46374606\runs\preds\metrics.csv
```
---

## Training Curves
![image](curves.png)


## Prediction
![image](summary_panel.png)


## Segmentation Results (OASIS 2D) on Test

| Metric          | Value     |
|-----------------|----------:|
| Class 0 Dice    | 0.999532  |
| Class 1 Dice    | 0.968188  |
| Class 2 Dice    | 0.966822  |
| Class 3 Dice    | 0.979989  |
| **Mean Dice**   | **0.978633** |
| **Min Dice**    | **0.966822** |


## Dependency
- matplotlib              3.10.1
- numpy                   2.1.3
- opencv-python           4.12.0.88
- PyYAML                  6.0.3
- torch                   2.6.0+cu124
- torchaudio              2.6.0+cu124
- torchvision             0.21.0+cu124

Commands if needed:
```
pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" "torchaudio==2.6.0+cu124" "matplotlib==3.10.1" "numpy==2.1.3" "opencv-python==4.12.0.88" "PyYAML==6.0.3"
```