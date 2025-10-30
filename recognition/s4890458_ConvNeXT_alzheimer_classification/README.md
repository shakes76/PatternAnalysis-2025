## Alzheimer's Disease Classification using ConvNeXt

Author: Koen Kreijkamp

### Overview
This project implements a binary image classifier for Alzheimer's Disease (AD) vs Normal Control (NC) using a modern ConvNeXt backbone. It is designed to meet the Pattern Analysis report requirements by providing clean modules, a simple dataset loader, a training script with basic fine-tuning, and a minimal evaluation script.

### Problem and Approach
- **Problem**: Classify AD vs NC brain images (2D slices) using supervised learning.
- **Model**: ConvNeXt (from `timm`) as a backbone with a lightweight classifier head.
- **Data layout**: `data/{train|test}/{AD|NC}/*.jpeg`.
- **Goal**: Achieve reasonable accuracy on the held-out test set with reproducible training and evaluation.

### Repository Structure
- `modules.py`: ConvNeXt-based classifier module and factory.
- `dataset.py`: Minimal dataset and default loaders.
- `train.py`: Training loop (Config class, loaders, checkpointing).
- `evaluate.py`: Simple evaluation (accuracy + confusion matrix).
- `checkpoints/`: Saved models (ignored in git on submission upstream).

### Dependencies
- Python 3.9+
- PyTorch, torchvision, timm, Pillow, numpy, scikit-learn

Install (example):
```bash
pip install torch torchvision timm Pillow numpy scikit-learn
```

### Quick Start (First Test)
1) Prepare data folder:
```
recognition/s4890458_ConvNeXT_alzheimer_classification/
  data/
    train/
      AD/  # .jpeg files
      NC/
    test/
      AD/
      NC/
```

2) Train (edit `Config` in `train.py` as needed, then run):
```bash
python train.py
```
This will save checkpoints in `checkpoints/` and print accuracy per epoch.

3) Evaluate (uses `checkpoints/best_model.pth` by default):
```bash
python evaluate.py
```
Outputs overall accuracy, per-class accuracy, and a confusion matrix.

### How It Works (Brief)
1) `AlzheimerDataset` loads images and labels from folder names with standard transforms.
2) `ConvNeXtADClassifier` uses a ConvNeXt backbone (ImageNet pretrained) and a small head to prevent overfitting.
3) Training begins with the backbone frozen (if pretrained), optimizing the head; optional unfreezing for fine-tuning follows.
4) Best model is checkpointed based on validation accuracy for reproducible evaluation.

### Splits and Preprocessing
- Split: Simple folder-based split between `train/` and `test/` to prevent leakage.
- Transforms: Train uses light augmentation (crop/flip/rotation/jitter); test uses resize + normalization.
- Justification: Augmentations improve generalization; standard normalization aligns with pretrained ConvNeXt expectations.

### Reproducibility
- `train.py` sets seeds and deterministic flags.
- Checkpoints and a JSON history are saved to `checkpoints/`.

### Next Steps
- Add learning rate warmup and early stopping.
- Log curves and metrics to a dashboard (e.g., TensorBoard).
- Add a `predict.py` for single-image inference.
