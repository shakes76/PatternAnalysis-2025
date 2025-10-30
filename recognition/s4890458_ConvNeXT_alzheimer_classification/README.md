# **Binary Classification of Alzheimer's Disease Using ConvNeXt**
# Koen Kreijkamp, s4890458

## **Summary**

I implemented a **binary image classifier** for Alzheimer's Disease (AD) versus Normal Control (NC) brain images using a custom **ConvNeXt-Tiny** architecture from scratch. The dataset consists of 2D brain slice images (grayscale converted to RGB) organized in folders by class, and the model uses **ImageNet-style transfer learning** with extensive data augmentation.

### **Implementation Highlights**

**Architecture:**
- Custom ConvNeXt implementation with 4 hierarchical stages (depths [3, 3, 9, 3])
- Progressive channel expansion from 96 → 192 → 384 → 768 across stages
- Total of 19 ConvNeXt blocks with stochastic depth regularization (0.0 → 0.1)
- Modern components: LayerNorm2d, 7×7 depthwise convolutions, inverted bottleneck MLPs, GELU activation

**Training Strategy:**
- AdamW optimizer with OneCycleLR scheduler (5× base LR → 0.1× base LR)
- Mixed precision training with PyTorch AMP for efficiency
- Early stopping with patience=10 epochs
- Class weighting (2× for AD) to address imbalance
- Comprehensive augmentation: random crops, flips, rotations, affine transforms, color jitter, Gaussian blur
- Percentile clipping (1st-99th percentile) for robust intensity normalization

**Key Results:**
- **Test Accuracy**: 78.1%
- **Training Accuracy**: 99.6% (epoch 100)
- **Validation Accuracy**: 99.1% (epoch 100)
- **NC Sensitivity**: 94.3% (4282/4540 true negatives)
- **AD Sensitivity**: 61.5% (2745/4460 true positives)
- Notable generalization gap between validation (99.1%) and test (78.1%) suggests domain shift between train/test distributions

The model demonstrates excellent in-distribution performance but shows room for improvement in generalizing to novel data distributions, which is common in medical imaging applications.

## **Algorithm Description**

The implemented model is based on the ConvNeXt architecture proposed by [Liu et al. (2022)](https://arxiv.org/abs/2201.03545). ConvNeXt modernizes the ConvNet architecture by introducing techniques from Vision Transformers, including **LayerNorm**, **inverted bottlenecks**, **depthwise convolutions**, and **GELU activation**.

### **Core Components**

The custom implementation (`CustomConvNeXtOptemised`) follows a four-stage hierarchical architecture designed to extract multi-scale features from brain images:

#### **1. Stem Layer (Patch Embedding)**

The model begins with a **4×4 convolutional patch embedding** with stride 4, which acts as a spatial downsampling operation. This initial layer:
- Takes a 224×224 input image
- Reduces spatial resolution to 56×56
- Expands channels from 3 (RGB) to 96
- Applies LayerNorm2d immediately after convolution

This patch-based approach is inspired by Vision Transformers, treating the image as a sequence of patches rather than pixel-by-pixel processing.

#### **2. Four-Stage Hierarchical Architecture**

The model employs four stages with progressive downsampling and channel expansion:

| Stage | Spatial Dims | Channels | Block Count | Total Blocks |
|-------|-------------|----------|-------------|--------------|
| Stage 0 | 224 → 56 | 3 → 96 | Stem + 3 | 4 |
| Stage 1 | 56 → 28 | 96 → 192 | 3 | 3 |
| Stage 2 | 28 → 14 | 192 → 384 | 9 | 9 |
| Stage 3 | 14 → 7 | 384 → 768 | 3 | 3 |

Each stage consists of:
1. **Downsampling Layer**: 2×2 convolution with stride 2, preceded by LayerNorm2d
2. **ConvNeXt Blocks**: Variable number of blocks (3, 3, 9, 3 respectively) with increasing channel depth

This hierarchical design allows the network to learn features at multiple scales—local textures in early stages and global structures in later stages.

#### **3. ConvNeXt Block Architecture**

Each ConvNeXt block (`ConvNeXtBlock`) implements a depthwise separable convolution followed by an inverted bottleneck MLP:

**Forward Pass:**
$$H_{out} = H_{in} + \text{DropPath}(\gamma \cdot \text{MLP}(\text{LayerNorm}(\text{DWConv}(H_{in}))))$$

**Step-by-Step:**
1. **Depthwise 7×7 Convolution** (`dwconv`): Applies a 7×7 depthwise-separable convolution with groups=dim, reducing parameters while maintaining a large receptive field (inspired by ViT's patch size)
2. **LayerNorm2d**: Normalizes across channel dimension (C) while preserving spatial information
3. **Inverted Bottleneck MLP**:
   - Pointwise expansion: `Linear(dim → 4×dim)`
   - GELU activation: Introduces non-linearity
   - Pointwise contraction: `Linear(4×dim → dim)`
4. **Gamma Scaling**: Learnable scaling parameter applied element-wise
5. **Stochastic Depth** (`DropPath`): Randomly drops entire blocks during training with probability linearly increasing from 0.0 to 0.1 across the network, providing regularization
6. **Residual Connection**: Adds shortcut to enable gradient flow in deep networks

**Key Design Choices:**
- **7×7 depthwise conv**: Mimics ViT's patch interaction mechanism in convolutional form
- **Inverted bottleneck (expand 4×)**: Increases representational capacity while reducing computational cost
- **GELU activation**: Replaces ReLU, providing smoother gradients (used in ViT/BERT)
- **LayerNorm before MLP**: Improves training stability (ViT-style pre-norm)

#### **4. Classification Head**

The final classification architecture:
- **LayerNorm2d**: Final normalization on stage 3 output
- **Adaptive Average Pooling**: Globally pools feature maps to 1×1 spatial resolution
- **Flatten**: Converts (batch, 768, 1, 1) to (batch, 768)
- **Dropout (0.3)**: Prevents overfitting during training
- **Linear Classifier**: 768-dimensional embedding mapped to 2 classes (AD vs NC)

#### **5. Weight Initialization**

The model uses sophisticated weight initialization strategies:
- **Linear layers**: Truncated normal distribution with std=0.02 (ViT-style)
- **Convolutional layers**: Kaiming normal (He initialization) for proper gradient flow

### **Why ConvNeXt?**

ConvNeXt bridges the gap between traditional CNNs and Vision Transformers by:
1. **Efficiency**: Convolutions are more memory-efficient than self-attention on dense images
2. **Inductive Bias**: Leverages spatial locality priors inherent to vision tasks
3. **Modern Techniques**: Adopts ViT's best practices (LayerNorm, GELU, inverted bottlenecks)
4. **Proven Performance**: Competes with ViT on ImageNet while using fewer resources
5. **Medical Imaging Suitability**: Hierarchical feature extraction is well-suited for capturing multi-scale pathology in brain scans

## **How It Works**

The pipeline consists of three main components:

### **Data Preprocessing** (`dataset.py`)

1. **Percentile Clipping**: Each grayscale brain image is clipped to its 1st-99th percentile range and normalized to 0-255
2. **Grayscale to RGB**: Images are converted to 3-channel RGB to match ImageNet pretraining expectations
3. **Data Augmentation** (training only):
   - Random resized crops (scale 0.9-1.0)
   - Random horizontal flips (p=0.5)
   - Random rotations (±7°)
   - Random affine transformations (translation ±3%, scale ±5%)
   - Color jitter (brightness ±10%, contrast ±15%)
   - Gaussian blur
4. **Normalization**: Images normalized to mean=0.5, std=0.5
5. **Stratified Splitting**: Training set split 80/20 into train/validation, ensuring balanced class distribution

#### **Data Leakage Prevention**
- Train/val split is computed strictly within the training subset; the test set is untouched until final evaluation.
- Distinct transform pipelines: training uses augmentation, validation/test use evaluation-only normalization.
- Early stopping and checkpoint selection rely only on validation metrics, never test results.
- `predict.py` evaluates exclusively on the held-out `test/` directory and does not read from `train/`.

### **Training** (`train.py`)

1. **Hyperparameter Configuration**: 
   - Learning rate: 1e-4 with AdamW optimizer
   - Weight decay: 1e-5
   - Batch size: 32
   - Mixed precision training with PyTorch AMP
2. **OneCycleLR Scheduler**: Cosine annealing from 5× base LR down to 1e-4× base LR over 100 epochs
3. **Early Stopping**: Monitors validation accuracy with patience=10 epochs
4. **Class Weighting**: AD class weighted 2.0× vs NC 1.0× to address class imbalance
5. **Checkpointing**: Best model saved based on validation accuracy

### **Evaluation** (`predict.py`)

1. Load the best checkpoint
2. Evaluate on held-out test set
3. Compute accuracy and confusion matrix
4. Report final metrics

## **Model Details**

### **In `modules.py`**

- **LayerNorm2d**: Custom 2D layer normalization across channel dimension for 4D tensors
- **DropPath**: Stochastic depth module for regularization during training
- **ConvNeXtBlock**: Core building block with depthwise separable convolutions and inverted bottleneck MLP
- **CustomConvNeXtOptemised**: Complete model with depth configuration [3, 3, 9, 3] and dims [96, 192, 384, 768]
- **Weight Initialization**: Truncated normal for linear layers (std=0.02), Kaiming normal for conv layers

### **In `dataset.py`**

- **Percentile Clipping**: Addresses varying intensity ranges across brain scan protocols
- **Stratified Splitting**: Uses `sklearn` for balanced class distribution in train/val splits
- **Recursive File Scanning**: Handles nested directory structures for flexibility
- **Robust Loading**: Fallback to blank image on corruption

### **In `train.py`**

- **Mixed Precision Training**: Reduces memory usage and speeds training with `autocast` and `GradScaler`
- **AdamW Optimizer**: Better weight decay handling than standard Adam
- **OneCycleLR**: Aggressive learning rate schedule for faster convergence
- **Early Stopping**: Prevents overfitting when validation plateaus

## **Usage**

1. Ensure your environment has a GPU (CUDA-capable)
2. Install dependencies:
```bash
pip install torch torchvision timm Pillow numpy scikit-learn
```

3. Organize your data in the following structure:
```
data/
  train/
    AD/   # .jpeg/.jpg files
    NC/
  test/
    AD/
    NC/
```

4. Train the model:
```bash
python train.py --data_dir data --epochs 100 --batch_size 32
```

This will:
- Save the best model to `checkpoints/best_model.pth`
- Generate training curves in `checkpoints/training_curves.png`
- Export training history to `checkpoints/training_history.json`

5. Evaluate the model:
```bash
python predict.py --data_dir data --ckpt checkpoints/best_model.pth
```

Outputs include overall accuracy and a confusion matrix.

## **Dependencies**

- **Python**: 3.9 or higher
- **PyTorch**: 2.0 or higher
- **torchvision**: 0.15 or higher
- **NumPy**: 1.20 or higher
- **scikit-learn**: 1.0 or higher
- **Pillow**: 8.0 or higher
- **OpenCV**: For image preprocessing in ADNIDataset

## **Results**

Results of the training on the last 10 epochs:

$$
\begin{array}{|c|c|c|c|c|}
\hline
\text{Epoch} & \text{Train Loss} & \text{Val Loss} & \text{Train Acc (\%)} & \text{Val Acc (\%)} \\
\hline
91 & 0.1276 & 0.0467 & 99.54 & 99.12 \\
92 & 0.1278 & 0.0467 & 99.49 & 99.05 \\
93 & 0.1268 & 0.0451 & 99.53 & 99.14 \\
94 & 0.1282 & 0.0462 & 99.49 & 99.14 \\
95 & 0.1271 & 0.0458 & 99.55 & 99.16 \\
96 & 0.1256 & 0.0463 & 99.67 & 99.14 \\
97 & 0.1282 & 0.0461 & 99.48 & 99.09 \\
98 & 0.1259 & 0.0460 & 99.60 & 99.12 \\
99 & 0.1274 & 0.0463 & 99.54 & 99.12 \\
100 & 0.1260 & 0.0461 & 99.64 & 99.12 \\
\hline
\end{array}
$$

**Final Test Set Results:**

$$
\text{Test Accuracy: } 0.781
$$

$$
\begin{array}{|c|c|c|}
\hline
\text{Confusion Matrix} & \text{Predicted NC} & \text{Predicted AD} \\
\hline
\text{True NC} & 4282 & 258 \\
\text{True AD} & 1715 & 2745 \\
\hline
\end{array}
$$

**Analysis:**

- **Training Accuracy**: 99.64%, indicating strong fit to training data
- **Validation Accuracy**: 99.12%, demonstrating excellent generalization within the train/val split
- **Test Accuracy**: 78.1%, showing some generalization gap
- **Confusion Matrix**:
  - NC Sensitivity: 4282/(4282+258) = 94.3%
  - AD Sensitivity: 2745/(2745+1715) = 61.5%
  - AD class shows higher false negative rate (1715 false negatives), suggesting difficulty in detecting AD cases

## **Visualisation**

The training pipeline generates a curve plot showing loss and accuracy over epochs:

![training_curves.png](checkpoints/training_curves.png)

*Figure 1: Training and validation curves over 100 epochs*

The plot shows steady convergence with both training and validation metrics improving throughout training. The validation accuracy plateaus around epoch 90, indicating the early stopping mechanism was effective in preventing overfitting.

## **Discussion**

### **Strengths**
1. **Modern Architecture**: ConvNeXt benefits from Vision Transformer-inspired design choices while maintaining efficient convolutional operations
2. **Extensive Augmentation**: Data augmentation helps the model generalize to different acquisition protocols and patient positioning
3. **Robust Preprocessing**: Percentile clipping normalizes intensity variations across different scanner protocols
4. **Class Weighting**: 2× weight on AD class helps address class imbalance in the dataset

### **Limitations**
1. **Generalization Gap**: 78.1% test accuracy is significantly lower than 99.1% validation accuracy, suggesting potential overfitting to the validation distribution or domain shift between train and test sets
2. **AD Detection**: AD class has higher false negatives (1715 vs 258 for NC), indicating difficulty in distinguishing early-stage AD from normal brain scans
3. **Architecture Simplicity**: ConvNeXt-Tiny may lack capacity for complex pathological features
4. **No External Validation**: Results not validated on an independent dataset

### **Future Improvements**
1. **Larger Model**: Try ConvNeXt-Small or ConvNeXt-Base for increased capacity
2. **Ensemble Methods**: Combine multiple models for improved robustness
3. **Domain Adaptation**: Techniques to reduce train/test distribution shift
4. **Attention Mechanisms**: Incorporate spatial attention to focus on brain regions most affected by AD
5. **Multi-modal Data**: Incorporate demographic or clinical features alongside imaging data

## **Conclusion**

The custom ConvNeXt implementation achieved reasonable performance (78.1% test accuracy) for binary AD/NC classification on brain imaging data. The model demonstrates strong in-distribution performance but shows a generalization gap between validation and test sets. Class imbalance and the subtle nature of early AD-related changes contribute to higher false negative rates in the AD class. Future work should focus on reducing overfitting and improving AD detection sensitivity through architectural improvements, stronger regularization, and potentially multi-modal data integration.

## **Reproducibility**

All random operations use a fixed seed (42 by default) for reproducibility:
- PyTorch random number generators
- NumPy random operations
- Python random module
- CUDA deterministic algorithms

The exact seed can be specified via the `--seed` argument in `train.py`.
