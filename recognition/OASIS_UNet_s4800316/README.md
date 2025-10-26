# UNet for Brain MRI Segmentation (OASIS Dataset)

Student ID: s4800316

Name: Ryu Otsu

## Overview
This project implements a **U-Net** convolutional neural network to perform **brain tissue segmentation** on MRI scans from the **OASIS** dataset. The goal is to automatically predict binary brain masks that separate brain tissue from the background. This task is a fundamental step in neuroimaging analysis, used for volumetric measurements, disease progression tracking, and medical diagnosis support.

## How It Works
U-Net is an **encoder-decoder** architecture designed for biomedical image segmentation.  
- The **encoder** compresses the input image into abstract features using convolution and max-pooling.  
- The **decoder** upsamples these features, combining them with earlier encoder activations via **skip connections** to preserve spatial information.  
- The network outputs a probability map where each pixel represents the likelihood of belonging to the brain region.  
A threshold (typically 0.5) is applied to obtain the **binary mask**.

The model is trained using a **combined BCE (Binary Cross Entropy) and Dice loss**, ensuring both pixel-level accuracy and overlap similarity.  

## Preprocessing
Each MRI slice was:
1. **Resized** to 128×128 pixels to standardize input size and reduce computation.  
2. **Normalized** to [0,1] intensity range for stable learning.  
3. **Converted** to grayscale (1-channel).  
4. **Data split**:  
   - Data splits were provided as part of the dataset (≈85/10/5) and used as-is for fair comparison and consistency with previous work.
   - Ensures generalization and unbiased evaluation across unseen data.  
   
This setup follows standard practice in medical imaging segmentation (Ronneberger et al., 2015; OASIS dataset documentation).

## Model Performance
The model acheived these results on test set.
- Mean Dice on Test Set: 0.9883
- Samples with Dice >= 0.90: 544
- Samples with Dice <  0.90: 0

## Visualisations
Below are examples of the model’s input and outputs, as well as training performance curves.

### Example Predictions
![prediction_1](./outputs/prediction_1.png)
![prediction_2](./outputs/prediction_2.png)
![prediction_3](./outputs/prediction_3.png)
![prediction_4](./outputs/prediction_4.png)
![prediction_5](./outputs/prediction_5.png)

### Training Curves
![training_curves](./outputs/training_curves.png)  
*Left: BCE+Dice Loss. Right: Dice Coefficient.*

The training loss steadily decreases, and Dice similarity exceeds 0.98 on validation data, indicating strong segmentation accuracy.

## Dependencies
The model was implemented in **Python 3.10** with **PyTorch**.  

### Installation Commands
```bash
conda create -n a3 python=3.10
conda activate a3
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install numpy matplotlib Pillow tensorboard
```

## Example Usage
Example SLURM submission script for running the model on an HPC cluster:
```python
#!/bin/bash
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --job-name=easy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=oasis.out
#SBATCH --error=oasis.err

source /home/Student/s4800316/.bashrc

conda activate a3

python train.py
```
This script requests one A100 GPU, allocates 8 CPU cores, and runs the prediction script for up to 2 hours, saving logs to predict.out and predict.err.

---

*References:*  
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*  
