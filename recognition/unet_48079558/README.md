# OASIS Brain MRI segmentation with Improved UNet
This project implements a deep learning pipeline for brain tissue segmentation using an Improved UNet Architecture with Attention Gates and Residual Connections on OASIS brain dataset. Brain tissue segmentation is usually a time-consuming and subjective task. Automated segmentation offers efficiency and consistency, aiding medical professionals in their research and diagnosis.

## How it works
A standard UNet model involves an encoder path which progressively downsamples the original 256x256 image through five stages, each extracting abstract features of the data. At the bottleneck, the most features are captured at a 16x16 resolution. The decoder path then upsamples the extracted features back to the original resolution. The model outputs the segmentation class probability of each pixel, the most confident class is picked for the final prediction.

Improving on this base model, attention gates are applied to skip connections to focus the training on relevant regions, suppressing irrelevant features. The existence of these residual connections also addresses issues of vanishing gradient and allowing deeper neural networks. 

The loss function combined dice coefficient and cross-entropy at a weight of 70/30 respectively, this weighting was chosen as it yielded good results after experimentation. However, dice per class is considered throughout evaluation as the target is a coefficient of at least 0.9.

![Improved UNet Architecture](assets/improved_unet_architecture.png)
Above figure from this [study](https://www.mdpi.com/2075-4418/13/3/576) visualises the UNet architecture with its encoder/decoder path and residual connections.

## Setup
Training and coding was done with Python 3.13 on an M1 Pro and made heavy use of the PyTorch library. To train the model, set up a Python virtual environment and pip install the requirement.txt, ensure OASIS data is in ./OASIS (more note below) then run train.py. Once the model finishes its training, predict.py can be run to visualise its output.
```bash
# Create virtual environment
python -venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train model (ensure data is in ./OASIS)
python train.py

# Run prediction
python predict.py
```

### Dataset structure
The OASIS data should be structured as follows:
```
OASIS/
├── keras_png_slices_train/          # Training images (case_*.png)
├── keras_png_slices_seg_train/      # Training masks (seg_*.png)
├── keras_png_slices_validate/       # Validation images (case_*.png)
├── keras_png_slices_seg_validate/   # Validation masks (seg_*.png)
├── keras_png_slices_test/           # Test images (case_*.png)
└── keras_png_slices_seg_test/       # Test masks (seg_*.png)
```
Note the OASIS data used was already split into training, testing and validation sets as shown, and all images were already 256x256 grayscale so no special transformation or validation was required.

### Pre-processing
All raw images were normalised to the range of 0 to 1 and segmentation masks are mapped from grayscale to class indices [0, 3].

### Configuration
Training was conducted with the following configurations, they can be modified in train.py.
```
DATA_ROOT = './OASIS'
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = .001
WEIGHT_DECAY = .00001
PATIENCE = 10  # for early stopping
SAVE_DIR = './checkpoints'
```
Additionally, standard AdamW optimiser with cosine annealing learning rate scheduler was used.

## Results
Training the model on an M1 Pro was very time-consuming with its limited GPU resources. Therefore, epoch was limited to 5 for the graphs below. Despite this limitation, the model reached the target dice after the first epoch, with a final minimum dice of 0.96. There was one training attempt that reached epoch 12 and it was shown that the model stopped improving after around epoch 6, but this session had to be prematurely terminated so no graphs were generated, the terminal output can be seen in [output.txt](./assets/output.txt).
### Training curve
![best prediction](./assets/training_curves.png)
### Best prediction
![best prediction](./assets/best_prediction.png)
### Worst prediction
![best prediction](./assets/worst_prediction.png)
### Probability map for random sample
Model is fairly confident for larger areas of homogenous tissue and less confident around edges.
![best prediction](./assets/probability_maps.png)
