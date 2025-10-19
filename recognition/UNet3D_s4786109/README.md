# Segmenting the Prostate 3D data set with the 3D Improved UNet3D

## Task Description
Magnetic Resonance Imaging (MRI) provides detailed 3D volumetric representations of human anatomy, which are essential for medical diagnosis, treatment planning, and research. However, while manual segmentation by experts is still considered the gold standard, it is time-consuming, subjective, and prone to inter-observer variability.

This repository provides a PyTorch implementation of a 3D U-Net model for semantic segmentation of MRI images. The model aims to accurately segment 3D MRI scans by assigning each voxel in an MRI volume to a specific class. This implementation helps automate the segmentation process described above. It is specifically designed for a downsampled 3D prostate dataset but can be applied to a variety of medical imaging tasks.

## How it work
The proposed solution is based on the 3D U-Net architecture, further improved with additional residual connections. This model extends the original U-Net by using 3D convolutional layers to capture spatial information across MRI volumes, making it highly effective for medical image segmentation tasks.

The model consists of two main parts:
Encoder (Contracting Path)
The encoder progressively reduces the spatial dimensions of the input while increasing the feature depth. It uses 3D convolutional layers, instance normalization (batch normalization was considered but discarded due to the small batch size; see the Training Process section), and nonlinear activations such as LeakyReLU, followed by 3D max-pooling for downsampling. Throughout this process, the encoder extracts hierarchical features from the MRI volumes.

Decoder (Expanding Path)
The decoder reconstructs the segmentation mask by upsampling the feature maps back to the original input resolution. Skip connections from the encoder layers are concatenated to the corresponding decoder layers, ensuring the preservation of spatial information that might otherwise be lost during downsampling.

The model uses ResNet-style blocks throughout the encoder and decoder. These blocks help stabilize training and allow the network to effectively capture complex structures within the volumes, resulting in more accurate segmentation and smoother gradient flow.

Training process was conducted with following
- Hardware: NVIDIA A100 (Google Colab)
- Optimizer: AdamW, learning rate = 1e-3
- Epochs: 16 (no early stopping)
- Batch size: 2 (chosen for faster training on downsampled data; instance normalization was preferred over batch normalization due to the small batch size)
- Loss function: Cross-entropy + Dice similarity score
- torch rudnn benchmark was used in assistance
- Learning rate scheduler uses cosine curve to adjusts the learning rate

## Visualisation
Below are visualizations of the segmentation process by the model.
Two types of images are produced, the first set are segmentation of a given slice from an MRI scan, this includes Axial, Coronal, and Sagittal, which are three planes of the body. The second set are segmentation of different slices for Axial, showing detailed segmentation. 

![Original Image 1](./output_sample/triplanar_gt.png)
![Prediction Image 1](./output_sample/triplanar_pred.png)

![Original Image 2](./output_sample/montage_gt.png)
![Prediction Image 2](./output_sample/montage_pred.png)


## Dependencies
Refers to requirements.txt for external libraries.


## Reproducibility
Seeds were set for reproducibility.
To reproduce the result, ensure the same data splitting, hyperparameters, and other components as specified in the training code. 

Data should be placed within data folder and named semantic_MRs / semantic_labels_only.
Trained model will be placed within model folder and named model.pth for loading/saving model weights. The direct location will be sourced when prediction was performed.

Data used for this repository is sourced from https://doi.org/10.25919/45t8-p065

## Example input and output

### Input
The input to the model is a batch of MRI images in NIfTI format. 
Example format: B006_Week0_LFOV.nii.gz

### Output
The algorithm outputs a 3D segmentation mask, where each voxel is assigned a class label.
Example output: Refers to visualization

## Preprocessing

### Dataset
The first stage of pre-processing was applied to dataset. For the given MRI volumes, normalization was applied at the start for consistent distribution scale accross the dataset. Then, it is resized to a target resolution for later processing. Additionally, cropping and padding was used to further align to target scale. Finally, data augmentation will be applied specifically for training data, this increase the diversity of data, which helps prevent overfitting and increase ability of generalizing to unseen data especially for real-world not preprocessed/cleaned dataset.

### Data Splitting
The dataset was split into 
80% traning data
10% validation data
10% testing data
To ensure sufficient data for training while providing accurate validation/test result.

## Results
Training Results
The 3D improved U-Net model was trained for 16 epochs. 
Important information in summary was cliped as following:

Epoch 1/16: 100%|██████████| 84/84 [05:46<00:00,  4.13s/it, loss=0.4247]
Train loss: 0.4247 | Val loss: 0.2609 | Val Dice (mean,no-bg): 0.4525
Val Dice per class (no-bg): [9.501e-01 7.307e-01 5.816e-01 0.000e+00 3.000e-04]

Epoch 2/16: 100%|██████████| 84/84 [05:04<00:00,  3.62s/it, loss=0.2137]
Train loss: 0.2137 | Val loss: 0.1539 | Val Dice (mean,no-bg): 0.5254
Val Dice per class (no-bg): [0.9649 0.8245 0.8004 0.0361 0.0012]

Epoch 3/16: 100%|██████████| 84/84 [05:08<00:00,  3.67s/it, loss=0.1474]
Train loss: 0.1474 | Val loss: 0.1132 | Val Dice (mean,no-bg): 0.6523
Val Dice per class (no-bg): [0.9722 0.8709 0.8519 0.3075 0.2588]

Epoch 4/16: 100%|██████████| 84/84 [05:07<00:00,  3.66s/it, loss=0.1080]
Train loss: 0.1080 | Val loss: 0.0886 | Val Dice (mean,no-bg): 0.7988
Val Dice per class (no-bg): [0.9765 0.8803 0.8824 0.5827 0.6722]

Epoch 5/16: 100%|██████████| 84/84 [05:16<00:00,  3.77s/it, loss=0.0992]
Train loss: 0.0992 | Val loss: 0.0820 | Val Dice (mean,no-bg): 0.7454
Val Dice per class (no-bg): [0.9775 0.8917 0.9105 0.5679 0.3795]

Epoch 6/16: 100%|██████████| 84/84 [05:14<00:00,  3.75s/it, loss=0.0872]
Train loss: 0.0872 | Val loss: 0.0706 | Val Dice (mean,no-bg): 0.8611
Val Dice per class (no-bg): [0.9805 0.9019 0.9284 0.7108 0.784 ]

Epoch 7/16: 100%|██████████| 84/84 [05:06<00:00,  3.65s/it, loss=0.0765]
Train loss: 0.0765 | Val loss: 0.0656 | Val Dice (mean,no-bg): 0.8884
Val Dice per class (no-bg): [0.9819 0.9111 0.9322 0.7967 0.8199]

Epoch 8/16: 100%|██████████| 84/84 [05:08<00:00,  3.67s/it, loss=0.0696]
Train loss: 0.0696 | Val loss: 0.0623 | Val Dice (mean,no-bg): 0.8989
Val Dice per class (no-bg): [0.9825 0.9114 0.9437 0.8205 0.8365]

Epoch 9/16: 100%|██████████| 84/84 [05:14<00:00,  3.75s/it, loss=0.0689]
Train loss: 0.0689 | Val loss: 0.0604 | Val Dice (mean,no-bg): 0.9028
Val Dice per class (no-bg): [0.9827 0.9122 0.9408 0.8342 0.8439]

Epoch 10/16: 100%|██████████| 84/84 [05:11<00:00,  3.71s/it, loss=0.0627]
Train loss: 0.0627 | Val loss: 0.0591 | Val Dice (mean,no-bg): 0.8993
Val Dice per class (no-bg): [0.9833 0.9161 0.9362 0.8345 0.8266]

Epoch 11/16: 100%|██████████| 84/84 [05:07<00:00,  3.66s/it, loss=0.0623]
Train loss: 0.0623 | Val loss: 0.0579 | Val Dice (mean,no-bg): 0.9062
Val Dice per class (no-bg): [0.9835 0.9174 0.9471 0.8324 0.8508]

Epoch 12/16: 100%|██████████| 84/84 [05:00<00:00,  3.58s/it, loss=0.0586]
Train loss: 0.0586 | Val loss: 0.0551 | Val Dice (mean,no-bg): 0.9127
Val Dice per class (no-bg): [0.9843 0.919  0.9486 0.8541 0.8573]

Epoch 13/16: 100%|██████████| 84/84 [05:04<00:00,  3.63s/it, loss=0.0571]
Train loss: 0.0571 | Val loss: 0.0544 | Val Dice (mean,no-bg): 0.9129
Val Dice per class (no-bg): [0.9844 0.9209 0.9492 0.8494 0.8608]

Epoch 14/16: 100%|██████████| 84/84 [05:03<00:00,  3.61s/it, loss=0.0569]
Train loss: 0.0569 | Val loss: 0.0534 | Val Dice (mean,no-bg): 0.9127
Val Dice per class (no-bg): [0.9847 0.9214 0.9469 0.86   0.8507]

Epoch 15/16: 100%|██████████| 84/84 [05:11<00:00,  3.71s/it, loss=0.0552]
Train loss: 0.0552 | Val loss: 0.0531 | Val Dice (mean,no-bg): 0.9150
Val Dice per class (no-bg): [0.9848 0.9219 0.9491 0.8594 0.8596]

Epoch 16/16: 100%|██████████| 84/84 [05:27<00:00,  3.90s/it, loss=0.0559]
Train loss: 0.0559 | Val loss: 0.0529 | Val Dice (mean,no-bg): 0.9157
Val Dice per class (no-bg): [0.9848 0.9221 0.9493 0.8613 0.8612]

Test loss: 0.0511
Test Dice per class (no-bg): [0.985  0.9269 0.9588 0.8529 0.8661]
Test Dice (mean,no-bg): 0.9180

In summary, a dice similarity score greater than 0.7 for each class is obtained at 6th epoch. 

