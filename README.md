# Task: Segment the 2D OASIS brain data set with an Improved UNet

#### Marcus Baulch 47445464

## Overview
This project implements a medical image segmentation pipeline using an improved U-Net architecture to segment brain MRI scans from the OASIS (Open Access Series of Imaging Studies) dataset. The model identifies and delineates brain structures by predicting pixel-wise segmentation masks for 2D brain MRI slices.

## Dataset and Preprocessing
This task makes use of the 2D OASIS brain data set. Both the images and masks were resized from 256x256 pizels to 128x128. They also have been converted for Python Image Library format to tensors and DataLoaders.
The segmentation masks are converted to grayscale. 
Images use bilinear interpolation for smooth resizing. 
Masks use nearest-neighbour interpolation to preserve discrete label values, and they are also connverted to binary format.

## Results

## Hardware + Runtime