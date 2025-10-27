import os
import torch
import torch.nn as nn

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001
IMAGE_SIZE = (128,128)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
