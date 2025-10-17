import torch
from torch.utils.data import Dataset


class AdniSlicesDataset(Dataset):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Not implemented yet")

    def __len__(self):
        raise NotImplementedError("Not implemented yet")

    def __getitem__(self, index):
        raise NotImplementedError("Not implemented yet")
