import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
import cv2

def rgb_to_lab(img):
    lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
    L = lab[:,:,0:1] / 255.0
    # Fix ab normalization: center around 0 with range [-1, 1]
    ab = (lab[:,:,1:] - 128.0) / 128.0
    return L, ab

class COCODataset(Dataset):
    def __init__(self, root, split="train"):
        self.root = os.path.join(root, split)
        self.files = [os.path.join(self.root, f) for f in os.listdir(self.root) if f.endswith(".jpg")]
        self.transform = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.CenterCrop(128)
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        img = self.transform(img)
        L, ab = rgb_to_lab(img)
        L = torch.tensor(L).permute(2,0,1).float()
        ab = torch.tensor(ab).permute(2,0,1).float()
        return L, ab
