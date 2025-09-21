import os
import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm

# Convert RGB to LAB and extract ab channels
def rgb_to_lab(img):
    lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
    L = lab[:,:,0:1] / 255.0
    ab = lab[:,:,1:] / 128.0
    return L, ab

# Run KMeans on subset of dataset
def run_kmeans(dataset_path, num_tokens=16, subset_size=5000, save_path="color_tokens.npy"):
    files = [os.path.join(dataset_path,f) for f in os.listdir(dataset_path) if f.endswith(".jpg")][:subset_size]
    ab_list = []

    for f in tqdm(files, desc="Processing images for KMeans"):
        img = Image.open(f).convert("RGB").resize((128,128))
        _, ab = rgb_to_lab(img)
        ab_list.append(ab.reshape(-1,2))

    ab_data = np.concatenate(ab_list, axis=0)
    print("Running KMeans on pixels:", ab_data.shape)
    kmeans = KMeans(n_clusters=num_tokens, random_state=0, verbose=1).fit(ab_data)
    tokens = kmeans.cluster_centers_
    np.save(save_path, tokens)
    print("Saved color tokens to", save_path)
    return tokens

# Load saved tokens
def load_tokens(path="color_tokens.npy"):
    import torch
    tokens = np.load(path)
    return torch.tensor(tokens, dtype=torch.float32)

if __name__ == "__main__":
    dataset_path = "./data/coco/train"
    run_kmeans(dataset_path, num_tokens=32, subset_size=20000, save_path="tokens/color_tokens.npy")