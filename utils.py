import torch
import os
import matplotlib.pyplot as plt
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

def save_checkpoint(G,D,opt_G,opt_D,epoch,cfg):
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.save({
        "G": G.state_dict(),
        "D": D.state_dict(),
        "opt_G": opt_G.state_dict(),
        "opt_D": opt_D.state_dict(),
        "epoch": epoch
    }, f"{cfg.checkpoint_dir}/ckpt_{epoch}.pth")

def compute_metrics(G, loader, device="cuda"):
    G.eval()
    psnr_vals, ssim_vals = [], []
    with torch.no_grad():
        for L, ab in loader:
            L, ab = L.to(device), ab.to(device)
            pred_ab = G(L)
            pred_img = torch.cat([L, pred_ab],1).cpu().numpy().transpose(0,2,3,1)
            gt_img = torch.cat([L, ab],1).cpu().numpy().transpose(0,2,3,1)
            for i in range(pred_img.shape[0]):
                # For LAB color space: L in [0,1], ab in [-1,1]
                # Calculate dynamic range based on actual min/max values
                img_min = min(gt_img[i].min(), pred_img[i].min())
                img_max = max(gt_img[i].max(), pred_img[i].max())
                data_range = img_max - img_min
                
                # Add small epsilon to prevent divide by zero in PSNR
                if data_range == 0:
                    data_range = 1e-10
                
                p = psnr(gt_img[i], pred_img[i], data_range=data_range)
                s = ssim(gt_img[i], pred_img[i], multichannel=True, channel_axis=2, data_range=data_range)
                psnr_vals.append(p)
                ssim_vals.append(s)
    return np.mean(psnr_vals), np.mean(ssim_vals)

def plot_curves(history):
    for key, values in history.items():
        plt.plot(values, label=key)
    plt.legend()
    plt.savefig("training_curves.png")
    plt.close()
