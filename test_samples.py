import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os
from torch.utils.data import DataLoader

from config import Config
from data.dataset import COCODataset
from models.generator import ColorFormerUNet
from tokens.kmeans_init import load_tokens

def lab_to_rgb(L, ab):
    """Convert LAB to RGB"""
    # Denormalize - L is already in [0,1], ab is now in [-1,1]
    L_denorm = L * 255.0
    ab_denorm = ab * 128.0 + 128.0  # Convert from [-1,1] to [0,256] then clip to [0,255]
    
    # Combine L and ab channels
    lab = np.concatenate([L_denorm, ab_denorm], axis=-1)
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    
    # Convert LAB to RGB
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return rgb

def test_model(checkpoint_path, num_samples=10):
    """Test the trained model and show sample results"""
    cfg = Config()
    device = cfg.device
    
    # Load model
    G = ColorFormerUNet(cfg.num_tokens, cfg.embed_dim).to(device)
    tokens = load_tokens("./tokens/color_tokens.npy")
    G.init_tokens(tokens)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    G.load_state_dict(checkpoint['G'])
    G.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Load validation dataset
    val_dataset = COCODataset(cfg.dataset_path, "val")
    val_loader = DataLoader(val_dataset, batch_size=num_samples, shuffle=True, num_workers=0)
    
    # Get a batch of samples
    with torch.no_grad():
        L_batch, ab_batch = next(iter(val_loader))
        L_batch = L_batch.to(device)
        ab_batch = ab_batch.to(device)
        
        # Generate predictions
        pred_ab = G(L_batch)
        
        # Convert to numpy for visualization
        L_np = L_batch.cpu().numpy().transpose(0, 2, 3, 1)
        ab_np = ab_batch.cpu().numpy().transpose(0, 2, 3, 1)
        pred_ab_np = pred_ab.cpu().numpy().transpose(0, 2, 3, 1)
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 3, 9))
        fig.suptitle(f'Colorization Results - Epoch {checkpoint["epoch"]}', fontsize=16)
        
        for i in range(num_samples):
            # Original grayscale (L channel only)
            gray_img = (L_np[i, :, :, 0] * 255).astype(np.uint8)
            axes[0, i].imshow(gray_img, cmap='gray')
            axes[0, i].set_title('Input (L channel)')
            axes[0, i].axis('off')
            
            # Ground truth (LAB to RGB)
            gt_rgb = lab_to_rgb(L_np[i], ab_np[i])
            axes[1, i].imshow(gt_rgb)
            axes[1, i].set_title('Ground Truth')
            axes[1, i].axis('off')
            
            # Predicted (LAB to RGB)
            pred_rgb = lab_to_rgb(L_np[i], pred_ab_np[i])
            axes[2, i].imshow(pred_rgb)
            axes[2, i].set_title('Predicted')
            axes[2, i].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'sample_results_epoch_{checkpoint["epoch"]}.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # Calculate and print metrics for this batch
        from utils import compute_metrics
        psnr_val, ssim_val = compute_metrics(G, val_loader, device)
        print(f"\nValidation Metrics:")
        print(f"PSNR: {psnr_val:.2f} dB")
        print(f"SSIM: {ssim_val:.4f}")

def compare_epochs():
    """Compare results from different epochs"""
    checkpoint_files = [f for f in os.listdir('./checkpoints') if f.endswith('.pth')]
    checkpoint_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    
    # Select a few representative epochs
    selected_epochs = [100, 106, 109, 112, 115, 118]  # You can modify these
    available_epochs = [int(f.split('_')[1].split('.')[0]) for f in checkpoint_files]
    
    print("Available epochs:", available_epochs)
    
    # Test the latest checkpoint (epoch 18)
    latest_checkpoint = f"./checkpoints/ckpt_{max(available_epochs)}.pth"
    print(f"\nTesting latest checkpoint: {latest_checkpoint}")
    test_model(latest_checkpoint, num_samples=10)

if __name__ == "__main__":
    # Test the latest model
    # for i in range(10):
    compare_epochs()
