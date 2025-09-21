import torch
from tqdm import tqdm
from config import Config
from data.dataset import COCODataset as Dataset
from models.generator import ColorFormerUNet
from models.discriminator import PatchDiscriminator
from models.perceptual import VGGPerceptual
from losses.gan_loss import gan_loss
from losses.perceptual_loss import perceptual_loss
from losses.color_loss import color_loss
from utils import save_checkpoint, compute_metrics, plot_curves
from tokens.kmeans_init import load_tokens

from torch.utils.data import DataLoader

def retrain_with_fixed_data():
    """Retrain the model with fixed data normalization"""
    cfg = Config()
    device = cfg.device

    # Create new dataset with fixed normalization
    train_ds = Dataset(cfg.dataset_path, "train")
    val_ds = Dataset(cfg.dataset_path, "val")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

    # Load existing model
    G = ColorFormerUNet(cfg.num_tokens, cfg.embed_dim).to(device)
    tokens = load_tokens("./tokens/color_tokens.npy")
    G.init_tokens(tokens)
    
    # Load the latest checkpoint
    checkpoint = torch.load("./checkpoints/ckpt_68.pth", map_location=device)
    G.load_state_dict(checkpoint['G'])
    D = PatchDiscriminator().to(device)
    D.load_state_dict(checkpoint['D'])
    
    vgg = VGGPerceptual().to(device)

    # Use lower learning rate for fine-tuning
    opt_G = torch.optim.Adam(G.parameters(), lr=cfg.lr * 0.1, betas=(0.5,0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg.lr * 0.1, betas=(0.5,0.999))

    history = {"g_loss":[], "d_loss":[], "psnr":[], "ssim":[], "color_loss":[], "perceptual_loss":[]}

    print("Starting retraining with fixed data normalization...")
    print("Loss weights: GAN=1.0, Perceptual=0.1, Color=10.0")

    for epoch in range(50): 
        G.train(); D.train()
        pbar = tqdm(train_loader, desc=f"Retrain Epoch {epoch}")
        for L, ab in pbar:
            L, ab = L.to(device), ab.to(device)
            real_img = torch.cat([L, ab],1)

            # Train D multiple steps
            for _ in range(cfg.d_steps):
                fake_ab = G(L).detach()
                fake_img = torch.cat([L, fake_ab],1)
                g_loss, d_loss = gan_loss(D, real_img, fake_img, device, use_r1=True)
                opt_D.zero_grad(); d_loss.backward(); opt_D.step()

            # Train G with adjusted loss weights
            fake_ab = G(L)
            fake_img = torch.cat([L, fake_ab],1)
            g_loss, _ = gan_loss(D, real_img, fake_img, device)
            p_loss = perceptual_loss(vgg, fake_img, real_img)
            c_loss = color_loss(fake_ab, ab)
            
            # Adjusted loss weights to emphasize color learning
            total_g = g_loss + 0.1 * p_loss + 10.0 * c_loss
            
            opt_G.zero_grad(); total_g.backward(); opt_G.step()

            pbar.set_postfix({
                "G": total_g.item(),
                "D": d_loss.item(),
                "C": c_loss.item(),
                "P": p_loss.item()
            })

        # Save checkpoint
        save_checkpoint(G, D, opt_G, opt_D, epoch + 69, cfg)

        # Validation metrics
        psnr_val, ssim_val = compute_metrics(G, val_loader, device)
        history["g_loss"].append(total_g.item())
        history["d_loss"].append(d_loss.item())
        history["psnr"].append(psnr_val)
        history["ssim"].append(ssim_val)
        history["color_loss"].append(c_loss.item())
        history["perceptual_loss"].append(p_loss.item())

        print(f"Epoch {epoch + 69}: PSNR={psnr_val:.2f}, SSIM={ssim_val:.4f}, Color Loss={c_loss.item():.4f}")

        # Plot curves every epoch
        plot_curves(history)

    print("Retraining completed!")

if __name__ == "__main__":
    retrain_with_fixed_data()
