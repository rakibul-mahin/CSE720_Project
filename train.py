import torch
from tqdm import tqdm
from config import Config
# from data.dataset import CelebADataset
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

def train():
    cfg = Config()
    device = cfg.device

    # train_ds = CelebADataset(cfg.dataset_path,"train")
    # val_ds = CelebADataset(cfg.dataset_path,"val")
    # train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    # val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)

    train_ds = Dataset(cfg.dataset_path,"train")
    val_ds = Dataset(cfg.dataset_path,"val")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

    G = ColorFormerUNet(cfg.num_tokens, cfg.embed_dim).to(device)
    tokens = load_tokens("./tokens/color_tokens.npy")  # load KMeans tokens
    G.init_tokens(tokens)  # initialize the transformer's color tokens
    D = PatchDiscriminator().to(device)
    vgg = VGGPerceptual().to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(0.5,0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(0.5,0.999))

    history = {"g_loss":[], "d_loss":[], "psnr":[], "ssim":[]}

    for epoch in range(cfg.epochs):
        G.train(); D.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for L, ab in pbar:
            L, ab = L.to(device), ab.to(device)
            real_img = torch.cat([L, ab],1)

            # Train D multiple steps
            for _ in range(cfg.d_steps):
                fake_ab = G(L).detach()
                fake_img = torch.cat([L, fake_ab],1)
                g_loss, d_loss = gan_loss(D, real_img, fake_img, device, use_r1=True)
                opt_D.zero_grad(); d_loss.backward(); opt_D.step()

            # Train G
            fake_ab = G(L)
            fake_img = torch.cat([L, fake_ab],1)
            g_loss, _ = gan_loss(D, real_img, fake_img, device)
            p_loss = perceptual_loss(vgg, fake_img, real_img)
            c_loss = color_loss(fake_ab, ab)
            total_g = g_loss + p_loss + c_loss
            opt_G.zero_grad(); total_g.backward(); opt_G.step()

            pbar.set_postfix({"G": total_g.item(),"D": d_loss.item()})

        # Save checkpoint
        if epoch % cfg.save_interval == 0:
            save_checkpoint(G,D,opt_G,opt_D,epoch,cfg)

        # Validation metrics
        psnr_val, ssim_val = compute_metrics(G, val_loader, device)
        history["g_loss"].append(total_g.item())
        history["d_loss"].append(d_loss.item())
        history["psnr"].append(psnr_val)
        history["ssim"].append(ssim_val)

        if epoch % cfg.sample_interval == 0:
            plot_curves(history)
