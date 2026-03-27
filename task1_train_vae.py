"""
Task 1: Build and train the VAE on the rotated MNIST dataset.

Run:
    python task1_train_vae.py

Outputs (in ./outputs/):
    vae_best.pt              — best model checkpoint
    vae_loss_curves.png
    vae_reconstructions.png
    vae_latent_space.png
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.vae       import VAE, vae_loss
from utils.data_utils import get_dataloaders

OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimiser, device, beta):
    model.train()
    total_loss = 0.0
    for orig, rot, ang, lbl in loader:
        rot = rot.to(device)
        optimiser.zero_grad()
        x_recon, mu, logvar, _ = model(rot)
        loss = vae_loss(rot, x_recon, mu, logvar, beta=beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(model, loader, device, beta):
    model.eval()
    total_loss = 0.0
    for orig, rot, ang, lbl in loader:
        rot = rot.to(device)
        x_recon, mu, logvar, _ = model(rot)
        loss = vae_loss(rot, x_recon, mu, logvar, beta=beta)
        total_loss += loss.item()
    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Latent space extraction for visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_latents(model, loader, device, max_samples: int = 4000):
    model.eval()
    zs, lbls, angs = [], [], []
    for orig, rot, ang, lbl in loader:
        rot = rot.to(device)
        mu, _ = model.encoder(rot)
        zs.append(mu.cpu().numpy())
        lbls.append(lbl.numpy())
        angs.append(ang.numpy())
        if sum(len(z) for z in zs) >= max_samples:
            break
    return (np.concatenate(zs)[:max_samples],
            np.concatenate(lbls)[:max_samples],
            np.concatenate(angs)[:max_samples])


# ---------------------------------------------------------------------------
# Orbit diagnostic: how circular is one digit's orbit in latent space?
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_single_orbit(model, images_np, device):
    """
    Takes 12 rotated copies of a single digit and encodes them.
    Returns (12, latent_dim) array.
    """
    model.eval()
    imgs = torch.tensor(images_np).unsqueeze(1).to(device)  # (12, 1, 28, 28)
    mu, _ = model.encoder(imgs)
    return mu.cpu().numpy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[task1] Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers)

    # ── Model ─────────────────────────────────────────────────────────────
    model = VAE(latent_dim=args.latent_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[task1] VAE parameters: {n_params:,}")

    optimiser = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimiser, T_max=args.epochs, eta_min=1e-5)

    # ── Beta annealing (warm-up KL weight from 0 -> beta over first 10 epochs)
    def get_beta(epoch):
        warmup = min(args.epochs // 4, 10)
        return args.beta * min(1.0, epoch / warmup)

    # ── Training ──────────────────────────────────────────────────────────
    best_val = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, args.epochs + 1):
        beta = get_beta(epoch)
        tr_loss = train_epoch(model, train_loader, optimiser, device, beta)
        va_loss  = eval_epoch(model, val_loader,   device,    beta)
        scheduler.step()

        train_losses.append(tr_loss)
        val_losses.append(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), f"{OUT_DIR}/vae_best.pt")

        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{args.epochs} | "
                  f"beta={beta:.3f} | train={tr_loss:.3f} | val={va_loss:.3f}")

    print(f"[task1] Best val loss: {best_val:.3f}")

    # ── Reload best weights ────────────────────────────────────────────────
    model.load_state_dict(torch.load(f"{OUT_DIR}/vae_best.pt", map_location=device))

    # ── Visualisations ─────────────────────────────────────────────────────

    # Loss curves
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_losses, label="Train")
    ax.plot(val_losses, label="Val", linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("VAE Training"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/vae_loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Reconstructions: original | rotated input | reconstructed
    model.eval()
    n = 8
    orig_batch, rot_batch, _, _ = next(iter(val_loader))
    orig_batch = orig_batch[:n].to(device)
    rot_batch  = rot_batch[:n].to(device)
    with torch.no_grad():
        x_recon, _, _, _ = model(rot_batch)
    fig, axes = plt.subplots(3, n, figsize=(n * 1.5, 4.5))
    for i in range(n):
        for row, tensor, title in zip(
                [0, 1, 2], [orig_batch, rot_batch, x_recon],
                ["Original", "Rotated input", "Reconstructed"]):
            ax = axes[row, i]
            ax.imshow(tensor[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=8, loc="left")
    plt.suptitle("VAE Reconstruction Quality", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/vae_reconstructions.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Latent space: PCA coloured by class and by angle
    z, lbls, angs = extract_latents(model, val_loader, device)
    pca = PCA(n_components=2)
    z2  = pca.fit_transform(z)
    var = pca.explained_variance_ratio_ * 100
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("VAE Latent Space (val set)", fontsize=13)
    ax = axes[0]
    for lbl, name in zip([1, 2], ["digit 1", "digit 2"]):
        mask = lbls == lbl
        ax.scatter(z2[mask, 0], z2[mask, 1], s=4, alpha=0.4, label=name)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_title("Coloured by digit"); ax.legend(markerscale=3)
    ax = axes[1]
    scat = ax.scatter(z2[:, 0], z2[:, 1], c=np.degrees(angs), cmap="hsv", s=4, alpha=0.4)
    plt.colorbar(scat, ax=ax, label="Rotation angle (°)")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_title("Coloured by rotation angle")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/vae_latent_space.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Single-digit orbit: how circular is one digit's path in latent space?
    from utils.data_utils import build_rotated_mnist, ANGLES_DEG
    images, originals, angles, labels = build_rotated_mnist()
    first_idx = np.where(labels == 1)[0][0]
    start = (first_idx // 12) * 12
    orbit_imgs = images[start: start + 12]  # (12, 28, 28)
    orbit_z = extract_single_orbit(model, orbit_imgs, device)

    pca2 = PCA(n_components=2)
    oz2  = pca2.fit_transform(orbit_z)
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(oz2[:, 0], oz2[:, 1], c=ANGLES_DEG, cmap="hsv", s=80, zorder=3)
    ax.plot(np.append(oz2[:, 0], oz2[0, 0]), np.append(oz2[:, 1], oz2[0, 1]),
            "k--", alpha=0.4, linewidth=1)
    for i, a in enumerate(ANGLES_DEG):
        ax.annotate(f"{a}°", oz2[i], fontsize=7, ha="center")
    plt.colorbar(sc, ax=ax, label="Angle (°)")
    ax.set_title("Latent orbit of a single digit-1 under rotation")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/vae_orbit_digit1.png", dpi=150, bbox_inches="tight")
    plt.close()

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1 — Train VAE")
    parser.add_argument("--latent_dim",  type=int,   default=16)
    parser.add_argument("--epochs",      type=int,   default=40)
    parser.add_argument("--batch_size",  type=int,   default=128)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--beta",        type=float, default=4.0,
                        help="KL weight (beta-VAE; >1 encourages disentanglement)")
    parser.add_argument("--num_workers", type=int,   default=2)
    args = parser.parse_args()
    main(args)