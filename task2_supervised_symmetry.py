"""
Task 2: Supervised Symmetry Discovery in Latent Space.

We learn the transformation T_θ such that:
    T_θ(z_0) ≈ z_θ

where z_0 is the latent code of the un-rotated image and z_θ is the
latent code of the same image rotated by θ.

Two approaches are trained and compared:
  (A) SymmetryOperatorMLP  — unconstrained nonlinear MLP
  (B) LieGenerator         — learns a single skew-symmetric matrix A
                             so that T_θ = expm(θ·A).  This is more
                             interpretable: A is the Lie algebra generator,
                             and expm(θ·A) is the corresponding group element.

Evaluation metrics:
  • MSE between predicted and true latent codes
  • Equivariance error (do predicted codes reconstruct to correct images?)
  • Orbit circularity score (how circular is the predicted orbit in PCA space?)

Run:
    python task2_supervised_symmetry.py
"""

import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.vae       import VAE
from models.symmetry  import SymmetryOperatorMLP, LieGenerator
from utils.data_utils import get_dataloaders, ANGLES_DEG, ANGLES_RAD

OUT_DIR   = "./outputs"
VAE_CKPT  = f"{OUT_DIR}/vae_best.pt"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Pre-compute latent codes (freeze VAE — we operate in its latent space)
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_dataset(vae, loader, device):
    """
    Returns tensors: z_orig (N, d), z_rot (N, d), angles (N,), labels (N,).
    We use the mean (deterministic) code for stability.
    """
    vae.eval()
    z_origs, z_rots, angs, lbls = [], [], [], []
    for orig, rot, ang, lbl in loader:
        orig, rot = orig.to(device), rot.to(device)
        mu_orig, _ = vae.encoder(orig)
        mu_rot,  _ = vae.encoder(rot)
        z_origs.append(mu_orig.cpu())
        z_rots.append(mu_rot.cpu())
        angs.append(ang)
        lbls.append(lbl)
    return (torch.cat(z_origs), torch.cat(z_rots),
            torch.cat(angs),    torch.cat(lbls))


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_operator(model, z_orig, z_rot, angles, device,
                   epochs=30, batch_size=512, lr=1e-3):
    """Generic training loop for any symmetry operator model."""
    model.to(device).train()
    optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    criterion = nn.MSELoss()

    N   = z_orig.shape[0]
    idx = torch.randperm(N)
    n_val = int(N * 0.1)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    def get_batch(indices, start, end):
        i = indices[start:end]
        return z_orig[i].to(device), z_rot[i].to(device), angles[i].to(device)

    tr_losses, va_losses = [], []
    best_val, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_idx))
        ep_loss = 0.0
        steps = 0
        for start in range(0, len(tr_idx), batch_size):
            end  = min(start + batch_size, len(tr_idx))
            z0, zt, th = get_batch(tr_idx[perm], start, end)
            pred   = model(z0, th)
            loss   = criterion(pred, zt)
            optimiser.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            ep_loss += loss.item(); steps += 1

        model.eval()
        with torch.no_grad():
            z0v, ztv, thv = get_batch(val_idx, 0, n_val)
            va_loss = criterion(model(z0v, thv), ztv).item()

        tr_losses.append(ep_loss / steps)
        va_losses.append(va_loss)
        scheduler.step()

        if va_loss < best_val:
            best_val  = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            print(f"    epoch {epoch:3d}/{epochs} | "
                  f"train={ep_loss/steps:.5f} | val={va_loss:.5f}")

    model.load_state_dict(best_state)
    print(f"    Best val MSE: {best_val:.6f}")
    return tr_losses, va_losses


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_operator(model, vae, z_orig, z_rot, angles, device,
                      n_orbits: int = 5):
    """
    Returns:
        mse         : mean squared error in latent space
        recon_mse   : MSE in pixel space (predicted code → image)
        orbit_z_true, orbit_z_pred: for 1 sample
    """
    model.to(device).eval()
    vae.to(device).eval()

    z0  = z_orig.to(device)
    zt  = z_rot.to(device)
    th  = angles.to(device)

    z_pred  = model(z0, th)
    mse     = nn.MSELoss()(z_pred, zt).item()

    # Decode and compare in pixel space
    imgs_true = vae.decoder(zt)
    imgs_pred = vae.decoder(z_pred)
    recon_mse = nn.MSELoss()(imgs_pred, imgs_true).item()

    print(f"  Latent MSE    : {mse:.6f}")
    print(f"  Pixel MSE     : {recon_mse:.6f}")

    # Extract one orbit: 12 consecutive angles for the same base image
    # The dataset stores 12 rotations per source, so indices 0..11 are one orbit
    orbit_true = zt[:12].cpu().numpy()
    orbit_pred = z_pred[:12].cpu().numpy()

    return mse, recon_mse, orbit_true, orbit_pred


# ---------------------------------------------------------------------------
# Lie generator analysis
# ---------------------------------------------------------------------------

def analyse_lie_generator(lie_model):
    """
    Print the learned generator matrix A and its eigenvalues.
    For a true rotation generator in 2D, A is [[0,-1],[1,0]].
    In higher-dimensional latent space we expect pairs of imaginary eigenvalues.
    """
    A = lie_model.A.detach().cpu().numpy()
    eigvals = np.linalg.eigvals(A)
    print("\n  Lie generator A (top-left 4x4):")
    print(np.round(A[:4, :4], 4))
    print("  Eigenvalues (expect pure imaginary pairs for rotation):")
    for ev in sorted(eigvals, key=lambda x: abs(x.real)):
        print(f"    {ev:.4f}")
    return A, eigvals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[task2] Device: {device}")

    # ── Load frozen VAE ────────────────────────────────────────────────────
    vae = VAE(latent_dim=args.latent_dim).to(device)
    if os.path.exists(VAE_CKPT):
        vae.load_state_dict(torch.load(VAE_CKPT, map_location=device))
        print(f"[task2] Loaded VAE from {VAE_CKPT}")
    else:
        print("[task2] WARNING: No VAE checkpoint found. Run task1 first!")
        return
    vae.eval()

    # ── Encode entire dataset ─────────────────────────────────────────────
    print("[task2] Encoding dataset …")
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers)
    z0_tr, zt_tr, ang_tr, lbl_tr = encode_dataset(vae, train_loader, device)
    z0_va, zt_va, ang_va, lbl_va = encode_dataset(vae, val_loader,   device)
    print(f"[task2] Latent codes: train={z0_tr.shape}, val={z0_va.shape}")

    angles_rad_tr = ang_tr   # already in radians from data_utils

    # ── Model A: Nonlinear MLP ─────────────────────────────────────────────
    print("\n[task2] Training SymmetryOperatorMLP …")
    mlp_model = SymmetryOperatorMLP(latent_dim=args.latent_dim)
    mlp_tr, mlp_va = train_operator(mlp_model, z0_tr, zt_tr, angles_rad_tr,
                                     device, epochs=args.epochs, lr=args.lr)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mlp_tr, label="Train"); ax.plot(mlp_va, label="Val", linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("MLP Symmetry Operator"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task2_mlp_loss.png", dpi=150, bbox_inches="tight")
    plt.close()

    mse_mlp, pix_mlp, orbit_true, orbit_pred_mlp = evaluate_operator(
        mlp_model, vae, z0_va, zt_va, ang_va, device)

    # Orbit comparison plot — MLP
    pca = PCA(n_components=2)
    all_z = np.concatenate([orbit_true, orbit_pred_mlp], axis=0)
    pca.fit(all_z)
    ot2 = pca.transform(orbit_true)
    op2 = pca.transform(orbit_pred_mlp)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(np.append(ot2[:, 0], ot2[0, 0]), np.append(ot2[:, 1], ot2[0, 1]),
            "b-o", label="True orbit", markersize=6)
    ax.plot(np.append(op2[:, 0], op2[0, 0]), np.append(op2[:, 1], op2[0, 1]),
            "r--s", label="Predicted orbit", markersize=6, alpha=0.7)
    for i, a in enumerate(ANGLES_DEG):
        ax.annotate(f"{a}°", ot2[i], fontsize=7)
    ax.legend(); ax.set_title("MLP: True vs Predicted Orbit")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task2_mlp_orbit.png", dpi=150, bbox_inches="tight")
    plt.close()

    torch.save(mlp_model.state_dict(), f"{OUT_DIR}/task2_mlp.pt")

    # ── Model B: Lie Generator ─────────────────────────────────────────────
    print("\n[task2] Training LieGenerator …")
    lie_model = LieGenerator(latent_dim=args.latent_dim)
    lie_tr, lie_va = train_operator(lie_model, z0_tr, zt_tr, angles_rad_tr,
                                     device, epochs=args.epochs, lr=args.lr)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lie_tr, label="Train"); ax.plot(lie_va, label="Val", linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("Lie Generator"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task2_lie_loss.png", dpi=150, bbox_inches="tight")
    plt.close()

    mse_lie, pix_lie, _, orbit_pred_lie = evaluate_operator(
        lie_model, vae, z0_va, zt_va, ang_va, device)

    # Orbit comparison plot — Lie
    op2_lie = pca.transform(orbit_pred_lie)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(np.append(ot2[:, 0], ot2[0, 0]), np.append(ot2[:, 1], ot2[0, 1]),
            "b-o", label="True orbit", markersize=6)
    ax.plot(np.append(op2_lie[:, 0], op2_lie[0, 0]),
            np.append(op2_lie[:, 1], op2_lie[0, 1]),
            "r--s", label="Predicted orbit", markersize=6, alpha=0.7)
    for i, a in enumerate(ANGLES_DEG):
        ax.annotate(f"{a}°", ot2[i], fontsize=7)
    ax.legend(); ax.set_title("Lie Generator: True vs Predicted Orbit")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task2_lie_orbit.png", dpi=150, bbox_inches="tight")
    plt.close()

    analyse_lie_generator(lie_model)
    torch.save(lie_model.state_dict(), f"{OUT_DIR}/task2_lie.pt")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n[task2] ─── Summary ───────────────────────────────────────")
    print(f"  MLP  — Latent MSE: {mse_mlp:.6f} | Pixel MSE: {pix_mlp:.6f}")
    print(f"  Lie  — Latent MSE: {mse_lie:.6f} | Pixel MSE: {pix_lie:.6f}")
    print("[task2] Done. Outputs saved to", OUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2 — Supervised Symmetry")
    parser.add_argument("--latent_dim",  type=int,   default=16)
    parser.add_argument("--epochs",      type=int,   default=40)
    parser.add_argument("--batch_size",  type=int,   default=256)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int,   default=2)
    args = parser.parse_args()
    main(args)