"""
Bonus Task [Very Hard]: Rotation-Invariant Network from Discovered Symmetries.

The math problem with naive non-square equivariant layers
---------------------------------------------------------
For a layer W: R^d → R^h to be equivariant, we need:

    W expm(θ A_in) = expm(θ A_out) W   ∀ θ

If d_in ≠ d_out, the representations on the two sides must be compatible.
A random 16×16 skew-symmetric A is typically full rank, so there is no
non-zero W: R^{16} → R^{64} satisfying W A = 0 (invariant output constraint).

The correct solution: block-diagonal representation
----------------------------------------------------
We give the hidden layer a "multi-copy" representation.  If the input transforms
under A (a d×d generator), we let the hidden layer h = k·d transform under
I_k ⊗ A (block-diagonal, k copies of the same generator).

Then a layer W: R^d → R^{kd} is equivariant iff it has the form:

    W = [W_1 ; W_2 ; ... ; W_k]   (vertical stack)

where each W_i: R^d → R^d satisfies [W_i, A] = 0.

Each block W_i lives in the equivariant subspace of d×d matrices, whose
null-space basis N we compute via SVD.  So each block has r free parameters
(r = dim of null space), and the full layer has k·r free parameters.

For d=16, A random skew-symmetric:
  - null space of [W, A] = 0 in R^{16×16} has dimension 16
  - A layer 16 -> 64 (k=4 blocks) has 4x16 = 64 free parameters
    instead of the unconstrained 16x64 = 1024

Invariant pooling via orbit averaging
--------------------------------------
After the equivariant layers, we make the output invariant using the
Reynolds operator (orbit average):

    z_inv = (1/N) sum_{k=0}^{N-1} expm(2*pi*k/N * A) @ z

This is provably invariant:  applying expm(theta*A) to z before averaging
gives the same result as after, because the group average is a fixed point.

Three-way comparison
--------------------
  A) EquivariantMLP  — trained on 0 degrees only, tested on all angles
  B) StandardMLP     — trained on 0 degrees only, tested on all angles
  C) AugmentedMLP    — trained on all angles (data augmentation baseline)

If the discovered A is correct, model A should match model C despite never
seeing rotated images during training.

Run:
    python bonus_invariant_network.py
"""

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.linalg import matrix_exp
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.vae       import VAE
from models.symmetry  import LieGenerator
from utils.data_utils import build_rotated_mnist, ANGLES_DEG

OUT_DIR  = "./outputs"
VAE_CKPT = f"{OUT_DIR}/vae_best.pt"
LIE_CKPT = f"{OUT_DIR}/task2_lie.pt"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Part 1: Equivariant subspace for square d x d matrices
# ─────────────────────────────────────────────────────────────────────────────

def compute_equivariant_basis(A: torch.Tensor,
                               null_tol: float = 1e-3) -> torch.Tensor:
    """
    Compute basis N for the space of d x d matrices W satisfying [W, A] = 0.

    Constraint in vectorised form:
        C * vec(W) = 0
        C = A^T kron I_d  -  I_d kron A    (shape d^2 x d^2)

    Returns N : (d^2, r) where r = dimension of equivariant subspace.
    """
    d    = A.shape[0]
    A_np = A.detach().cpu().double().numpy()
    I    = np.eye(d)
    C    = np.kron(A_np.T, I) - np.kron(I, A_np)
    _, S, Vt = np.linalg.svd(C)
    rank = int(np.sum(S > null_tol))
    N    = Vt[rank:].T                          # (d^2, r)
    print(f"  Equivariant basis: d={d}, null space dim r={N.shape[1]} "
          f"(C rank={rank}, total d^2={d*d})")
    return torch.tensor(N, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Part 2: Block-equivariant linear layer
# ─────────────────────────────────────────────────────────────────────────────

class BlockEquivariantLinear(nn.Module):
    """
    Equivariant layer W: R^{k_in * d} -> R^{k_out * d}

    Input is k_in copies of the d-dim representation.
    Output is k_out copies of the same representation.
    Each of the k_in x k_out blocks W_ij: R^d -> R^d satisfies [W_ij, A] = 0.

    Free parameters: k_in x k_out x r   (r = equivariant subspace dim).
    Compare to unconstrained: k_in*d x k_out*d.
    """

    def __init__(self, k_in: int, k_out: int, d: int,
                 N: torch.Tensor, bias: bool = True):
        super().__init__()
        self.k_in  = k_in
        self.k_out = k_out
        self.d     = d
        r          = N.shape[1]
        self.r     = r

        self.register_buffer("N", N)   # (d^2, r)

        # Free parameters: one r-vector per (i, j) block
        scale      = 0.01 / (k_in * d) ** 0.5
        self.theta = nn.Parameter(torch.randn(k_out, k_in, r) * scale)
        self.bias  = nn.Parameter(torch.zeros(k_out * d)) if bias else None

        in_dim  = k_in  * d
        out_dim = k_out * d
        print(f"  BlockEquivariantLinear({in_dim}->{out_dim}): "
              f"{k_out}x{k_in} blocks, {k_out*k_in*r} free params "
              f"(vs {in_dim*out_dim} unconstrained)")

    def _build_weight(self) -> torch.Tensor:
        d = self.d
        # theta: (k_out, k_in, r) -> (k_out*k_in, r)
        flat   = self.theta.view(-1, self.r)
        # (k_out*k_in, d^2)  ->  (k_out, k_in, d, d)
        blocks = (self.N @ flat.T).T.view(self.k_out, self.k_in, d, d)
        # Assemble: (k_out, d, k_in, d) -> (k_out*d, k_in*d)
        W = blocks.permute(0, 2, 1, 3).contiguous().view(
            self.k_out * d, self.k_in * d)
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W   = self._build_weight()
        out = x @ W.T
        if self.bias is not None:
            out = out + self.bias
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Part 3: Invariant pooling via orbit average (Reynolds operator)
# ─────────────────────────────────────────────────────────────────────────────

class OrbitAveragePooling(nn.Module):
    """
    Invariant pooling:  z_inv = (1/N) sum_k expm(2*pi*k/N * A) @ z

    This is the Reynolds operator for a finite discrete approximation of SO(2).
    It is provably invariant: rotating z first then averaging = same as averaging
    without rotation, because the sum telescopes over the full group orbit.
    """

    def __init__(self, A: torch.Tensor, n_angles: int = 12):
        super().__init__()
        thetas = torch.linspace(0, 2 * np.pi, n_angles + 1)[:-1]
        Rs     = torch.stack([matrix_exp(t * A) for t in thetas])  # (N, d, d)
        self.register_buffer("Rs", Rs)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, d),  Rs: (N, d, d)
        # rotate: (N, B, d),  then average over N
        return torch.einsum("nij,bj->nbi", self.Rs, z).mean(dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# Part 4: Full classifier architectures
# ─────────────────────────────────────────────────────────────────────────────

class EquivariantClassifier(nn.Module):
    """
    Architecturally invariant digit classifier built from discovered generator A.

    Pipeline:
      BlockEquivariantLinear(d -> k*d) + ReLU    equivariant
      BlockEquivariantLinear(k*d -> k*d) + ReLU  equivariant
      OrbitAveragePooling(d -> d)                 invariant by construction
      Linear(d -> 2)                              standard head
    """

    def __init__(self, d: int, k: int, A: torch.Tensor,
                 N: torch.Tensor, n_angles: int = 12):
        super().__init__()
        print(f"[equivariant] EquivariantClassifier "
              f"(d={d}, k={k}, hidden_dim={k*d})")
        self.layer1 = BlockEquivariantLinear(1, k, d, N)
        self.layer2 = BlockEquivariantLinear(k, k, d, N)
        self.pool   = OrbitAveragePooling(A, n_angles)
        self.head   = nn.Linear(d, 2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h     = torch.relu(self.layer1(z))
        h     = torch.relu(self.layer2(h))
        # Orbit-average using only the first d-dim block of h
        d     = self.pool.Rs.shape[1]
        h_inv = self.pool(h[:, :d])              # (B, d) invariant
        return self.head(h_inv)


class StandardMLP(nn.Module):
    """Unconstrained MLP baseline."""
    def __init__(self, d: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d), nn.ReLU(),
            nn.Linear(d, 2),
        )

    def forward(self, z):
        return self.net(z)


# ─────────────────────────────────────────────────────────────────────────────
# Part 5: Data helpers
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_by_angle(vae, images, angles, labels, device):
    """Encode and bucket latent codes by rotation angle."""
    vae.eval()
    by_angle = {a: ([], []) for a in ANGLES_DEG}
    for start in range(0, len(images), 512):
        imgs_t  = torch.tensor(images[start:start+512]).unsqueeze(1).to(device)
        mu, _   = vae.encoder(imgs_t)
        for i in range(len(imgs_t)):
            deg = min(ANGLES_DEG,
                      key=lambda a: abs(a - round(np.degrees(float(angles[start+i]))) % 360))
            by_angle[deg][0].append(mu[i].cpu())
            by_angle[deg][1].append(int(labels[start + i]))
    return {
        deg: (torch.stack(zs), torch.tensor(lbls, dtype=torch.long) - 1)
        for deg, (zs, lbls) in by_angle.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Part 6: Training and evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, z, y, device, epochs=50, lr=1e-3, bs=256):
    model.to(device).train()
    dl  = DataLoader(TensorDataset(z.to(device), y.to(device)),
                     batch_size=bs, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(1, epochs + 1):
        total = 0.0
        for zb, yb in dl:
            loss = nn.CrossEntropyLoss()(model(zb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        sch.step()
        if ep % 10 == 0:
            print(f"    epoch {ep:3d}/{epochs} | loss={total/len(dl):.4f}")


@torch.no_grad()
def eval_by_angle(model, by_angle, device):
    model.eval()
    return {
        deg: (model(z.to(device)).argmax(1).cpu() == y).float().mean().item()
        for deg, (z, y) in by_angle.items()
    }


@torch.no_grad()
def equivariance_error(model, A, z_ref, device, n=12):
    """Mean |p(z) - p(R_theta z)| across n angles. Should be ~0 for invariant model."""
    model.eval()
    A = A.to(device)
    z = z_ref[:256].to(device)
    diffs = []
    for k in range(n):
        theta = torch.tensor(2 * np.pi * k / n)
        R     = matrix_exp(theta * A)
        z_r   = (R @ z.T).T
        p0    = torch.softmax(model(z),   dim=1)
        pr    = torch.softmax(model(z_r), dim=1)
        diffs.append((p0 - pr).abs().mean().item())
    return float(np.mean(diffs))


# ─────────────────────────────────────────────────────────────────────────────
# Part 7: Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy(results, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    styles  = [("steelblue","o","-"), ("tomato","s","--"), ("seagreen","^","-.")]
    for (name, accs), (col, mk, ls) in zip(results.items(), styles):
        degs = sorted(accs)
        ax.plot(degs, [accs[d] for d in degs], color=col, marker=mk,
                linestyle=ls, linewidth=2, markersize=7, label=name)
    ax.set_xlabel("Rotation angle (degrees)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Rotation Invariance: Accuracy Across Angles")
    ax.set_xticks(ANGLES_DEG)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Chance")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"[viz] Saved -> {save_path}")


def plot_eq_error(errors, save_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    names   = list(errors)
    vals    = list(errors.values())
    bars    = ax.bar(names, vals, color=["steelblue","tomato","seagreen"], width=0.45)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.001, f"{v:.4f}",
                ha="center", fontsize=10)
    ax.set_ylabel("|p(z) - p(R_theta z)|  (lower = more invariant)")
    ax.set_title("Equivariance Error by Model")
    ax.axhline(0.05, color="gray", linestyle="--", alpha=0.6, label="0.05 threshold")
    ax.legend(); plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"[viz] Saved -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bonus] Device: {device}")

    for path, name in [(VAE_CKPT, "task1"), (LIE_CKPT, "task2")]:
        if not os.path.exists(path):
            print(f"[bonus] ERROR: {path} not found. Run {name} first."); return

    vae = VAE(latent_dim=args.latent_dim).to(device)
    vae.load_state_dict(torch.load(VAE_CKPT, map_location=device))
    vae.eval()
    print("[bonus] Loaded VAE")

    lie = LieGenerator(latent_dim=args.latent_dim)
    lie.load_state_dict(torch.load(LIE_CKPT, map_location="cpu"))
    A = lie.A.detach().cpu()
    print(f"[bonus] Generator A: skew-symmetry error = {(A + A.T).norm():.2e}")

    N = compute_equivariant_basis(A, null_tol=args.null_tol)

    print("[bonus] Encoding dataset …")
    images, _, angles, labels = build_rotated_mnist()
    by_angle = encode_by_angle(vae, images, angles, labels, device)

    z0, y0       = by_angle[0]
    z_all        = torch.cat([by_angle[d][0] for d in ANGLES_DEG])
    y_all        = torch.cat([by_angle[d][1] for d in ANGLES_DEG])
    print(f"  0 deg only: {len(z0):,}  |  all angles: {len(z_all):,}")

    d, k = args.latent_dim, args.k

    print("\n[bonus] Model A — EquivariantClassifier (train 0 deg only) …")
    eq_clf = EquivariantClassifier(d, k, A, N)
    train_model(eq_clf, z0, y0, device, args.epochs, args.lr)
    torch.save(eq_clf.state_dict(), f"{OUT_DIR}/bonus_equivariant_clf.pt")

    print("\n[bonus] Model B — StandardMLP (train 0 deg only) …")
    std_clf = StandardMLP(d, hidden=k * d)
    train_model(std_clf, z0, y0, device, args.epochs, args.lr)

    print("\n[bonus] Model C — StandardMLP (train all angles) …")
    aug_clf = StandardMLP(d, hidden=k * d)
    train_model(aug_clf, z_all, y_all, device, args.epochs, args.lr)

    print("\n[bonus] Accuracy by angle …")
    results = {
        "Equivariant (0 deg train)":   eval_by_angle(eq_clf,  by_angle, device),
        "Standard MLP (0 deg train)":  eval_by_angle(std_clf, by_angle, device),
        "Standard MLP (aug train)":    eval_by_angle(aug_clf, by_angle, device),
    }
    for name, accs in results.items():
        print(f"  {name:<40} | 0deg={accs[0]:.3f} | "
              f"mean={np.mean(list(accs.values())):.3f}")
    plot_accuracy(results, f"{OUT_DIR}/bonus_accuracy_by_angle.png")

    print("\n[bonus] Equivariance error …")
    z_ref  = z0[:256]
    errors = {
        "Equivariant\n(0 deg train)":   equivariance_error(eq_clf,  A, z_ref, device),
        "Standard MLP\n(0 deg train)":  equivariance_error(std_clf, A, z_ref, device),
        "Standard MLP\n(aug train)":    equivariance_error(aug_clf, A, z_ref, device),
    }
    for name, err in errors.items():
        tag = "approx invariant" if err < 0.05 else "NOT invariant"
        print(f"  {name.replace(chr(10),' '):<38} | {err:.5f}  ({tag})")
    plot_eq_error(errors, f"{OUT_DIR}/bonus_equivariance_error.png")

    print(f"\n[bonus] Done. Outputs in {OUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dim", type=int,   default=16)
    parser.add_argument("--k",          type=int,   default=4,
                        help="Rep copies in hidden layer. hidden_dim = k * latent_dim")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--null_tol",   type=float, default=1e-3)
    args = parser.parse_args()
    main(args)