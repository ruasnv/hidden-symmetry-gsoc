"""
Task 3: Unsupervised Symmetry Discovery.

Core idea (from arXiv:2109.09721):
    A symmetry of a classifier f is a transformation T such that
    f(T(x)) = f(x) for all x.

    In latent space, we look for infinitesimal generators v(z) such that
    flowing along v (z → z + ε·v(z)) does NOT change the classifier output.

    Loss = λ₁ · ||logit(z + ε·v(z)) - logit(z)||²   [logit preservation]
           - λ₂ · ||v(z)||²                           [non-collapse: v≠0]
           + λ₃ · ||v(z)ᵀ·v_prev(z)||²               [generators are orthogonal]

    The second term's negative sign makes the optimiser push v away from zero.
    The third term encourages multiple generators to be independent.

    If rotation IS a symmetry of the classifier (a digit rotated 30° is still
    the same digit), then one of the discovered generators should correspond
    to the rotation direction in latent space.

Evaluation:
    • Alignment with supervised rotation generator (cosine similarity)
    • Classification accuracy under flowed transformations (invariance check)
    • Visualise the vector field v(z) in 2D PCA space

Run:
    python task3_unsupervised_symmetry.py
"""

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.vae       import VAE
from models.symmetry  import SymmetryGenerator, LatentClassifier, LieGenerator
from utils.data_utils import get_dataloaders

OUT_DIR  = "./outputs"
VAE_CKPT = f"{OUT_DIR}/vae_best.pt"
LIE_CKPT = f"{OUT_DIR}/task2_lie.pt"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Step A: Train latent classifier (supervised, used as oracle)
# ---------------------------------------------------------------------------

def train_classifier(z_train, y_train, z_val, y_val,
                     latent_dim, device, epochs=30, lr=1e-3):
    """
    Train a small MLP classifier on latent codes.
    Labels: 0 = digit 1, 1 = digit 2  (re-mapped from [1,2] to [0,1]).
    """
    # Remap labels 1,2 → 0,1
    y_train = (y_train - 1).long()
    y_val   = (y_val   - 1).long()

    clf = LatentClassifier(latent_dim=latent_dim, n_classes=2).to(device)
    opt = optim.Adam(clf.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    ds_tr = TensorDataset(z_train.to(device), y_train.to(device))
    ds_va = TensorDataset(z_val.to(device),   y_val.to(device))
    loader_tr = DataLoader(ds_tr, batch_size=256, shuffle=True)
    loader_va = DataLoader(ds_va, batch_size=256)

    for epoch in range(1, epochs + 1):
        clf.train()
        for zb, yb in loader_tr:
            loss = criterion(clf(zb), yb)
            opt.zero_grad(); loss.backward(); opt.step()

    # Evaluate
    clf.eval()
    correct = total = 0
    with torch.no_grad():
        for zb, yb in loader_va:
            preds = clf(zb).argmax(1)
            correct += (preds == yb).sum().item()
            total   += len(yb)
    acc = correct / total
    print(f"  Latent classifier val accuracy: {acc:.4f}")
    return clf, acc


# ---------------------------------------------------------------------------
# Step B: Train symmetry generators (unsupervised)
# ---------------------------------------------------------------------------

class SymmetryDiscoveryLoss(nn.Module):
    """
    Composite loss for unsupervised symmetry discovery.
    Implements the loss from Roman et al. (arXiv:2302.00806)
    "Oracle-Preserving Latent Flows", Section 3.

    Three terms:

    (1) Invariance (eq. 10 in paper) — eps^2 denominator is critical:
        L_inv = (1/m * eps^2) * sum ||psi(z + eps*G(z)) - psi(z)||^2
        The eps^2 compensates for the fact that the perturbation scales
        linearly in eps, so without it the loss would trivially approach
        0 as eps -> 0 regardless of whether G is a true symmetry.

    (2) Normalization (eq. 11 in paper) — pins ||G(z)|| = 1:
        L_norm = mean[(||G(z)|| - 1)^2]           <- pull norms to 1
               + mean[(||G(z)|| - mean(||G(z)||))^2]  <- reduce variance
        Together they enforce a unit-norm, spatially consistent field.
        This replaces our previous -lambda*||v||^2 anti-collapse trick,
        which was unprincipled (it just pushes away from zero, not to 1).

    (3) Orthogonality (eq. 14 in paper) — ensures distinct generators:
        L_orth = mean[ sum_{alpha<beta} (G_alpha(z) . G_beta(z))^2 ]
    """

    def __init__(self, lambda_inv=1.0, lambda_norm=1.0, lambda_orth=0.5):
        super().__init__()
        self.lam_inv  = lambda_inv
        self.lam_norm = lambda_norm
        self.lam_orth = lambda_orth

    def forward(self, z, clf, sym_gen, eps=0.05):
        n_gen = sym_gen.n_generators
        vs    = [sym_gen(z, i) for i in range(n_gen)]  # list of (B, d)

        # (1) Invariance loss with eps^2 denominator (Roman et al. eq. 10)
        f_z      = clf(z).detach()   # (B, n_classes) — frozen oracle output
        inv_loss = 0.0
        for v in vs:
            z_flowed  = z + eps * v
            f_flowed  = clf(z_flowed)
            inv_loss += ((f_flowed - f_z) ** 2).sum(dim=1).mean() / (eps ** 2)
        inv_loss /= n_gen

        # (2) Normalization loss (Roman et al. eq. 11)
        norm_loss = 0.0
        for v in vs:
            norms      = v.norm(dim=1)                           # (B,)
            norm_loss += ((norms - 1.0) ** 2).mean()            # pull to 1
            norm_loss += ((norms - norms.mean()) ** 2).mean()   # reduce variance
        norm_loss /= n_gen

        # (3) Orthogonality loss (Roman et al. eq. 14)
        orth_loss = 0.0
        if n_gen > 1:
            for i in range(n_gen):
                for j in range(i + 1, n_gen):
                    ip         = (vs[i] * vs[j]).sum(dim=1)     # (B,)
                    orth_loss += (ip ** 2).mean()
            orth_loss /= (n_gen * (n_gen - 1) / 2)

        total = (self.lam_inv  * inv_loss
               + self.lam_norm * norm_loss
               + self.lam_orth * orth_loss)
        return total, inv_loss.item(), norm_loss.item(), orth_loss


def train_symmetry_generators(sym_gen, clf, z_train, z_val,
                               device, epochs=50, lr=5e-4, eps=0.05,
                               lam_inv=1.0, lam_norm=1.0, lam_orth=0.5):
    sym_gen.to(device).train()
    clf.to(device).eval()   # frozen

    opt = optim.Adam(sym_gen.parameters(), lr=lr, weight_decay=1e-5)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = SymmetryDiscoveryLoss(lam_inv, lam_norm, lam_orth)

    z_train = z_train.to(device)
    z_val   = z_val.to(device)

    n = len(z_train)
    bs = 256

    tr_losses, va_losses = [], []
    best_val, best_state = float("inf"), None

    for epoch in range(1, epochs + 1):
        sym_gen.train()
        perm = torch.randperm(n)
        ep_loss = 0.0; steps = 0
        for start in range(0, n, bs):
            zb = z_train[perm[start: start + bs]]
            loss, _, _, _ = criterion(zb, clf, sym_gen, eps)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(sym_gen.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); steps += 1

        sym_gen.eval()
        with torch.no_grad():
            va_loss, ll, nl, ol = criterion(z_val[:1024], clf, sym_gen, eps)

        tr_losses.append(ep_loss / steps)
        va_losses.append(va_loss.item())
        sch.step()

        if va_loss.item() < best_val:
            best_val  = va_loss.item()
            best_state = {k: v.clone() for k, v in sym_gen.state_dict().items()}

        if epoch % 10 == 0:
            print(f"    epoch {epoch:3d}/{epochs} | "
                  f"loss={ep_loss/steps:.5f} | val={va_loss.item():.5f} | "
                  f"logit={ll:.5f}")

    sym_gen.load_state_dict(best_state)
    return tr_losses, va_losses


# ---------------------------------------------------------------------------
# Evaluation: alignment with supervised Lie generator
# ---------------------------------------------------------------------------

@torch.no_grad()
def alignment_with_lie_generator(sym_gen, lie_gen, z_sample, device,
                                  gen_idx: int = 0):
    """
    Compute cosine similarity between the unsupervised generator direction
    and the supervised Lie generator direction at sample points in Z.
    A high value suggests the unsupervised method discovered rotation.
    """
    sym_gen.to(device).eval()
    lie_gen.to(device).eval()
    z = z_sample.to(device)

    # Unsupervised direction
    v_unsup = sym_gen(z, gen_idx)   # (B, d)

    # Supervised Lie direction: A @ z  (infinitesimal generator)
    A     = lie_gen.A
    v_lie = (A @ z.T).T             # (B, d)

    # Normalise
    v_u = nn.functional.normalize(v_unsup, dim=1)
    v_l = nn.functional.normalize(v_lie,   dim=1)

    cos_sim = (v_u * v_l).sum(dim=1).abs().mean().item()  # abs: direction can be ±
    print(f"  Generator {gen_idx} alignment with Lie rotation direction: "
          f"|cos| = {cos_sim:.4f}")
    return cos_sim


@torch.no_grad()
def invariance_under_flow(sym_gen, clf, z_val, y_val, device,
                           eps=0.1, steps=5, gen_idx=0):
    """
    Check that classification accuracy is maintained after flowing along
    the discovered generator. High accuracy = the generator respects the class.
    """
    sym_gen.to(device).eval()
    clf.to(device).eval()

    z   = z_val.to(device)
    y   = (y_val - 1).long().to(device)

    # Original accuracy
    logits_orig  = clf(z)
    acc_orig     = (logits_orig.argmax(1) == y).float().mean().item()

    # After flowing n steps
    z_flowed = sym_gen.flow(z, gen_idx, eps=eps, steps=steps)
    logits_fl = clf(z_flowed)
    acc_fl    = (logits_fl.argmax(1) == y).float().mean().item()

    print(f"  Accuracy before flow: {acc_orig:.4f} | after flow (gen={gen_idx}, "
          f"eps={eps}, steps={steps}): {acc_fl:.4f}")
    return acc_orig, acc_fl


# ---------------------------------------------------------------------------
# Vector field visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def plot_vector_field(sym_gen, z_sample, labels, device,
                      gen_idx=0, save_path=None):
    """
    Project Z to 2D (PCA), show the generator's vector field as arrows.
    """
    from sklearn.decomposition import PCA  # already imported at top, kept for clarity
    sym_gen.to(device).eval()
    z   = z_sample.to(device)
    v   = sym_gen(z, gen_idx).cpu().numpy()
    z_np = z.cpu().numpy()

    pca = PCA(n_components=2).fit(z_np)
    z2  = pca.transform(z_np)
    v2  = pca.transform(v + z_np) - z2  # project the direction

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(z2[:, 0], z2[:, 1], c=labels, cmap="bwr", s=5, alpha=0.3,
               zorder=1)
    # Subsample for quiver clarity
    ss = np.random.choice(len(z2), size=min(300, len(z2)), replace=False)
    ax.quiver(z2[ss, 0], z2[ss, 1], v2[ss, 0], v2[ss, 1],
              alpha=0.6, scale=5, width=0.003, color="k", zorder=2)
    ax.set_title(f"Unsupervised Generator {gen_idx} — Vector Field in PCA(Z)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[viz] Saved → {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[task3] Device: {device}")

    # ── Load frozen VAE ─────────────────────────────────────────────────
    vae = VAE(latent_dim=args.latent_dim).to(device)
    if not os.path.exists(VAE_CKPT):
        print("[task3] ERROR: Run task1 first."); return
    vae.load_state_dict(torch.load(VAE_CKPT, map_location=device))
    vae.eval()

    # ── Encode dataset ───────────────────────────────────────────────────
    print("[task3] Encoding dataset …")
    from task2_supervised_symmetry import encode_dataset
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size, num_workers=args.num_workers)
    z0_tr, _, ang_tr, lbl_tr = encode_dataset(vae, train_loader, device)
    z0_va, _, ang_va, lbl_va = encode_dataset(vae, val_loader,   device)

    # ── Step A: Train latent classifier ──────────────────────────────────
    print("\n[task3] Step A: Training latent classifier …")
    clf, clf_acc = train_classifier(
        z0_tr, lbl_tr, z0_va, lbl_va,
        latent_dim=args.latent_dim, device=device, epochs=40)
    torch.save(clf.state_dict(), f"{OUT_DIR}/task3_classifier.pt")

    # ── Step B: Train symmetry generators ────────────────────────────────
    print("\n[task3] Step B: Training SymmetryGenerators (unsupervised) …")
    sym_gen = SymmetryGenerator(latent_dim=args.latent_dim,
                                 n_generators=args.n_generators)
    tr_losses, va_losses = train_symmetry_generators(
        sym_gen, clf, z0_tr, z0_va, device,
        epochs=args.epochs, lr=args.lr,
        eps=args.eps, lam_inv=1.0, lam_norm=1.0, lam_orth=0.5)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tr_losses, label="Train"); ax.plot(va_losses, label="Val", linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Unsupervised Symmetry Discovery"); ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task3_sym_loss.png", dpi=150, bbox_inches="tight")
    plt.close()
    torch.save(sym_gen.state_dict(), f"{OUT_DIR}/task3_sym_gen.pt")

    # ── Step C: Evaluation ───────────────────────────────────────────────
    print("\n[task3] Step C: Evaluation …")

    # Load supervised Lie generator for alignment comparison
    lie_gen = LieGenerator(latent_dim=args.latent_dim)
    if os.path.exists(LIE_CKPT):
        lie_gen.load_state_dict(torch.load(LIE_CKPT, map_location="cpu"))
        print("[task3] Loaded supervised Lie generator for alignment check")
        alignment_scores = []
        for gi in range(args.n_generators):
            score = alignment_with_lie_generator(
                sym_gen, lie_gen, z0_va[:2000], device, gen_idx=gi)
            alignment_scores.append(score)
        best_gen = int(np.argmax(alignment_scores))
        print(f"  → Generator {best_gen} most aligned with rotation "
              f"(|cos|={alignment_scores[best_gen]:.4f})")
    else:
        best_gen = 0
        print("[task3] No Lie checkpoint found — skipping alignment check")

    # Invariance under flow for each generator
    print("\n[task3] Invariance under flow:")
    for gi in range(args.n_generators):
        invariance_under_flow(sym_gen, clf, z0_va[:2000], lbl_va[:2000],
                               device, eps=args.eps, steps=5, gen_idx=gi)

    # Vector field plots
    for gi in range(args.n_generators):
        plot_vector_field(sym_gen, z0_va[:2000], lbl_va[:2000].numpy(),
                          device, gen_idx=gi,
                          save_path=f"{OUT_DIR}/task3_vecfield_gen{gi}.png")

    # ── Step D: Closure check (Forestano et al. 2301.05638, eq. 14-15) ───────
    # Check whether the discovered generators form a closed Lie algebra.
    # L_closure = sum_{α<β} Tr(C^T_{αβ} C_{αβ})  where
    # C_{αβ} = [J_α, J_β] - sum_γ a_{αβγ} J_γ
    # We approximate J_α(z) as a linear map by computing its Jacobian
    # at a reference point z0 (the mean of the val set).
    if args.n_generators > 1:
        print("\n[task3] Step D: Closure check (Forestano et al.) …")
        sym_gen.eval()
        z_ref = z0_va[:1].to(device).requires_grad_(False)

        # Numerical Jacobian of each generator at z_ref: J_α ∈ R^{d×d}
        d = args.latent_dim
        Js = []
        for gi in range(args.n_generators):
            J = torch.zeros(d, d)
            for k in range(d):
                z_k = z_ref.clone().detach().requires_grad_(True)
                v   = sym_gen(z_k, gi)        # (1, d)
                v[0, k].backward()
                J[:, k] = z_k.grad[0].detach().cpu()
            Js.append(J)

        # Compute commutators [J_α, J_β] = J_α @ J_β - J_β @ J_α
        closure_loss = 0.0
        pairs = [(i, j) for i in range(args.n_generators)
                         for j in range(i+1, args.n_generators)]
        for (a, b) in pairs:
            comm = Js[a] @ Js[b] - Js[b] @ Js[a]   # (d, d)
            # Project commutator onto span of generators (least-squares)
            G_stack = torch.stack(Js, dim=0).view(args.n_generators, -1)  # (Ng, d*d)
            c_flat  = comm.view(-1)                                         # (d*d,)
            # solve min ||G_stack^T @ a - c_flat||^2
            a_coeff, _, _, _ = torch.linalg.lstsq(G_stack.T, c_flat.unsqueeze(1))
            residual = c_flat - (G_stack.T @ a_coeff).squeeze()
            cl = (residual ** 2).sum().item()
            closure_loss += cl
            print(f"  [J_{a}, J_{b}] closure residual: {cl:.6f}")
        print(f"  Total closure loss: {closure_loss:.6f}  "
              f"(≈0 → generators form a Lie algebra)")

    print(f"\n[task3] Done. Outputs saved to {OUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 3 — Unsupervised Symmetry")
    parser.add_argument("--latent_dim",   type=int,   default=16)
    parser.add_argument("--n_generators", type=int,   default=4)
    parser.add_argument("--epochs",       type=int,   default=60)
    parser.add_argument("--batch_size",   type=int,   default=256)
    parser.add_argument("--lr",           type=float, default=5e-4)
    parser.add_argument("--eps",          type=float, default=0.05,
                        help="Flow step size for infinitesimal generator")
    parser.add_argument("--num_workers",  type=int,   default=2)
    args = parser.parse_args()
    main(args)