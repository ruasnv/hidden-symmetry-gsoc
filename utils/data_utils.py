"""
Data utilities: load MNIST (digits 1 & 2), rotate in 30° steps, cache to disk.

Design rationale
----------------
* We keep only digits 1 and 2 to limit memory and compute.
* Rotating at 0°, 30°, …, 330° gives 12 versions of every image.
* We cache the result as a single compressed .npz file so we never recompute.
* The PyTorch Dataset returns (original, rotated, angle_rad, label) tuples
  which are everything Tasks 2 and 3 need.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ANGLES_DEG  = list(range(0, 360, 30))          # [0, 30, 60, ..., 330]
ANGLES_RAD  = [a * np.pi / 180 for a in ANGLES_DEG]
DIGITS      = [1, 2]
CACHE_FILE  = "data/rotated_mnist.npz"


# ---------------------------------------------------------------------------
# Step 1: Build and cache the rotated dataset
# ---------------------------------------------------------------------------

def build_rotated_mnist(root: str = "./data", cache_path: str = CACHE_FILE,
                        force_rebuild: bool = False):
    """
    Loads MNIST, filters digits 1 and 2, generates 12 rotated copies of
    each image, and saves everything to a compressed .npz file.

    Returns
    -------
    images  : (N, 28, 28)  float32 in [0,1]  — N = n_samples * 12
    originals: (N, 28, 28) float32            — the un-rotated source image
    angles  : (N,)         float32            — rotation in radians
    labels  : (N,)         int64              — digit class (1 or 2)
    """
    os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)

    if os.path.exists(cache_path) and not force_rebuild:
        print(f"[data] Loading cached dataset from {cache_path}")
        data = np.load(cache_path)
        return data["images"], data["originals"], data["angles"], data["labels"]

    print("[data] Building rotated MNIST dataset …")

    # Raw MNIST (train + test merged for more samples)
    raw_train = datasets.MNIST(root=root, train=True,  download=True)
    raw_test  = datasets.MNIST(root=root, train=False, download=True)

    def filter_and_extract(dataset):
        imgs, lbls = [], []
        for img, lbl in dataset:
            if lbl in DIGITS:
                imgs.append(np.array(img, dtype=np.float32) / 255.0)
                lbls.append(lbl)
        return np.array(imgs), np.array(lbls, dtype=np.int64)

    train_imgs, train_lbls = filter_and_extract(raw_train)
    test_imgs,  test_lbls  = filter_and_extract(raw_test)
    all_imgs = np.concatenate([train_imgs, test_imgs], axis=0)
    all_lbls = np.concatenate([train_lbls, test_lbls], axis=0)

    print(f"[data] Filtered: {len(all_imgs)} images (digits 1 & 2)")

    # Build rotated copies
    rotated_imgs = []
    original_imgs = []
    angle_arr    = []
    label_arr    = []

    for idx, (img, lbl) in enumerate(zip(all_imgs, all_lbls)):
        pil_img = Image.fromarray((img * 255).astype(np.uint8), mode='L')
        for angle_deg, angle_rad in zip(ANGLES_DEG, ANGLES_RAD):
            rotated = pil_img.rotate(angle_deg, resample=Image.BILINEAR, expand=False)
            rotated_np = np.array(rotated, dtype=np.float32) / 255.0
            rotated_imgs.append(rotated_np)
            original_imgs.append(img)
            angle_arr.append(angle_rad)
            label_arr.append(lbl)

        if (idx + 1) % 5000 == 0:
            print(f"[data]   processed {idx+1}/{len(all_imgs)} images")

    images    = np.array(rotated_imgs,  dtype=np.float32)   # (N, 28, 28)
    originals = np.array(original_imgs, dtype=np.float32)   # (N, 28, 28)
    angles    = np.array(angle_arr,     dtype=np.float32)   # (N,)
    labels    = np.array(label_arr,     dtype=np.int64)     # (N,)

    np.savez_compressed(cache_path, images=images, originals=originals,
                        angles=angles, labels=labels)
    print(f"[data] Saved to {cache_path}  |  total samples: {len(images)}")
    return images, originals, angles, labels


# ---------------------------------------------------------------------------
# Step 2: PyTorch Dataset
# ---------------------------------------------------------------------------

class RotatedMNISTDataset(Dataset):
    """
    Returns tuples: (original_img, rotated_img, angle_rad, label)
    All images as tensors of shape (1, 28, 28).
    """

    def __init__(self, images, originals, angles, labels,
                 split: str = "train", train_frac: float = 0.8,
                 seed: int = 42):
        """
        Args:
            split      : "train" | "val" | "test"
            train_frac : fraction of data used for training (remainder split 50/50 val/test)
        """
        N = len(images)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(N)

        n_train = int(N * train_frac)
        n_val   = int(N * (1 - train_frac) / 2)

        if split == "train":
            idx = idx[:n_train]
        elif split == "val":
            idx = idx[n_train: n_train + n_val]
        else:  # test
            idx = idx[n_train + n_val:]

        self.images    = images[idx]
        self.originals = originals[idx]
        self.angles    = angles[idx]
        self.labels    = labels[idx]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        orig = torch.tensor(self.originals[idx]).unsqueeze(0)   # (1, 28, 28)
        rot  = torch.tensor(self.images[idx]).unsqueeze(0)      # (1, 28, 28)
        ang  = torch.tensor(self.angles[idx], dtype=torch.float32)
        lbl  = torch.tensor(self.labels[idx], dtype=torch.long)
        return orig, rot, ang, lbl


# ---------------------------------------------------------------------------
# Step 3: DataLoader factories
# ---------------------------------------------------------------------------

def get_dataloaders(cache_path: str = CACHE_FILE, batch_size: int = 128,
                    num_workers: int = 2, root: str = "./data"):
    """
    Returns (train_loader, val_loader, test_loader).
    """
    images, originals, angles, labels = build_rotated_mnist(
        root=root, cache_path=cache_path)

    splits = {}
    for split in ("train", "val", "test"):
        ds = RotatedMNISTDataset(images, originals, angles, labels, split=split)
        splits[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=True, drop_last=False)
        print(f"[data] {split:5s}: {len(ds):>7,} samples")

    return splits["train"], splits["val"], splits["test"]