"""
Convolutional Variational Autoencoder for MNIST symmetry discovery.

Architecture:
  Encoder: Conv2d layers -> flatten -> (mu, logvar)
  Decoder: linear -> reshape -> ConvTranspose2d layers -> sigmoid

The latent space Z is where all symmetry operators will be learned.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        # Two conv layers: 1 -> 32 -> 64 channels
        # Each halves spatial dims (28 -> 14 -> 7)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)  # 28->14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)  # 14->7
        self.bn1   = nn.BatchNorm2d(32)
        self.bn2   = nn.BatchNorm2d(64)

        self.flatten_dim = 64 * 7 * 7  # = 3136

        self.fc_mu     = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

    def forward(self, x):
        # x: (B, 1, 28, 28)
        h = F.relu(self.bn1(self.conv1(x)))   # (B, 32, 14, 14)
        h = F.relu(self.bn2(self.conv2(h)))   # (B, 64,  7,  7)
        h = h.view(h.size(0), -1)             # (B, 3136)
        mu     = self.fc_mu(h)                # (B, latent_dim)
        logvar = self.fc_logvar(h)            # (B, latent_dim)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim  = latent_dim
        self.flatten_dim = 64 * 7 * 7

        self.fc = nn.Linear(latent_dim, self.flatten_dim)

        self.deconv1 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)  # 7->14
        self.deconv2 = nn.ConvTranspose2d(32,  1, kernel_size=4, stride=2, padding=1)  # 14->28
        self.bn1     = nn.BatchNorm2d(64)
        self.bn2     = nn.BatchNorm2d(32)

    def forward(self, z):
        # z: (B, latent_dim)
        h = F.relu(self.fc(z))                       # (B, 3136)
        h = h.view(h.size(0), 64, 7, 7)              # (B, 64, 7, 7)
        h = F.relu(self.bn2(self.deconv1(h)))        # (B, 32, 14, 14)
        x_recon = torch.sigmoid(self.deconv2(h))     # (B,  1, 28, 28) in [0,1]
        return x_recon


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder    = Encoder(latent_dim)
        self.decoder    = Decoder(latent_dim)

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = mu + eps * std
        eps ~ N(0, I), std = exp(0.5 * logvar)
        This keeps gradients flowing through mu and logvar.
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # At eval time return the mean (deterministic)
            return mu

    def forward(self, x):
        mu, logvar  = self.encoder(x)
        z           = self.reparameterize(mu, logvar)
        x_recon     = self.decoder(z)
        return x_recon, mu, logvar, z

    def encode(self, x):
        """Convenience: return deterministic latent (mean) for downstream tasks."""
        self.eval()
        with torch.no_grad():
            mu, _ = self.encoder(x)
        return mu

    def decode(self, z):
        """Convenience: decode a latent vector."""
        self.eval()
        with torch.no_grad():
            return self.decoder(z)


def vae_loss(x, x_recon, mu, logvar, beta: float = 1.0):
    """
    ELBO loss = reconstruction (BCE) + beta * KL divergence.

    beta=1  : standard VAE (Kingma & Welling 2013)
    beta>1  : beta-VAE — encourages more disentangled latent factors,
              which is desirable for symmetry discovery since each latent
              dimension is more likely to encode an independent factor.

    KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    """
    bce = F.binary_cross_entropy(x_recon, x, reduction='sum')
    kl  = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (bce + beta * kl) / x.size(0)