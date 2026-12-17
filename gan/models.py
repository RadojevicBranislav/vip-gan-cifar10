"""DCGAN generator i diskriminator sa konfigurabilnom sirinom i latentnim prostorom."""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def _init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    """z (nz) -> 4x4 -> 8x8 -> 16x16 -> 32x32 slika, izlaz tanh u [-1,1]."""

    def __init__(self, nz: int = 100, ngf: int = 64):
        super().__init__()
        self.nz = nz
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf), nn.ReLU(True),
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1),
            nn.Tanh(),
        )
        self.apply(_init)

    def forward(self, z):
        return self.net(z.view(z.size(0), self.nz, 1, 1))


class Discriminator(nn.Module):
    """Slika 32x32 -> jedan logit (stvarna/lazna). Opciono spektralna normalizacija."""

    def __init__(self, ndf: int = 64, spectral: bool = False):
        super().__init__()
        norm = spectral_norm if spectral else (lambda m: m)
        bn = (lambda c: nn.Identity()) if spectral else nn.BatchNorm2d
        self.net = nn.Sequential(
            norm(nn.Conv2d(3, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            norm(nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=spectral)), bn(ndf * 2), nn.LeakyReLU(0.2, True),
            norm(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=spectral)), bn(ndf * 4), nn.LeakyReLU(0.2, True),
            norm(nn.Conv2d(ndf * 4, 1, 4, 1, 0)),
        )
        if not spectral:
            self.apply(_init)

    def forward(self, x):
        return self.net(x).view(-1)
