"""Konfiguracije eksperimenata. Svaka konfiguracija se razlikuje po arhitekturi,
funkciji gubitka i/ili strategiji augmentacije."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    name: str
    nz: int = 100            # dimenzija latentnog vektora
    ngf: int = 64            # sirina generatora
    ndf: int = 64            # sirina diskriminatora
    loss: str = "bce"        # bce | lsgan | hinge
    spectral: bool = False   # spektralna normalizacija u diskriminatoru
    augment: bool = False    # diferencijabilna augmentacija ulaza diskriminatora
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    beta1: float = 0.5
    batch_size: int = 128
    epochs: int = 15
    seed: int = 42

    def as_dict(self):
        return asdict(self)


# 5 konfiguracija koje se porede (zahtev uputstva)
CONFIGS = [
    Config("c1_dcgan_bce_base"),
    Config("c2_dcgan_lsgan", loss="lsgan"),
    Config("c3_dcgan_hinge_sn", loss="hinge", spectral=True),
    Config("c4_dcgan_small", nz=64, ngf=32, ndf=32),
    Config("c5_dcgan_bce_augment", augment=True),
]

# Mreza hiperparametara za optimizaciju (na osnovnoj konfiguraciji)
HPO_GRID = {
    "lr_d": [1e-4, 2e-4, 4e-4],
    "beta1": [0.0, 0.5],
}
