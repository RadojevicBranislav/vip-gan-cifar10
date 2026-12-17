"""Ucitavanje CIFAR-10 skupa podataka i podela na k preklopa (k-fold)."""
import numpy as np
import torch
from torchvision.datasets import CIFAR10


def load_cifar10(root: str = "data", train: bool = True) -> torch.Tensor:
    """Vraca uint8 tenzor oblika (N, 3, 32, 32)."""
    ds = CIFAR10(root=root, train=train, download=True)
    return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] -> float [-1,1], kao sto ocekuje tanh na izlazu generatora."""
    return x_uint8.float().div(127.5).sub(1.0)


def kfold_indices(n: int, k: int, seed: int):
    """Vraca listu (train_idx, val_idx) za k preklopa sa fiksiranim seed-om."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    out = []
    for i in range(k):
        val = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((tr, val))
    return out
