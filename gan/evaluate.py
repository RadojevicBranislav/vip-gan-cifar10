"""Metrike kvaliteta generisanih slika: FID i Inception Score (torch-fidelity)."""
import torch
from torch.utils.data import Dataset
from torch_fidelity import calculate_metrics


class _TensorImages(Dataset):
    """Omotac oko uint8 tenzora (N,3,32,32) koji torch-fidelity ocekuje."""

    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


@torch.no_grad()
def generate_uint8(G, n, nz, device, seed=0, batch=500):
    g = torch.Generator(device=device).manual_seed(seed)
    G.eval()
    out = []
    for i in range(0, n, batch):
        z = torch.randn(min(batch, n - i), nz, device=device, generator=g)
        x = G(z).add(1).mul(127.5).clamp(0, 255).round().to(torch.uint8)
        out.append(x.cpu())
    G.train()
    return torch.cat(out)


def fid_is(G, nz, real_uint8, device, n_gen=5000, seed=0):
    fake = generate_uint8(G, n_gen, nz, device, seed)
    m = calculate_metrics(
        input1=_TensorImages(fake), input2=_TensorImages(real_uint8[:n_gen]),
        cuda=device.type == "cuda", isc=True, fid=True, verbose=False, batch_size=250, save_cpu_ram=True,
    )
    return float(m["frechet_inception_distance"]), float(m["inception_score_mean"])
