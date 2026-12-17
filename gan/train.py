"""Treniranje jedne GAN konfiguracije uz MLflow evidenciju."""
import time

import mlflow
import torch
import torchvision.utils as vutils

from .augment import diff_augment
from .config import Config
from .data import to_float
from .evaluate import fid_is, generate_uint8
from .losses import d_loss, g_loss
from .models import Discriminator, Generator
from .utils import count_params, get_device, set_seed


def train_one(cfg: Config, train_u8: torch.Tensor, val_u8: torch.Tensor,
              log_prefix: str = "", eval_every: int = 0, save_dir: str | None = None):
    """Trenira GAN na train_u8 i vraca (FID, IS, istorija) u odnosu na val_u8.
    Pretpostavlja da je aktivan MLflow run."""
    device = get_device()
    set_seed(cfg.seed)
    G = Generator(cfg.nz, cfg.ngf).to(device)
    D = Discriminator(cfg.ndf, cfg.spectral).to(device)
    oG = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=(cfg.beta1, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, 0.999))

    data = to_float(train_u8).to(device)          # ceo skup u GPU memoriji radi brzine
    n = data.size(0)
    steps = n // cfg.batch_size
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    fixed_z = torch.randn(64, cfg.nz, device=device, generator=gen)
    hist = []
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        perm = torch.randperm(n, device=device, generator=gen)
        ld = lg = 0.0
        for i in range(steps):
            real = data[perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]]
            z = torch.randn(real.size(0), cfg.nz, device=device, generator=gen)
            fake = G(z)
            ra, fa = (diff_augment(real), diff_augment(fake.detach())) if cfg.augment else (real, fake.detach())
            lossD = d_loss(cfg.loss, D(ra), D(fa))
            oD.zero_grad(set_to_none=True); lossD.backward(); oD.step()
            fk = diff_augment(fake) if cfg.augment else fake
            lossG = g_loss(cfg.loss, D(fk))
            oG.zero_grad(set_to_none=True); lossG.backward(); oG.step()
            ld += lossD.item() if i % 20 == 0 else 0
            lg += lossG.item() if i % 20 == 0 else 0
        k = len(range(0, steps, 20))
        rec = {"epoch": ep, "loss_d": ld / k, "loss_g": lg / k, "time_s": time.time() - t0}
        if eval_every and ep % eval_every == 0 and ep != cfg.epochs:
            rec["fid"], rec["is"] = fid_is(G, cfg.nz, val_u8, device, n_gen=2000)
            mlflow.log_metric(f"{log_prefix}fid_epoch", rec["fid"], step=ep)
        hist.append(rec)
        mlflow.log_metric(f"{log_prefix}loss_d", rec["loss_d"], step=ep)
        mlflow.log_metric(f"{log_prefix}loss_g", rec["loss_g"], step=ep)
    train_time = time.time() - t0

    t1 = time.time()
    fid, isc = fid_is(G, cfg.nz, val_u8, device)
    infer_time = (time.time() - t1)
    # vreme same inferencije (generisanje 5000 slika)
    torch.cuda.synchronize() if device.type == "cuda" else None
    t2 = time.time(); generate_uint8(G, 5000, cfg.nz, device)
    gen_time = time.time() - t2

    mlflow.log_metrics({f"{log_prefix}fid": fid, f"{log_prefix}inception_score": isc,
                        f"{log_prefix}train_time_s": train_time,
                        f"{log_prefix}gen_5000_time_s": gen_time,
                        f"{log_prefix}params_G": count_params(G),
                        f"{log_prefix}params_D": count_params(D),
                        f"{log_prefix}size_G_mb": count_params(G) * 4 / 1e6})
    G.eval()
    with torch.no_grad():
        grid = vutils.make_grid(G(fixed_z).cpu(), nrow=8, normalize=True, value_range=(-1, 1))
    if save_dir:
        import os
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{cfg.name}_samples.png")
        vutils.save_image(grid, path)
        mlflow.log_artifact(path)
    return {"fid": fid, "is": isc, "train_time_s": train_time, "gen_time_s": gen_time,
            "params_G": count_params(G), "params_D": count_params(D), "hist": hist,
            "state_G": {k: v.cpu() for k, v in G.state_dict().items()}}
