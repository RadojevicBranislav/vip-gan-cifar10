"""Konacno treniranje najbolje konfiguracije na celom trening skupu (50k) i
vrednovanje na zvanicnom test skupu (10k)."""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlflow
import torch

from gan.config import CONFIGS
from gan.data import load_cifar10
from gan.train import train_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--epochs", type=int, default=50)
    a = p.parse_args()

    hpo = json.loads(Path("results/hpo_results.json").read_text())["best"]
    base = next(c for c in CONFIGS if c.name == a.config)
    cfg = dataclasses.replace(base, lr_d=hpo["lr_d"], beta1=hpo["beta1"], epochs=a.epochs, name="final_" + base.name)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("gan-cifar10-final")
    train, test = load_cifar10(train=True), load_cifar10(train=False)
    with mlflow.start_run(run_name=cfg.name):
        mlflow.log_params(cfg.as_dict())
        r = train_one(cfg, train, test, eval_every=10, save_dir="results")
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(r["state_G"], f"checkpoints/{cfg.name}_G.pt")
    Path("results/final_results.json").write_text(json.dumps(
        {k: v for k, v in r.items() if k != "state_G"} | {"config": cfg.as_dict()}, indent=1))
    print({k: v for k, v in r.items() if k not in ("state_G", "hist")})



if __name__ == "__main__":
    main()
