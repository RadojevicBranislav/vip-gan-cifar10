"""Optimizacija hiperparametara (mreza lr_d x beta1) na osnovnoj konfiguraciji.
Trening na 1 preklopu, vrednovanje FID-om na izdvojenom delu (validacija)."""
import argparse
import dataclasses
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlflow

from gan.config import CONFIGS, HPO_GRID
from gan.data import kfold_indices, load_cifar10
from gan.train import train_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--subset", type=int, default=20000, help="broj slika za trening (ubrzanje)")
    a = p.parse_args()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("gan-cifar10-hpo")
    x = load_cifar10()
    tr, va = kfold_indices(len(x), 5, seed=0)[0]
    train_u8, val_u8 = x[tr[:a.subset]], x[va]

    base = CONFIGS[0]
    results = []
    for lr_d, b1 in itertools.product(HPO_GRID["lr_d"], HPO_GRID["beta1"]):
        cfg = dataclasses.replace(base, name=f"hpo_lrd{lr_d}_b1{b1}", lr_d=lr_d, beta1=b1, epochs=a.epochs)
        with mlflow.start_run(run_name=cfg.name):
            mlflow.log_params(cfg.as_dict())
            mlflow.log_param("subset", a.subset)
            r = train_one(cfg, train_u8, val_u8, save_dir="results/hpo_samples")
        results.append({"lr_d": lr_d, "beta1": b1, "fid": r["fid"], "is": r["is"],
                        "train_time_s": r["train_time_s"]})
        print(results[-1], flush=True)
    best = min(results, key=lambda r: r["fid"])
    Path("results").mkdir(exist_ok=True)
    Path("results/hpo_results.json").write_text(json.dumps({"results": results, "best": best}, indent=2))
    print("NAJBOLJE:", best)



if __name__ == "__main__":
    main()
