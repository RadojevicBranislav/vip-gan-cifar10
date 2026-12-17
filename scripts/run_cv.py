"""3-fold unakrsna validacija za 5 konfiguracija. Primenjuje najbolje hiperparametre iz HPO-a.
Za svaki preklop: trening na 2/3 podataka, FID/IS na izdvojenom 1/3."""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlflow

from gan.config import CONFIGS
from gan.data import kfold_indices, load_cifar10
from gan.train import train_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--subset", type=int, default=20000)
    a = p.parse_args()

    hpo = json.loads(Path("results/hpo_results.json").read_text())["best"]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("gan-cifar10-cv")
    x = load_cifar10()
    splits = kfold_indices(len(x), a.folds, seed=0)

    rows = []
    for base in CONFIGS:
        cfg = dataclasses.replace(base, lr_d=hpo["lr_d"], beta1=hpo["beta1"], epochs=a.epochs)
        for f, (tr, va) in enumerate(splits):
            with mlflow.start_run(run_name=f"{cfg.name}_fold{f}"):
                mlflow.log_params(cfg.as_dict())
                mlflow.log_params({"fold": f, "folds": a.folds, "subset": a.subset})
                r = train_one(cfg, x[tr[:a.subset]], x[va], save_dir="results/cv_samples")
            rows.append({"config": cfg.name, "fold": f, "fid": r["fid"], "is": r["is"],
                         "train_time_s": r["train_time_s"], "gen_5000_time_s": r["gen_time_s"],
                         "params_G": r["params_G"], "params_D": r["params_D"],
                         "loss_d": [h["loss_d"] for h in r["hist"]],
                         "loss_g": [h["loss_g"] for h in r["hist"]]})
            print({k: v for k, v in rows[-1].items() if not k.startswith("loss")}, flush=True)
            Path("results").mkdir(exist_ok=True)
            Path("results/cv_results.json").write_text(json.dumps(rows))



if __name__ == "__main__":
    main()
