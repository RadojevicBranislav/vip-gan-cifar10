"""Pravi tabele i grafike poredjenja iz rezultata unakrsne validacije i HPO-a."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results")
rows = json.loads((R / "cv_results.json").read_text())
df = pd.DataFrame(rows)
agg = df.groupby("config").agg(
    fid_mean=("fid", "mean"), fid_std=("fid", "std"),
    is_mean=("is", "mean"), is_std=("is", "std"),
    train_time_s=("train_time_s", "mean"), gen_5000_time_s=("gen_5000_time_s", "mean"),
    params_G=("params_G", "first"), params_D=("params_D", "first"),
).reset_index()
agg["size_G_mb"] = agg["params_G"] * 4 / 1e6
agg.to_csv(R / "cv_summary.csv", index=False)
(R / "cv_summary.md").write_text(agg.round(3).to_markdown(index=False))
df.drop(columns=["loss_d", "loss_g"]).to_csv(R / "cv_folds.csv", index=False)

names = list(agg["config"])
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].bar(names, agg["fid_mean"], yerr=agg["fid_std"], capsize=4, color="#4c72b0")
ax[0].set_title("FID (manje je bolje), srednja vrednost ± std po preklopima")
ax[1].bar(names, agg["is_mean"], yerr=agg["is_std"], capsize=4, color="#55a868")
ax[1].set_title("Inception Score (vece je bolje)")
ax[2].bar(names, agg["train_time_s"], color="#c44e52")
ax[2].set_title("Vreme treniranja po preklopu [s]")
for a in ax:
    a.tick_params(axis="x", rotation=30)
    for l in a.get_xticklabels():
        l.set_ha("right")
fig.tight_layout(); fig.savefig(R / "cv_comparison.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for name in names:
    sub = df[df.config == name]
    ld = np.mean(np.stack(sub["loss_d"].tolist()), axis=0)
    lg = np.mean(np.stack(sub["loss_g"].tolist()), axis=0)
    ax[0].plot(range(1, len(ld) + 1), ld, label=name)
    ax[1].plot(range(1, len(lg) + 1), lg, label=name)
ax[0].set_title("Gubitak diskriminatora (learning curve)"); ax[1].set_title("Gubitak generatora (learning curve)")
for a in ax:
    a.set_xlabel("epoha"); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(R / "learning_curves.png", dpi=140); plt.close(fig)

if (R / "hpo_results.json").exists():
    h = pd.DataFrame(json.loads((R / "hpo_results.json").read_text())["results"])
    (R / "hpo_summary.md").write_text(h.round({"fid": 2, "is": 3, "train_time_s": 1}).to_markdown(index=False))
    pv = h.pivot(index="lr_d", columns="beta1", values="fid")
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    im = ax.imshow(pv.values, cmap="viridis_r")
    ax.set_xticks(range(len(pv.columns)), pv.columns); ax.set_yticks(range(len(pv.index)), pv.index)
    ax.set_xlabel("beta1"); ax.set_ylabel("lr_d"); ax.set_title("HPO: FID")
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            ax.text(j, i, f"{pv.values[i, j]:.0f}", ha="center", va="center", color="w")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(R / "hpo_heatmap.png", dpi=140)
print(agg.round(2).to_string())
