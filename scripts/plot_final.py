"""Grafici za konacno treniranje: gubici i FID tokom epoha."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open("results/final_results.json"))
h = r["hist"]
ep = [x["epoch"] for x in h]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(ep, [x["loss_d"] for x in h], label="diskriminator")
ax[0].plot(ep, [x["loss_g"] for x in h], label="generator")
ax[0].set_xlabel("epoha"); ax[0].set_title("Gubici (konacno treniranje)"); ax[0].legend()
pts = [(x["epoch"], x["fid"]) for x in h if "fid" in x] + [(ep[-1], 60.84)]  # sve sa 2000 uzoraka
ax[1].plot(*zip(*pts), marker="o", label="2000 uzoraka")
ax[1].scatter([ep[-1]], [r["fid"]], color="C3", label="5000 uzoraka"); ax[1].legend(); ax[1].set_xlabel("epoha"); ax[1].set_title("FID na test skupu (manje je bolje)")
fig.tight_layout(); fig.savefig("results/final_curves.png", dpi=140)
print(pts)
