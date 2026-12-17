"""
Reads results/*.json written by replication.py and produces:
  fig1_baseline.png      - true vs partial vs random labels, no regularization
  fig2_regularizers.png  - effect of dropout / L2 / both, one panel per noise level
  summary.md             - table of final numbers (mean +- std over seeds)
Usage: python plot.py [--results results] [--out figures]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="figures")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# runs[(p, reg)] = list of history dicts (one per seed)
runs = defaultdict(list)
for path in glob.glob(os.path.join(args.results, "*.json")):
    r = json.load(open(path))
    runs[(r["p"], r["reg"])].append(r["history"])

probs = sorted({k[0] for k in runs})
regs = [r for r in ["none", "dropout", "l2", "both"] if any(k[1] == r for k in runs)]
LABEL = {0.0: "true labels", 1.0: "random labels"}
name_p = lambda p: LABEL.get(p, f"{int(p*100)}% corrupted")


def curve(p, reg, key):
    """mean and std over seeds, per epoch"""
    a = np.array([h[key] for h in runs[(p, reg)]], dtype=float)
    return a.mean(0), a.std(0)


def draw(ax, p, reg, key, **kw):
    m, s = curve(p, reg, key)
    x = np.arange(1, len(m) + 1)
    ax.plot(x, m, **kw)
    ax.fill_between(x, m - s, m + s, alpha=0.2, color=kw.get("color"))


# ---------------- Figure 1: baseline (no regularization) -----------------
if "none" in regs:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for p in probs:
        c = f"C{probs.index(p)}"
        draw(axs[0], p, "none", "train_loss", color=c, label=f"{name_p(p)} (train)")
        draw(axs[0], p, "none", "test_loss", color=c, ls="--", label=f"{name_p(p)} (test)")
        draw(axs[1], p, "none", "train_acc", color=c, label=name_p(p))
        draw(axs[2], p, "none", "test_acc", color=c, label=name_p(p))
    for ax, t in zip(axs, ["Loss (solid train, dashed test)", "Training accuracy (vs. its own labels)",
                           "Test accuracy (true labels)"]):
        ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    axs[0].set_yscale("log")
    axs[2].axhline(0.1, ls=":", c="gray"); axs[2].text(1, 0.11, "chance", color="gray")
    axs[0].legend()
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "fig1_baseline.png"), dpi=200)
    plt.close()

# ---------------- Figure 2: regularizers, one panel per p -----------------
fig, axs = plt.subplots(1, len(probs), figsize=(5 * len(probs), 4), squeeze=False)
colors = {"none": "tab:blue", "dropout": "tab:orange", "l2": "tab:green", "both": "tab:red"}
for ax, p in zip(axs[0], probs):
    for reg in regs:
        draw(ax, p, reg, "train_acc", color=colors[reg], label=f"{reg} (train)")
        draw(ax, p, reg, "test_acc", color=colors[reg], ls="--", label=f"{reg} (test)")
    ax.set_title(name_p(p)); ax.set_xlabel("epoch"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
axs[0][0].set_ylabel("accuracy"); axs[0][0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(args.out, "fig2_regularizers.png"), dpi=200)
plt.close()

# ---------------- Summary table ------------------------------------------
def epochs_to(h, thr=0.99):
    acc = np.array(h["train_acc"])
    hit = np.where(acc >= thr)[0]
    return int(hit[0]) + 1 if len(hit) else None


rows = ["| label noise | regularization | final train acc | final test acc | "
        "acc on corrupted samples | epochs to 99% train acc |",
        "|---|---|---|---|---|---|"]
for p in probs:
    for reg in regs:
        hs = runs[(p, reg)]
        tr = np.array([h["train_acc"][-1] for h in hs])
        te = np.array([h["test_acc"][-1] for h in hs])
        cor = [h["train_acc_corrupted"][-1] for h in hs if h["train_acc_corrupted"][-1] is not None]
        ep = [epochs_to(h) for h in hs]
        reached = [e for e in ep if e is not None]
        cor_s = f"{np.mean(cor):.3f}" if cor else "n/a"
        ep_s = f"{np.mean(reached):.0f} ({len(reached)}/{len(ep)} runs)" if reached else f"never (0/{len(ep)})"
        rows.append(f"| {name_p(p)} | {reg} | {tr.mean():.3f} ± {tr.std():.3f} | "
                    f"{te.mean():.3f} ± {te.std():.3f} | {cor_s} | {ep_s} |")
open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
print("\n".join(rows))
print("figures saved in", args.out)
