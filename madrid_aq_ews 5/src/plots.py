import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


def plot_forecast(index, y, preds, thr, path, title):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(index, y, color="black", lw=1.2, label="Actual")
    for name, p in preds.items():
        ax.plot(index, p, lw=0.9, alpha=0.85, label=name)
    ax.axhline(thr, color="red", ls="--", lw=0.8, label=f"Alert threshold ({thr:g})")
    ax.set_ylabel("ug/m3"); ax.set_title(title); ax.legend(ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pr(y_true, scores, path, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y_true, s)
        ax.plot(r, p, label=name)
    ax.axhline(np.mean(y_true), color="grey", ls=":", label="No-skill")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_ablation(res, path):
    piv = res.pivot(index="model", columns="feature_set", values="RMSE")
    piv = piv[[c for c in ["pollutant", "weather_obs", "weather_fcst"] if c in piv.columns]]
    ax = piv.plot(kind="bar", figsize=(8, 4.5), rot=20)
    ax.set_ylabel("Test RMSE (ug/m3)"); ax.set_title("Effect of adding weather features")
    ax.figure.tight_layout(); ax.figure.savefig(path, dpi=150); plt.close(ax.figure)
