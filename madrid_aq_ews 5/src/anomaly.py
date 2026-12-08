"""Isolation Forest: flag abnormal pollution days (bonus analysis from your model table)."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import config as cfg


def detect(df, out_dir, fig_dir, contamination=0.03):
    cols = [c for c in cfg.POLLUTANTS + cfg.WEATHER_COLS if c in df.columns]
    d = df[cols].dropna()
    Z = StandardScaler().fit_transform(d)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=cfg.SEED).fit(Z)
    d = d.assign(anomaly_score=-iso.score_samples(Z), is_anomaly=(iso.predict(Z) == -1).astype(int))
    d[d.is_anomaly == 1].sort_values("anomaly_score", ascending=False).to_csv(out_dir / "anomaly_days.csv")
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(d.index, d[cfg.TARGET], lw=0.7, color="grey")
    a = d[d.is_anomaly == 1]
    ax.scatter(a.index, a[cfg.TARGET], s=10, color="red", label="Isolation Forest anomaly")
    ax.set_ylabel(cfg.TARGET); ax.legend(); ax.set_title("Abnormal pollution days")
    fig.tight_layout(); fig.savefig(fig_dir / "anomalies.png", dpi=150); plt.close(fig)
    print(f"[info] anomaly detection: {int(d.is_anomaly.sum())} abnormal days flagged")
