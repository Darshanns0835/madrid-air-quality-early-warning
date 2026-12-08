"""Runs the LSTM (ensemble of seeds, optional residual target, optional refit on train+validation)
in its OWN process (no LightGBM loaded) -> avoids the macOS OpenMP freeze.
Called by stage2_station_pipeline_v4.py / lstm_experiments.py; you normally never run this by hand."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

d, outp, params = np.load(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
seeds = params.pop("seeds", [42])
residual = bool(params.pop("residual", False))
refit = bool(params.pop("refit", False))

if os.environ.get("LSTM_MOCK") == "1":                      # only for testing without PyTorch
    from sklearn.linear_model import Ridge

    class LSTMRegressor:
        epochs_run, best_epoch = 1, 3
        def __init__(self, **k): pass
        def _f(self, S, T): return np.hstack([S.reshape(len(S), -1), T])
        def fit(self, S, T, y, Sv, Tv, yv, label=""): self.r = Ridge(1.0).fit(self._f(S, T), y); return self
        def fit_fixed(self, S, T, y, epochs, label=""): self.r = Ridge(1.0).fit(self._f(S, T), y); return self
        def predict(self, S, T): return self.r.predict(self._f(S, T))
else:
    from lstm_model import LSTMRegressor

b_tr, b_va, b_te = (d["b_tr"], d["b_va"], d["b_te"]) if residual else (0.0, 0.0, 0.0)
y_tr, y_va = d["y_tr"] - b_tr, d["y_va"] - b_va
pv_l, pt_l, pr_l, ep_l = [], [], [], []
for s in seeds:
    lm = LSTMRegressor(seed=int(s), **params).fit(d["Sq_tr"], d["St_tr"], y_tr, d["Sq_va"], d["St_va"], y_va,
                                                 label=f" s{s}")
    pv_l.append(lm.predict(d["Sq_va"], d["St_va"]) + b_va)
    pt_l.append(lm.predict(d["Sq_te"], d["St_te"]) + b_te)
    ep_l.append(lm.best_epoch)
    if refit:
        Sq_all = np.concatenate([d["Sq_tr"], d["Sq_va"]]); St_all = np.concatenate([d["St_tr"], d["St_va"]])
        y_all = np.concatenate([y_tr, y_va])
        lm2 = LSTMRegressor(seed=int(s), **params).fit_fixed(Sq_all, St_all, y_all, max(lm.best_epoch, 3),
                                                            label=f" s{s}")
        pr_l.append(lm2.predict(d["Sq_te"], d["St_te"]) + b_te)
np.savez(outp, pv=np.mean(pv_l, axis=0), pt=np.mean(pt_l, axis=0),
         pr=np.mean(pr_l, axis=0) if refit else np.array([]), epochs=np.array(ep_l))
print("      LSTM worker finished", flush=True)