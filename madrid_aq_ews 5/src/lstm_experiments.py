"""Find the best LSTM setting quickly (without re-running Random Forest / LightGBM).

    python src/lstm_experiments.py --horizon 6 --set weather_traffic
    python src/lstm_experiments.py --horizon 6 --set weather_fcst

Prints validation/test RMSE for several LSTM settings and saves outputs/lstm_experiments_h<h>_<set>.csv.
Compare the printed test RMSE with the LightGBM value from your main run (the number to beat).
Then run the main pipeline with the winning flags, e.g.
    python src/stage2_station_pipeline_v4.py --horizon 6 --lstm-hidden 64 --lstm-lr 0.0005 --lstm-seeds 3 --lstm-residual
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("v4", HERE / "stage2_station_pipeline_v4.py")
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)
import config as cfg

ap = argparse.ArgumentParser()
ap.add_argument("--horizon", type=int, default=6)
ap.add_argument("--set", default="weather_traffic", choices=v4.SETS)
ap.add_argument("--minutes", type=float, default=4.0, help="time cap per training")
ap.add_argument("--quick", action="store_true", help="1 seed only (faster)")
args = ap.parse_args()

P, _ = v4.load_all()
X, y, meta = v4.build(P, args.horizon, args.set)
tr, va, te = v4.split_masks(meta)
Sq, St = v4.seq_inputs(P, X, args.set)
base = X["NO2_lag0"].values
seeds = [42] if args.quick else [42, 43, 44]
common = dict(batch=256, max_seconds=args.minutes * 60, layers=1, patience=10, epochs=80)
CONFIGS = {
    "A: old setting (32 units, lr 1e-3, 1 seed)": dict(common, hidden=32, lr=1e-3, patience=5, batch=512, epochs=40, seeds=[42], residual=False, refit=False),
    "B: 64 units, lr 5e-4, seeds averaged": dict(common, hidden=64, lr=5e-4, seeds=seeds, residual=False, refit=False),
    "C: B + predict change from current NO2": dict(common, hidden=64, lr=5e-4, seeds=seeds, residual=True, refit=False),
    "D: C with 2 LSTM layers": dict(common, hidden=64, lr=5e-4, layers=2, seeds=seeds, residual=True, refit=False),
    "E: C + refit on train+validation": dict(common, hidden=64, lr=5e-4, seeds=seeds, residual=True, refit=True),
}
rm = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
yv, yt = y[va].values, y[te].values
rows = []
for name, p in CONFIGS.items():
    print(f"\n=== {name} ===", flush=True)
    res = v4.run_lstm_process(Sq, St, y, base, tr, va, te, dict(p), args.minutes, name)
    if res is None:
        continue
    pv, pt, pr = res
    r = {"setting": name, "val_RMSE": rm(yv, pv), "test_RMSE": rm(yt, pt), "test_MAE": mae(yt, pt),
         "test_R2": 1 - np.sum((yt - pt) ** 2) / np.sum((yt - yt.mean()) ** 2)}
    if pr is not None:
        r["test_RMSE_refit"] = rm(yt, pr)
    rows.append(r)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

out = pd.DataFrame(rows)
(cfg.OUT).mkdir(exist_ok=True, parents=True)
out.round(4).to_csv(cfg.OUT / f"lstm_experiments_h{args.horizon}_{args.set}.csv", index=False)
pd.set_option("display.width", 200)
print(f"\n=========== LSTM settings, horizon {args.horizon} h, inputs = {args.set} (lower RMSE is better) ===========")
print(out.round(3).to_string(index=False))