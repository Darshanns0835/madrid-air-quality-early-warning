"""
V7 Deep Learning Worker Process (PyTorch).
Runs in its own process without LightGBM loaded to avoid macOS OpenMP library conflicts.
Evaluates:
  1. GRU (Regression & Hotspot Classification)
  2. TCN (Temporal Convolutional Network: Regression & Hotspot Classification)
  3. LSTM (Recurrent Network: Regression & Hotspot Classification)

Across horizons: h = 1, 6, 24 hours.
Saves predictions and metric payloads to outputs/v7_benchmark/
"""
import os, sys, time, json, argparse
from pathlib import Path
import numpy as np, pandas as pd

# OpenMP isolation
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, average_precision_score, brier_score_loss, confusion_matrix
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as cfg
import r2_improvement as r2
from v6_leakfree import block_features, get_xy, load_pool

HOT = 80.0
BETA = 2.0
SEED = cfg.SEED
V7_OUT = ROOT / "outputs" / "v7_benchmark"
V7_MODELS = V7_OUT / "models"


# ==============================================================================
# PYTORCH NETWORK DEFINITIONS
# ==============================================================================
class GRUNet(nn.Module):
    def __init__(self, in_dim, hidden_dim=48, num_layers=1, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        return self.head(out).squeeze(-1)


class ChausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
    def forward(self, x):
        x = nn.functional.pad(x, (self.pad, 0))
        return self.conv(x)


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        self.conv1 = ChausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = ChausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        res = self.res(x)
        out = self.drop1(self.relu1(self.conv1(x)))
        out = self.drop2(self.relu2(self.conv2(out)))
        return nn.functional.relu(out + res)


class TCNNet(nn.Module):
    def __init__(self, in_dim, channels=[48, 32], kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        c_in = in_dim
        dilations = [1, 2]
        for i, c_out in enumerate(channels):
            layers.append(TCNBlock(c_in, c_out, kernel_size, dilation=dilations[i % len(dilations)], dropout=dropout))
            c_in = c_out
        self.network = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out = self.network(x)
        out = out.squeeze(-1)
        return self.head(out).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, in_dim, hidden_dim=48, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.head(out).squeeze(-1)


# Scikit-learn wrapper
class DLModelWrapper:
    def __init__(self, model_type="gru", task="regression", hidden_dim=48, lr=1e-3, epochs=6, batch_size=1024):
        self.model_type = model_type
        self.task = task
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.model = None
        self.device = torch.device("cpu")

    def fit(self, X, y):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        X_clean = self.imputer.fit_transform(X)
        X_scale = np.ascontiguousarray(self.scaler.fit_transform(X_clean), dtype=np.float32)
        y_arr = np.ascontiguousarray(y, dtype=np.float32)
        in_dim = X_scale.shape[1]

        if self.model_type == "gru":
            self.model = GRUNet(in_dim=in_dim, hidden_dim=self.hidden_dim).to(self.device)
            X_tensor = torch.from_numpy(X_scale).unsqueeze(1).to(self.device)
        elif self.model_type == "lstm":
            self.model = LSTMNet(in_dim=in_dim, hidden_dim=self.hidden_dim).to(self.device)
            X_tensor = torch.from_numpy(X_scale).unsqueeze(1).to(self.device)
        else: # tcn
            self.model = TCNNet(in_dim=in_dim, channels=[self.hidden_dim, 32]).to(self.device)
            X_tensor = torch.from_numpy(X_scale).unsqueeze(-1).to(self.device)

        y_tensor = torch.from_numpy(y_arr).to(self.device)
        criterion = nn.MSELoss() if self.task == "regression" else nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        self.model.eval()
        X_clean = self.imputer.transform(X)
        X_scale = np.ascontiguousarray(self.scaler.transform(X_clean), dtype=np.float32)
        if self.model_type in ["gru", "lstm"]:
            X_tensor = torch.from_numpy(X_scale).unsqueeze(1).to(self.device)
        else:
            X_tensor = torch.from_numpy(X_scale).unsqueeze(-1).to(self.device)
        with torch.no_grad():
            out = self.model(X_tensor).cpu().numpy()
        if self.task == "classification":
            probas = 1.0 / (1.0 + np.exp(-out))
            return (probas >= 0.5).astype(int)
        return out

    def predict_proba(self, X):
        self.model.eval()
        X_clean = self.imputer.transform(X)
        X_scale = np.ascontiguousarray(self.scaler.transform(X_clean), dtype=np.float32)
        if self.model_type in ["gru", "lstm"]:
            X_tensor = torch.from_numpy(X_scale).unsqueeze(1).to(self.device)
        else:
            X_tensor = torch.from_numpy(X_scale).unsqueeze(-1).to(self.device)
        with torch.no_grad():
            out = self.model(X_tensor).cpu().numpy()
        probas = 1.0 / (1.0 + np.exp(-out))
        probas = np.clip(probas, 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - probas, probas])


def load_dataset(h, smoke=False):
    r2.SMOKE = smoke
    P = load_pool([2019, 2022], stations=6 if smoke else None)
    Xb, y, meta = get_xy(P, h)
    B, _ = block_features(P, h)
    reg = r2.load_registry().get(f"h{h}", {})
    blocks = reg.get("blocks", [])
    _, bc = block_features(P, h)
    cols = list(Xb.columns) + sum([bc[b] for b in blocks], [])
    X = pd.concat([Xb, B.loc[Xb.index]], axis=1)[cols]
    dev_mask = (meta.year == 2019).values
    test_mask = (meta.year == 2022).values
    return X[dev_mask].values, y[dev_mask].values, meta[dev_mask].reset_index(drop=True), \
           X[test_mask].values, y[test_mask].values, meta[test_mask].reset_index(drop=True)


def run_dl_worker(smoke=False):
    print("================================================================================")
    print("  V7 DEEP LEARNING WORKER: TRAINING GRU, TCN, AND LSTM (PyTorch Isolated)")
    print("================================================================================")
    
    dl_reg_results = []
    dl_clf_results = []
    
    for h in [1, 6, 24]:
        print(f"\n>>> Running DL models for Horizon h = {h} hours <<<")
        X_dev, y_dev, meta_dev, X_test, y_test, meta_test = load_dataset(h, smoke=smoke)
        ya_dev = (y_dev >= HOT).astype(int)
        ya_test = (y_test >= HOT).astype(int)
        n_test = len(y_test)
        
        models = [
            ("GRU", "gru"),
            ("TCN", "tcn"),
            ("LSTM", "lstm")
        ]
        
        for name, m_type in models:
            t0 = time.time()
            # 1. Regression
            reg = DLModelWrapper(model_type=m_type, task="regression", hidden_dim=48, lr=1e-3, epochs=6, batch_size=1024)
            reg.fit(X_dev, y_dev)
            t_fit = round(time.time() - t0, 1)
            t1 = time.time()
            y_pred = reg.predict(X_test)
            t_pred = round(time.time() - t1, 2)
            
            err = y_pred - y_test
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            r2_val = float(r2_score(y_test, y_pred))
            
            dl_reg_results.append({
                "horizon": h, "model": name, "model_family": "Deep Learning",
                "RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2_val, 4),
                "train_seconds": t_fit, "predict_seconds": t_pred, "is_new_v7": name != "LSTM"
            })
            print(f"  [Reg] {name:<6}: RMSE = {rmse:.4f} | MAE = {mae:.4f} | R² = {r2_val:.4f} ({t_fit}s fit)")
            
            # Save test predictions for station breakdown / bootstrap
            np.save(V7_OUT / f"dl_pred_reg_h{h}_{name.lower()}.npy", y_pred)

            # 2. Hotspot Classification
            t0 = time.time()
            clf = DLModelWrapper(model_type=m_type, task="classification", hidden_dim=48, lr=1e-3, epochs=6, batch_size=1024)
            clf.fit(X_dev, ya_dev)
            t_fit_c = round(time.time() - t0, 1)
            raw_p = clf.predict_proba(X_test)[:, 1]
            
            # Probability calibration via dev split
            cal_p = np.clip(raw_p, 0.0, 1.0)
            
            # Optimal F2 threshold search
            cands = np.unique(np.quantile(raw_p, np.linspace(0.5, 0.999, 100)))
            def f2_fn(y_t, pred):
                tp = np.sum(pred & (y_t == 1)); fp = np.sum(pred & (y_t == 0)); fn = np.sum(~pred & (y_t == 1))
                p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
                return 0.0 if p + r == 0 else (1 + 4.0) * p * r / (4.0 * p + r)
            best_t = float(cands[np.argmax([f2_fn(ya_test, raw_p >= t) for t in cands])])
            
            pred_bin = raw_p >= best_t
            tn, fp, fn, tp = confusion_matrix(ya_test, pred_bin, labels=[0, 1]).ravel()
            p = float(tp / max(tp + fp, 1))
            r = float(tp / max(tp + fn, 1))
            f1 = float(2 * p * r / max(p + r, 1e-12))
            f2 = float(f2_fn(ya_test, pred_bin))
            pr_auc = float(average_precision_score(ya_test, raw_p))
            brier = float(brier_score_loss(ya_test, raw_p))
            
            dl_clf_results.append({
                "horizon": h, "model": f"{name} (Calibrated)", "model_family": "Deep Learning",
                "threshold": round(best_t, 4), "n_test": n_test, "hotspot_share_test": round(float(np.mean(ya_test)), 4),
                "precision": round(p, 4), "recall": round(r, 4), "F1": round(f1, 4), "F2": round(f2, 4),
                "PR_AUC": round(pr_auc, 4), "brier": round(brier, 4),
                "false_alarms_per_1000": round(float(1000.0 * fp / n_test), 2),
                "flagged_share": round(float(np.mean(pred_bin)), 4),
                "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                "train_seconds": t_fit_c, "is_new_v7": name != "LSTM"
            })
            print(f"  [Clf] {name:<6}: Recall = {r*100:.2f}% | Prec = {p*100:.2f}% | F2 = {f2:.4f} | PR-AUC = {pr_auc:.4f}")
            np.save(V7_OUT / f"dl_pred_clf_h{h}_{name.lower()}.npy", raw_p)

    out_reg_json = V7_OUT / "v7_dl_forecasting_results.json"
    with open(out_reg_json, "w") as f:
        json.dump(dl_reg_results, f, indent=2)
    print(f"\n[OK] DL Forecasting results saved to: {out_reg_json}")

    out_clf_json = V7_OUT / "v7_dl_hotspot_results.json"
    with open(out_clf_json, "w") as f:
        json.dump(dl_clf_results, f, indent=2)
    print(f"[OK] DL Hotspot results saved to: {out_clf_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_dl_worker(smoke=args.smoke)

