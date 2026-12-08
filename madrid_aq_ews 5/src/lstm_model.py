"""LSTM forecaster (PyTorch). Input: last SEQ_LEN hours/days of variables per sample.
Optional 'static' vector = things known for the target time (calendar, station, forecast weather),
concatenated after the LSTM. Early stopping + learning-rate decay on the validation set.

fit(...)        train on the training set, stop early on the validation set (records best_epoch)
fit_fixed(...)  retrain on train+validation for a fixed number of epochs (no validation set)"""
import time

import numpy as np
import config as cfg


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def make_sequences(S, positions, seq_len=cfg.SEQ_LEN):
    return np.stack([S[p - seq_len + 1: p + 1] for p in positions]).astype("float32")


class LSTMRegressor:
    def __init__(self, hidden=64, epochs=80, patience=10, lr=5e-4, batch=256, seed=cfg.SEED,
                 verbose=True, max_seconds=None, layers=1, dropout=0.2):
        self.hidden, self.epochs, self.patience = hidden, epochs, patience
        self.lr, self.batch, self.seed = lr, batch, seed
        self.verbose, self.max_seconds = verbose, max_seconds
        self.layers, self.dropout = layers, dropout
        self.epochs_run = 0
        self.best_epoch = 1

    # ---- internals -----------------------------------------------------------------
    def _st(self, St):
        return ((St - self.st_mu) / self.st_sd).astype("float32")

    def _init(self, Sq, St, y):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.torch = torch
        self.y_mu, self.y_sd = float(np.mean(y)), float(np.std(y)) + 1e-8
        self.st_mu = St.mean(axis=0)
        self.st_sd = St.std(axis=0) + 1e-8
        n_feat, n_static, hid = Sq.shape[2], St.shape[1], self.hidden
        layers, drop = self.layers, self.dropout

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(n_feat, hid, num_layers=layers, batch_first=True,
                                 dropout=drop if layers > 1 else 0.0)
                s.head = nn.Sequential(nn.Linear(hid + n_static, 32), nn.ReLU(),
                                       nn.Dropout(drop), nn.Linear(32, 1))

            def forward(s, seq, st):
                out, _ = s.lstm(seq)
                return s.head(torch.cat([out[:, -1, :], st], dim=1)).squeeze(1)

        self.net = Net()

    def _run(self, Sq, St, y, val=None, epochs=None, label=""):
        torch, net = self.torch, self.net
        nn = torch.nn
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3) if val is not None else None
        loss_fn = nn.MSELoss()
        t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        Xs, Ts, ys = t(Sq), t(self._st(St)), t((y - self.y_mu) / self.y_sd)
        if val is not None:
            Xv, Tv, yv = t(val[0]), t(self._st(val[1])), t((val[2] - self.y_mu) / self.y_sd)
        n_ep = epochs if epochs is not None else self.epochs
        t0 = time.time()
        best, wait, state = np.inf, 0, None
        for ep in range(n_ep):
            net.train()
            perm = torch.randperm(len(ys))
            for i in range(0, len(ys), self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                loss = loss_fn(net(Xs[idx], Ts[idx]), ys[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            self.epochs_run = ep + 1
            if val is not None:
                net.eval()
                with torch.no_grad():
                    v = loss_fn(net(Xv, Tv), yv).item()
                sched.step(v)
                if v < best - 1e-5:
                    best, wait, self.best_epoch = v, 0, ep + 1
                    state = {k: x.clone() for k, x in net.state_dict().items()}
                else:
                    wait += 1
                if self.verbose:
                    print(f"      LSTM{label} epoch {ep + 1:>3}/{n_ep}  val_loss={v:.4f}  best={best:.4f}  "
                          f"elapsed={(time.time() - t0) / 60:.1f} min", flush=True)
                if wait >= self.patience:
                    break
            elif self.verbose and (ep + 1) % 10 == 0:
                print(f"      LSTM{label} refit epoch {ep + 1}/{n_ep}", flush=True)
            if self.max_seconds and time.time() - t0 > self.max_seconds:
                print(f"      LSTM{label}: time budget reached", flush=True)
                break
        if val is not None and state is not None:
            net.load_state_dict(state)

    # ---- public API -----------------------------------------------------------------
    def fit(self, Sq_tr, St_tr, y_tr, Sq_va, St_va, y_va, label=""):
        self._init(Sq_tr, St_tr, y_tr)
        self._run(Sq_tr, St_tr, y_tr, val=(Sq_va, St_va, y_va), label=label)
        return self

    def fit_fixed(self, Sq, St, y, epochs, label=""):
        self._init(Sq, St, y)
        self._run(Sq, St, y, val=None, epochs=int(epochs), label=label)
        return self

    def predict(self, Sq, St):
        self.net.eval()
        with self.torch.no_grad():
            out = self.net(self.torch.tensor(Sq, dtype=self.torch.float32),
                           self.torch.tensor(self._st(St), dtype=self.torch.float32))
        return out.numpy() * self.y_sd + self.y_mu