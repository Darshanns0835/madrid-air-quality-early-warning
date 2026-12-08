"""Checks the v3 pipeline wiring WITHOUT PyTorch: the LSTM class is replaced by a Ridge on the flattened windows.
Usage: python tests/test_stage2_v3_with_mock_lstm.py --horizon 6 --hot-mode relative --sets no_exog weather_traffic"""
import sys, types, runpy
import numpy as np
from sklearn.linear_model import Ridge
m = types.ModuleType("lstm_model")
m.torch_available = lambda: True
class LSTMRegressor:
    def __init__(self, **k): self.epochs_run = 1
    def fit(self, Sq, St, y, Sqv, Stv, yv):
        assert Sq.ndim == 3 and Sq.shape[1] == 24 and len(Sq) == len(St) == len(y)
        self.r = Ridge(1.0).fit(np.hstack([Sq.reshape(len(Sq), -1), St]), y); return self
    def predict(self, Sq, St): return self.r.predict(np.hstack([Sq.reshape(len(Sq), -1), St]))
m.LSTMRegressor = LSTMRegressor
sys.modules["lstm_model"] = m
sys.argv = ["stage2_station_pipeline_v4.py"] + sys.argv[1:]
runpy.run_path(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "src/stage2_station_pipeline_v4.py"), run_name="__main__")
