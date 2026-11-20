"""Reuse statistical panels and compute only missing origins."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .common import legacy, source


class StatisticalForecaster:
    name = None
    season = None

    def predict_level(self, ctx, level, data, ids, split="test"):
        xd = data[split]["X_dates"][ids]
        histories = data["values"].loc[pd.DatetimeIndex(xd.reshape(-1))].to_numpy().reshape(len(ids), 364, len(data["channels"]))
        if self.season:
            p = histories[:, -self.season:, :][:, np.arange(28) % self.season, :]
            return p, {"action": "deterministic", "season": self.season}
        folder = ctx.root / f"outputs/forecasting/phase_b_statistical/{self.name}"
        idx_path, array_path, audit_path = folder / "sample_index.csv", folder / "panel.npz", folder / "audit.json"
        index = pd.read_csv(idx_path, parse_dates=["origin_date", "target_date"])
        keys = ["origin_date", "lead"]
        if index.duplicated(keys).any():
            raise ValueError(f"Duplicate cache keys: {idx_path}")
        if not np.array_equal((index.origin_date + pd.to_timedelta(index.lead - 1, unit="D")).to_numpy(), index.target_date.to_numpy()):
            raise ValueError(f"Invalid target dates: {idx_path}")
        origins = pd.DatetimeIndex(data[split]["Y_dates"][ids, 0])
        complete = index.groupby("origin_date").size().eq(28)
        present = origins.isin(complete.index[complete])
        out = np.empty((len(ids), 28, len(data["channels"])))
        wanted = pd.MultiIndex.from_product([origins[present], range(1, 29)], names=keys)
        positions = pd.MultiIndex.from_frame(index[keys]).get_indexer(wanted)
        sl = ctx.hierarchy["level_slices"][level]
        with np.load(array_path) as saved:
            cache_actual = saved["actual"][positions, sl].reshape(out[present].shape)
            actual = data[f"actual_{split}"][ids[present]]
            if not np.allclose(cache_actual, actual, atol=.02, rtol=1e-6):
                raise ValueError(f"Cache actuals differ: {self.name}/{level}")
            out[present] = saved["base_forecast"][positions, sl].reshape(out[present].shape)
        missing = ~present
        audit = {"action": "reuse_statistical_cache_and_fill", "reused_origins": int(present.sum()),
                 "computed_origins": int(missing.sum()), "sources": [source(p) for p in (idx_path, array_path, audit_path)]}
        if missing.any():
            if self.name == "ets_ana_weekly":
                pair = json.loads(audit_path.read_text())["ets_parameters_by_level"][level]
                out[missing] = legacy("ets").ets_additive_no_trend(histories[missing], horizon=28, season_length=7, **pair)
            else:
                args = SimpleNamespace(sarima_n_jobs=ctx.workers, sarima_max_p=2, sarima_max_q=2,
                                       sarima_max_P=1, sarima_max_Q=1)
                out[missing], audit["sarima"] = legacy("supplement").sarima_auto_forecast(histories[missing], 28, args)
        return out, audit
