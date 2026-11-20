"""Lasso with the original Ridge pooled lag/calendar/node design."""
import json
import joblib
import numpy as np
from .common import legacy, wape, write_json, source
from .numerical import fit_lasso_grid, PROTOCOL


class Forecaster:
    name = "lasso"

    def predict_level(self, ctx, level, data, ids, split="test"):
        folder = ctx.output / "models" / self.name / level
        folder.mkdir(parents=True, exist_ok=True)
        path, config = folder / "model.joblib", folder / "selection.json"
        matrix = legacy("supplement").MATRIX
        if path.exists() and config.exists():
            if json.loads(config.read_text()).get("numerical_protocol") != PROTOCOL:
                raise RuntimeError("Existing Lasso cache predates convergence checks. Use a fresh output directory.")
            model = joblib.load(path)
        else:
            train, val = data["train"], data["validation"]
            ti, vi = np.arange(0, len(train["X"]), 7), np.arange(0, len(val["X"]), 7)
            tx = matrix.build_classical_design(train["X"], train["Y_mark"], origin_indices=ti)
            vx = matrix.build_classical_design(val["X"], val["Y_mark"], origin_indices=vi)
            ty = train["Y"][ti].transpose(0, 2, 1).reshape(-1)
            best, rows = None, []
            for model in fit_lasso_grid(tx, ty):
                alpha = model.alpha
                p = model.predict(vx).reshape(len(vi), len(data["channels"]), 28).transpose(0, 2, 1)
                p = np.maximum(p * data["scale"] + data["mean"], 0)
                score = wape(data["actual_validation"][vi], p)
                rows.append({"alpha": alpha, "validation_wape_pct": score,
                             "kkt_residual": model.kkt_residual_, "iterations": model.n_iter_,
                             "objective": model.objective_, "solver_warnings": model.solver_warnings_})
                if best is None or score < best[0]:
                    best = (score, model)
            model = best[1]
            joblib.dump(model, path)
            write_json(config, {"selected_alpha": model.alpha, "grid": rows, "train_stride": 7,
                                "numerical_protocol": PROTOCOL, "solver": "centered_float64_gram_lars",
                                "all_candidates_passed_kkt": True})
        arrays = data[split]
        x = matrix.build_classical_design(arrays["X"], arrays["Y_mark"], origin_indices=ids)
        p = model.predict(x).reshape(len(ids), len(data["channels"]), 28).transpose(0, 2, 1)
        p = np.maximum(p * data["scale"] + data["mean"], 0)
        return p, {"action": "new_or_resumed_lasso", "selection": json.loads(config.read_text()),
                   "sources": [source(path), source(config)]}
