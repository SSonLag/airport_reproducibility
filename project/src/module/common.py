"""Shared I/O and adapters. No experiment runs on import."""
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = None


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configure(root):
    global ROOT
    ROOT = Path(root).resolve()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/airport-reexperiment-mpl")
    import src
    import src.module
    legacy_src = str(ROOT / "src")
    if legacy_src not in src.__path__:
        src.__path__.append(legacy_src)
    # Preserve imports expected by existing scripts while local model files
    # live in src/module/ instead of the legacy monolithic src/module.py.
    factory = load_module("airport_legacy_factory", ROOT / "src/module.py")
    for name in dir(factory):
        if not name.startswith("_") and not hasattr(src.module, name):
            setattr(src.module, name, getattr(factory, name))
    return factory


@lru_cache(maxsize=None)
def legacy(name):
    paths = {
        "supplement": "scripts/evaluation/run_prior_study_reconciliation_supplement.py",
        "factory": "src/module.py",
        "ets": "scripts/evaluation/run_ets_weekly_locked_test.py",
    }
    return load_module(f"airport_reexperiment_{name}", ROOT / paths[name])


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source(path):
    path = Path(path)
    return {"path": str(path), "sha256": digest(path)}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def wape(actual, prediction):
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    if actual.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction shape or non-finite predictions")
    denominator = np.abs(actual).sum()
    if not np.isfinite(actual).all() or denominator <= 0:
        raise ValueError("WAPE requires finite actuals and a positive denominator")
    return float(100 * np.abs(actual - prediction).sum() / denominator)


def marks(raw):
    raw = np.asarray(raw, dtype=np.float32)
    return np.stack((raw[..., 2] / 6 - .5, (raw[..., 1] - 1) / 30 - .5,
                     (raw[..., 3] - 1) / 365 - .5), axis=-1)


def infer_neural(model, arrays, ids, device, batch_size=32):
    import torch
    output = []
    model.to(device).eval()
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            selected = ids[start:start + batch_size]
            x = torch.as_tensor(arrays["X"][selected], device=device, dtype=torch.float32)
            interface = getattr(model, "forecasting_interface", "encoder_decoder")
            if interface == "encoder_only":
                pred = model(x)
            elif interface == "encoder_optional_marks":
                xm = torch.as_tensor(marks(arrays["X_mark"][selected]), device=device)
                pred = model(x, xm if getattr(model, "use_time_features", False) else None)
            else:
                xm = torch.as_tensor(marks(arrays["X_mark"][selected]), device=device)
                xd = torch.as_tensor(arrays["X_dec"][selected], device=device, dtype=torch.float32)
                xdm = torch.as_tensor(marks(arrays["X_dec_mark"][selected]), device=device)
                pred = model(x, xm, xd, xdm)
            if isinstance(pred, tuple):
                pred = pred[0]
            output.append(pred.detach().cpu().numpy())
    return np.concatenate(output).astype(float)


class SavedForecaster:
    """Reuse saved per-seed OOS; infer missing origins from original weights."""
    name = None

    def predict_level(self, ctx, level, data, ids, split="test"):
        import joblib
        import torch
        name = self.name
        channels = data["channels"]
        arrays = data[split]
        requested = pd.DatetimeIndex(arrays["Y_dates"][ids, 0])
        predictions, audits = [], []
        for seed in ctx.seeds:
            folder = ctx.root / f"outputs/forecasting/low_rank_mint_extension/full/{name}/{level}/seed_{seed}"
            saved = folder / "oos_predictions.csv"
            frame = pd.read_csv(saved, parse_dates=["origin_date", "target_date"])
            keys = ["origin_date", "lead", "node_id"]
            if frame.duplicated(keys).any():
                raise ValueError(f"Duplicate predictions: {saved}")
            if set(frame.node_id.astype(str)) != set(channels):
                raise ValueError(f"Saved node IDs differ: {saved}")
            expected_dates = frame.origin_date + pd.to_timedelta(frame.lead - 1, unit="D")
            if not np.array_equal(expected_dates.to_numpy(), frame.target_date.to_numpy()):
                raise ValueError(f"Saved target dates differ: {saved}")
            complete = frame.groupby("origin_date").size().eq(28 * len(channels))
            present = requested.isin(complete.index[complete])
            result = np.empty((len(ids), 28, len(channels)))
            sources = [source(saved)]
            selected_index = pd.MultiIndex.from_product([requested[present], range(1, 29), channels], names=keys)
            selected_frame = frame.set_index(keys).reindex(selected_index)
            expected_actual = data[f"actual_{split}"][ids[present]]
            saved_actual = selected_frame.actual.to_numpy().reshape(expected_actual.shape)
            if not np.allclose(saved_actual, expected_actual, atol=.02, rtol=1e-6):
                raise ValueError(f"Saved actuals differ: {saved}")
            result[present] = selected_frame.forecast.to_numpy().reshape(expected_actual.shape)
            missing = np.flatnonzero(~present)
            if len(missing):
                infer_ids = ids[missing]
                # Replay one already saved origin to validate checkpoint/interface.
                check = np.flatnonzero(present)[:1]
                all_ids = np.concatenate([ids[check], infer_ids])
                if name in {"ridge", "xgboost", "lightgbm"}:
                    cfg_path = folder / "run_config.json"
                    checkpoint = folder / "best_model.pt"
                    cfg = json.loads(cfg_path.read_text())
                    if cfg["periods"]["base_train"] != {"start": "2016-01-01", "end": "2021-12-31"}:
                        raise ValueError(f"Unexpected training period: {cfg_path}")
                    model = joblib.load(checkpoint)
                    if hasattr(model, "n_jobs"):
                        model.n_jobs = ctx.workers
                    design = legacy("supplement").MATRIX.build_classical_design(
                        arrays["X"], arrays["Y_mark"], origin_indices=all_ids)
                    p = np.asarray(model.predict(design)).reshape(len(all_ids), len(channels), 28).transpose(0, 2, 1)
                    clip = True
                else:
                    if name == "dlinear" and level in {"airport", "state"}:
                        train = ctx.root / f"outputs/forecasting/low_rank_mint_confirmatory_training/{level}/{name}/seed_{seed}"
                    else:
                        train = ctx.root / f"outputs/forecasting/low_rank_mint_extension_training/full/{name}/{level}/{name}/seed_{seed}"
                    cfg_path, checkpoint = train / "run_config.json", train / "best_model.pt"
                    cfg = json.loads(cfg_path.read_text())
                    if cfg["metadata"]["calendar_ranges"]["train"] != ["2016-01-01", "2021-12-31"]:
                        raise ValueError(f"Unexpected training period: {cfg_path}")
                    factory = legacy("factory")
                    model = factory.build_model(factory.ModelConfig(name, random_state=seed, params=cfg["model_params"]),
                                                input_size=len(channels), seq_len=364, pred_len=28)
                    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    model.load_state_dict(ckpt["state_dict"], strict=True)
                    p = infer_neural(model, arrays, all_ids, ctx.device, ctx.batch_size)
                    clip = cfg["arguments"]["clip_nonnegative"]
                p = p * data["scale"] + data["mean"]
                if clip:
                    p = np.maximum(p, 0)
                if len(check) and not np.allclose(p[:len(check)], result[check], atol=.03, rtol=2e-5):
                    raise ValueError(f"Checkpoint replay differs from saved OOS: {name}/{level}/{seed}")
                result[missing] = p[len(check):]
                sources.extend([source(checkpoint), source(cfg_path)])
            predictions.append(result)
            audits.append({"seed": seed, "reused_origins": int(present.sum()),
                           "inferred_origins": len(missing), "sources": sources})
        return np.mean(predictions, axis=0), {"action": "reuse_saved_forecasts_and_infer_missing", "seeds": audits}
