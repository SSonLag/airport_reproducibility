"""Reexperiment orchestration. All writes stay in the new output directory."""
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.module import MODELS, get_forecaster
from src.module.common import configure, digest, legacy, source, wape, write_json

METHODS = ("Bottom-Up", "TDGSA", "TDGSF", "TDFP", "OLS", "WLS", "MinT-S", "NSeries", "LR8", "LR16", "LR32")
LEVELS = ("europe", "region", "state", "airport")
SPLITS = {"train": ("2016-01-01", "2021-12-31"),
          "validation": ("2022-01-01", "2022-12-31"),
          "test": ("2023-01-01", "2026-03-31")}
PAGE_ID = "40a1ae7d8511807aa110f5dc392f5155"


def make_context(args):
    configure(args.legacy_root)
    sup = legacy("supplement")
    hierarchy = sup.load_original_hierarchy(SimpleNamespace(
        raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
        reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,
        hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
    if hierarchy["summing_matrix"].shape != (103, 71):
        raise ValueError("Expected original 103-node / 71-airport hierarchy")
    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    torch.set_num_threads(args.workers)
    return SimpleNamespace(root=args.legacy_root.resolve(), output=args.output_dir.resolve(),
                           hierarchy=hierarchy, seeds=args.seeds, device=device,
                           workers=args.workers, batch_size=args.batch_size,
                           epochs=args.epochs, patience=args.patience, sup=sup)


def data_folder(ctx, level):
    return ctx.root / f"data/processed/low_rank_mint_extension/full/{level}/L364_T28"


def load_data(ctx, level):
    folder = data_folder(ctx, level)
    scaler = pd.read_csv(folder / "scaler_statistics.csv")
    channels = scaler.channel.astype(str).tolist()
    if channels != ctx.hierarchy["level_nodes"][level]:
        raise ValueError(f"Scaler node order differs: {level}")
    mean, scale = scaler["mean"].to_numpy(), scaler["scale"].to_numpy()
    values = pd.DataFrame(ctx.hierarchy["all_values"][:, ctx.hierarchy["level_slices"][level]],
                          index=ctx.hierarchy["dates"], columns=channels)
    train_values = values.loc[slice(*SPLITS["train"])].to_numpy()
    if not np.allclose(train_values.mean(0), mean, atol=.02, rtol=1e-6):
        raise ValueError(f"Scaler mean was not fit on Train: {level}")
    expected_scale = train_values.std(0)
    expected_scale[expected_scale == 0] = 1
    if not np.allclose(expected_scale, scale, atol=.02, rtol=1e-6):
        raise ValueError(f"Scaler scale was not fit on Train: {level}")
    result = {"channels": channels, "mean": mean, "scale": scale, "sources": [], "values": values}
    for split, (start, end) in SPLITS.items():
        path = folder / f"{split}_windows.npz"
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        xd, yd = arrays["X_dates"], arrays["Y_dates"]
        if yd.min() < np.datetime64(start) or yd.max() > np.datetime64(end):
            raise ValueError(f"Targets cross split boundary: {level}/{split}")
        if not np.all(yd[:, 0] - xd[:, -1] == np.timedelta64(1, "D")):
            raise ValueError("History includes target dates")
        if not np.all(np.diff(yd[:, 0]) == np.timedelta64(1, "D")):
            raise ValueError("Daily prepared origins have gaps")
        if arrays["X"].shape[1:] != (364, len(channels)) or arrays["Y"].shape[1:] != (28, len(channels)):
            raise ValueError(f"Unexpected windows: {path}")
        actual = values.loc[pd.DatetimeIndex(yd.reshape(-1))].to_numpy().reshape(arrays["Y"].shape)
        if not np.allclose(arrays["Y"] * scale + mean, actual, atol=.05, rtol=1e-6):
            raise ValueError(f"Window actuals differ from original hierarchy: {path}")
        result[split], result[f"actual_{split}"] = arrays, actual
        result["sources"].append(source(path))
    result["sources"].append(source(folder / "scaler_statistics.csv"))
    return result


def preflight(ctx, args):
    """Read metadata and enumerate required inputs without model inference."""
    missing, counts = [], {}
    for level in LEVELS:
        folder = data_folder(ctx, level)
        for name in ("train_windows.npz", "validation_windows.npz", "test_windows.npz", "scaler_statistics.csv"):
            if not (folder / name).is_file():
                missing.append(str(folder / name))
        summary = pd.read_csv(folder / "split_summary.csv")
        counts[level] = summary.to_dict("records")
        for model in args.models:
            if model in {"arima", "lstm", "autoformer", "lasso", "resnet18", "resnet50", "seasonal_naive_7", "seasonal_naive_364"}:
                continue
            if model in {"ets_ana_weekly", "sarima_auto_weekly"}:
                for name in ("panel.npz", "sample_index.csv", "audit.json"):
                    path = ctx.root / f"outputs/forecasting/phase_b_statistical/{model}/{name}"
                    if not path.is_file():
                        missing.append(str(path))
            else:
                for seed in ctx.seeds:
                    folder = ctx.root / f"outputs/forecasting/low_rank_mint_extension/full/{model}/{level}/seed_{seed}"
                    paths = [folder / "oos_predictions.csv"]
                    if model in {"ridge", "xgboost", "lightgbm"}:
                        paths.extend([folder / "best_model.pt", folder / "run_config.json"])
                    else:
                        if model == "dlinear" and level in {"airport", "state"}:
                            train = ctx.root / f"outputs/forecasting/low_rank_mint_confirmatory_training/{level}/{model}/seed_{seed}"
                        else:
                            train = ctx.root / f"outputs/forecasting/low_rank_mint_extension_training/full/{model}/{level}/{model}/seed_{seed}"
                        paths.extend([train / "best_model.pt", train / "run_config.json"])
                    missing.extend(str(p) for p in paths if not p.is_file())
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "pmdarima", "xgboost", "lightgbm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return {"status": "ready" if not missing else "missing_inputs", "missing": sorted(set(missing)),
            "device": ctx.device, "versions": versions, "prepared_splits": counts,
            "models": args.models, "seeds": args.seeds, "notion_page_id": PAGE_ID}


def establish_signature(ctx):
    # Prevent accidentally resuming a different experiment into the same path.
    sources = {}
    for level in LEVELS:
        for name in ("scaler_statistics.csv", "metadata.json", "split_summary.csv"):
            path = data_folder(ctx, level) / name
            sources[str(path)] = digest(path)
    code = {}
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        code[str(path.relative_to(Path(__file__).parent))] = digest(path)
    value = {"legacy_root": str(ctx.root), "seeds": ctx.seeds, "epochs": ctx.epochs,
             "patience": ctx.patience, "batch_size": ctx.batch_size, "splits": SPLITS,
             "reconciliation_fit": "test", "sources": sources, "code": code}
    value = json.loads(json.dumps(value))
    path = ctx.output / "run_signature.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise RuntimeError("Output contains a different configuration/code version. Use a new --output-dir.")
    write_json(path, value)


def forecasts(ctx, args):
    failures = []
    for level in LEVELS:
        print(f"Loading {level} windows", flush=True)
        data = load_data(ctx, level)
        for model in args.models:
            adapter = get_forecaster(model)
            for split in ("validation", "test"):
                folder = ctx.output / "forecasts" / model
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"{level}_{split}.npz"
                audit_path = folder / f"{level}_{split}_audit.json"
                ids = np.arange(0, len(data[split]["X"]), 7)
                dates = data[split]["Y_dates"][ids]
                actual = data[f"actual_{split}"][ids]
                if target.exists() and audit_path.exists():
                    with np.load(target) as saved:
                        if (not np.array_equal(saved["target_dates"], dates)
                                or not np.array_equal(saved["channels"], data["channels"])
                                or not np.array_equal(saved["actual"], actual)
                                or saved["prediction"].shape != actual.shape
                                or not np.isfinite(saved["prediction"]).all()):
                            raise ValueError(f"Invalid resume cache: {target}")
                    print(f"Reuse {model}/{level}/{split}", flush=True)
                    continue
                print(f"Forecast {model}/{level}/{split}", flush=True)
                try:
                    p, audit = adapter.predict_level(ctx, level, data, ids, split)
                    score = wape(actual, p)
                    temp = target.with_suffix(".tmp")
                    with temp.open("wb") as stream:
                        np.savez_compressed(stream, prediction=p, actual=actual, target_dates=dates,
                                            channels=np.array(data["channels"]))
                    temp.replace(target)
                    write_json(audit_path, {"model": model, "level": level, "split": split,
                                           "wape_pct": score, "origins": len(ids),
                                           "data_sources": data["sources"], **audit})
                except Exception as exc:
                    failures.append({"model": model, "level": level, "split": split,
                                     "error": str(exc), "traceback": traceback.format_exc()})
                    write_json(ctx.output / "failures.json", failures)
                    if not args.keep_going:
                        raise
                    print(f"FAILED {model}/{level}/{split}: {exc}", flush=True)
        del data
    write_json(ctx.output / "failures.json", failures)
    return failures


def assemble_panel(ctx, model):
    actuals, predictions, reference = [], [], None
    for level in LEVELS:
        path = ctx.output / "forecasts" / model / f"{level}_test.npz"
        with np.load(path) as z:
            dates, channels, actual, pred = (z[k] for k in ("target_dates", "channels", "actual", "prediction"))
        if not np.array_equal(channels, ctx.hierarchy["level_nodes"][level]):
            raise ValueError(f"Node order differs: {path}")
        if reference is not None and not np.array_equal(dates, reference):
            raise ValueError(f"Dates differ across levels: {path}")
        reference = dates
        actuals.append(actual.reshape(-1, len(channels)))
        predictions.append(pred.reshape(-1, len(channels)))
    origins = reference[:, 0]
    index = pd.DataFrame({"origin_date": np.repeat(origins, 28), "lead": np.tile(np.arange(1, 29), len(origins)),
                          "target_date": reference.reshape(-1)})
    return SimpleNamespace(sample_index=index, actual=np.hstack(actuals), base_forecast=np.hstack(predictions),
                           summing_matrix=ctx.hierarchy["summing_matrix"], level_slices=ctx.hierarchy["level_slices"],
                           level_nodes=ctx.hierarchy["level_nodes"], airport_slice=ctx.hierarchy["level_slices"]["airport"])


def fixed_projections(ctx):
    # Use each Test calendar observation ONCE for observed top-down shares.
    h = ctx.hierarchy
    dates = pd.DatetimeIndex(h["dates"])
    selected = (dates >= SPLITS["test"][0]) & (dates <= SPLITS["test"][1])
    bottom = np.asarray(h["bottom_values"][selected], dtype=float)
    total = bottom.sum(1)
    tdgsa = (bottom[total > 0] / total[total > 0, None]).mean(0)
    tdgsa /= tdgsa.sum()
    tdgsf = bottom.sum(0) / bottom.sum()
    sup, s = ctx.sup, h["summing_matrix"]
    top = h["level_slices"]["europe"].start
    nseries, _ = sup.nseries_projection(s)
    projections = {"Bottom-Up": sup.bottom_up_projection(s, h["level_slices"]["airport"]),
                   "TDGSA": sup.fixed_projection(s, tdgsa, top),
                   "TDGSF": sup.fixed_projection(s, tdgsf, top), "NSeries": nseries}
    return projections, {"TDGSA": tdgsa, "TDGSF": tdgsf}


def choose(values, tolerance=1e-10):
    # Stored values are percentages; historical tolerance is a ratio.
    lowest = min(values.values())
    return next(m for m in METHODS if values[m] <= lowest + 100 * tolerance)


def evaluate(ctx, args):
    fixed, shares = fixed_projections(ctx)
    overall, horizons, levels, selections, validations, covariances, incomplete = [], [], [], [], [], [], []
    reference = None
    for model in args.models:
        needed = [ctx.output / "forecasts" / model / f"{level}_{split}.npz"
                  for level in LEVELS for split in ("validation", "test")]
        if not all(p.is_file() for p in needed):
            incomplete.append(model)
            continue
        panel = assemble_panel(ctx, model)
        if reference is None:
            reference = panel.sample_index.copy()
        elif not reference.equals(panel.sample_index):
            raise ValueError(f"Common evaluation origins differ: {model}")
        s, sl = panel.summing_matrix, panel.airport_slice
        if not np.allclose(panel.actual, panel.actual[:, sl] @ s.T, atol=1e-8, rtol=1e-12):
            raise ValueError("Actual hierarchy is incoherent")
        mask = np.ones(len(panel.sample_index), dtype=bool)
        params = SimpleNamespace(target_condition_number=1e10, benchmark_repeats=1)
        # This all-True Test mask is deliberately used for BOTH fit and apply.
        optimal, covariance = ctx.sup.grouped_optimal_projections(params, panel, mask)
        covariance.insert(0, "model", model)
        covariance.insert(1, "fit_split", "test")
        covariances.append(covariance)
        index, actual, predicted, audit = ctx.sup.method_forecasts(params, panel, mask, optimal, fixed)
        predicted = {"Base": panel.base_forecast, **predicted}
        values = {m: wape(actual[:, sl], predicted[m][:, sl]) for m in METHODS}
        fixed_best = choose(values)
        mapping = {}
        for lead in range(1, 29):
            selected = index.lead.eq(lead).to_numpy()
            scores = {m: wape(actual[selected, sl], p[selected, sl]) for m, p in predicted.items()}
            mapping[lead] = choose({m: scores[m] for m in METHODS})
            for method, score in scores.items():
                horizons.append({"model": model, "lead": lead, "method": method, "test_wape_pct": score,
                                 "selected": method == mapping[lead]})
        selected_prediction = np.empty_like(actual)
        for lead, method in mapping.items():
            selected = index.lead.eq(lead).to_numpy()
            selected_prediction[selected] = predicted[method][selected]
            selections.append({"model": model, "lead": lead, "method": method, "fit_split": "test", "selection_split": "test"})
        predicted["Test-best fixed"] = predicted[fixed_best]
        predicted["Test-best horizon"] = selected_prediction
        base_score = wape(actual[:, sl], panel.base_forecast[:, sl])
        for method, p in predicted.items():
            score = wape(actual[:, sl], p[:, sl])
            gap = np.abs(p - p[:, sl] @ s.T)
            max_gap = float(gap.max())
            if method != "Base" and not np.allclose(p, p[:, sl] @ s.T, rtol=1e-8, atol=1e-6):
                raise ValueError(f"Reconciliation is incoherent: {model}/{method}, max_gap={max_gap}")
            overall.append({"model": model, "method": method, "test_wape_pct": score,
                            "delta_wape_pp": score - base_score, "mae": float(np.abs(actual[:, sl] - p[:, sl]).mean()),
                            "rmse": float(np.sqrt(np.mean((actual[:, sl] - p[:, sl]) ** 2))),
                            "max_coherence_gap": max_gap, "coherence_error": float(gap.sum() / max(np.abs(p).sum(), 1e-12)),
                            "origins": int(index.origin_date.nunique()), "best_fixed_method": fixed_best,
                            "fit_split": "test", "selection_split": "test"})
            for level, level_slice in panel.level_slices.items():
                levels.append({"model": model, "method": method, "level": level,
                               "test_wape_pct": wape(actual[:, level_slice], p[:, level_slice])})
        out = ctx.output / "reconciliation" / model
        out.mkdir(parents=True, exist_ok=True)
        index.to_csv(out / "sample_index.csv", index=False)
        np.savez_compressed(out / "forecasts.npz", actual=actual, **predicted)
        projections = {f"{group}_{method}": p for group, methods in optimal.items() for method, p in methods.items()}
        np.savez_compressed(out / "test_fitted_projections.npz", **projections, **fixed, **{f"share_{k}": v for k, v in shares.items()})
        write_json(out / "audit.json", {"fit_split": "test", "selection_split": "test", "top_down_shares": "unique Test calendar dates", **audit})
        with np.load(ctx.output / "forecasts" / model / "airport_validation.npz") as z:
            validations.append({"model": model, "validation_wape_pct": wape(z["actual"], z["prediction"])})
    for name, rows in (("overall_metrics", overall), ("horizon_metrics", horizons), ("level_metrics", levels),
                       ("horizon_choices", selections), ("validation_ranking", validations)):
        frame = pd.DataFrame(rows)
        if name == "validation_ranking" and len(frame):
            frame = frame.sort_values("validation_wape_pct")
        frame.to_csv(ctx.output / f"{name}.csv", index=False)
    if covariances:
        pd.concat(covariances, ignore_index=True).to_csv(ctx.output / "test_covariance_diagnostics.csv", index=False)
    completed = [m for m in args.models if m not in incomplete]
    manifest = {"status": "complete" if not incomplete else "partial", "completed_models": completed,
                "incomplete_models": incomplete, "requested_models": args.models, "splits": SPLITS,
                "reconciliation_fit_split": "test", "reconciliation_selection_split": "test",
                "interpretation": "Test-fitted retrospective comparison", "methods": list(METHODS),
                "origins": int(reference.origin_date.nunique()) if reference is not None else 0,
                "seeds": ctx.seeds, "generated_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                "output_dir": str(ctx.output), "notion_page_id": PAGE_ID}
    write_json(ctx.output / "manifest.json", manifest)
    render_report(ctx.output)
    return manifest


def markdown_table(frame):
    columns = frame.columns.tolist()
    def fmt(v):
        return f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"] +
                     ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)])


def render_report(output):
    manifest = json.loads((output / "manifest.json").read_text())
    lines = ["# 공항 교통량 재실험 결과", "", f"생성 시각: {manifest['generated_at']}", "",
             f"상태: {manifest['status']}. 완료 {len(manifest['completed_models'])} / 요청 {len(manifest['requested_models'])}개 모형.", "",
             "Train: 2016–2021 / Validation: 2022 / Test: 2023-01-01–2026-03-31.", "",
             "Reconciliation 통계량 추정·방법 선정·평가 모두 Test를 사용한 사후 비교이다.", "",
             f"평가 origin {manifest['origins']}개, 입력 364일, 예측 28일, 간격 7일. WAPE는 공항 수준 전체 절대오차 합 / 전체 실제값 절댓값 합 × 100.", "",
             "ΔWAPE = 보정 후 − 보정 전 (%p). 음수일수록 개선.", ""]
    if manifest["incomplete_models"]:
        lines.extend(["미완료 모형: " + ", ".join(manifest["incomplete_models"]), ""])
    if manifest["completed_models"]:
        metrics = pd.read_csv(output / "overall_metrics.csv")
        val = pd.read_csv(output / "validation_ranking.csv")
        lines += ["## Validation 보정 전 순위", "", markdown_table(val), "",
                  f"Validation 최저 forecaster: {val.iloc[0]['model']}. 이 순위와 Test 조합 순위는 별도로 보고한다.", ""]
        summary = metrics[metrics.method.isin(["Base", "Test-best fixed", "Test-best horizon"])][
            ["model", "method", "test_wape_pct", "delta_wape_pp", "best_fixed_method"]]
        lines += ["## 보정 전·고정·시차별 결과", "", markdown_table(summary), ""]
        matrix = metrics[~metrics.method.str.startswith("Test-best")].pivot(index="model", columns="method", values="test_wape_pct")
        matrix = matrix.reindex(columns=["Base", *METHODS]).reset_index()
        lines += ["## 전체 Forecaster × Reconciliation Test WAPE (%)", "", markdown_table(matrix), ""]
        choices = pd.read_csv(output / "horizon_choices.csv")
        for model in manifest["completed_models"]:
            lines += [f"## {model}: lead별 Test 최저 방법", "", markdown_table(choices[choices.model.eq(model)][["lead", "method"]]), ""]
    lines += ["## 산출물", "", "- overall_metrics.csv: 전체 WAPE, ΔWAPE, MAE, RMSE, 정합성 오차",
              "- horizon_metrics.csv / horizon_choices.csv: lead별 성능·선정 결과",
              "- level_metrics.csv: 계층 수준별 성능", "- validation_ranking.csv: forecaster Validation 순위",
              "- test_covariance_diagnostics.csv: Test 추정 통계량 진단",
              "- forecasts/: 보정 전 예측 및 원본 파일·해시·재사용 이력",
              "- reconciliation/: 보정 후 예측과 Test 추정 projection",
              "- manifest.json / run_signature.json: 실행 설정·완료 여부", "",
              f"로컬 출력 경로: `{output}`", ""]
    path = output / "notion_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
