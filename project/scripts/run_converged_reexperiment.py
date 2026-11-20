#!/usr/bin/env python3
"""Refit Lasso/ARIMA and combine with 14 verified, unchanged forecasters."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.module import MODELS as REGISTERED_MODELS
MODELS = tuple(m for m in REGISTERED_MODELS if m not in {"resnet18", "resnet50"})
from src.module.common import digest, write_json, source
from src.reexperiment import make_context, establish_signature, forecasts, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-root", type=Path, default=Path("/mnt/c/research/eurocontrol-airport-traffic-analysis"))
    p.add_argument("--parent-dir", type=Path, default=PROJECT / "outputs/reexperiment_2026-11-01")
    p.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/reexperiment_2026-11-01_converged")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--stage", choices=("all", "forecast", "evaluate"), default="all")
    args = p.parse_args()
    args.seeds, args.device, args.batch_size, args.epochs, args.patience = [2021, 2022, 2023], "cpu", 32, 100, 10
    args.models, args.keep_going = list(MODELS), False
    if args.output_dir.resolve() == args.parent_dir.resolve():
        raise ValueError("Converged rerun must preserve the previous output directory")
    ctx = make_context(args)
    ctx.output.mkdir(parents=True, exist_ok=True)
    establish_signature(ctx)
    reused = []
    for model in MODELS:
        if model in {"lasso", "arima"}:
            continue
        original = args.parent_dir / "forecasts" / model
        for path in sorted(original.glob("*")):
            target = ctx.output / "forecasts" / model / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(path, target)
            if digest(path) != digest(target):
                raise ValueError(f"Reused artifact changed: {target}")
            reused.append(source(path))
    write_json(ctx.output / "reuse_manifest.json", {"parent": str(args.parent_dir.resolve()), "unchanged_models": 14, "files": reused})
    if args.stage in {"all", "forecast"}:
        refit = copy.copy(args)
        refit.models = ["lasso", "arima"]
        forecasts(ctx, refit)
    if args.stage in {"all", "evaluate"}:
        manifest = evaluate(ctx, args)
        if manifest["status"] != "complete":
            raise RuntimeError("Full rerun remains incomplete")
        from scripts.verify_converged_reexperiment import verify
        verify(ctx.output)
    print(f"Converged reexperiment {args.stage}: finished", flush=True)


if __name__ == "__main__":
    main()
