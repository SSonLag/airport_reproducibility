#!/usr/bin/env python3
"""User-run entry point; --stage preflight performs no training or forecasting."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def parse_args():
    from src.module import MODELS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("preflight", "all", "forecast", "evaluate", "publish"), default="all")
    p.add_argument("--legacy-root", type=Path, default=Path("/mnt/c/research/eurocontrol-airport-traffic-analysis"))
    p.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/reexperiment_2026-11-01")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023])
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--keep-going", action="store_true", help="Record failures and report partial results")
    p.add_argument("--publish-notion", action="store_true", help="Publish report using NOTION_TOKEN after evaluation")
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.workers) < 1:
        p.error("epochs, patience, batch-size and workers must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        p.error("Duplicate models or seeds")
    return args


def main():
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    args.legacy_root = args.legacy_root.resolve()
    # Do not permit output to overwrite any legacy artifacts.
    if args.output_dir.is_relative_to(args.legacy_root):
        raise ValueError("--output-dir must be outside the original repository")
    from src.notion_results import check_access, publish
    wants_publish = args.publish_notion or args.stage == "publish"
    if wants_publish:
        check_access()  # Fail early before costly experiments if publishing is unconfigured.
    if args.stage == "publish":
        publish(args.output_dir)
        return 0
    from src.reexperiment import make_context, preflight, establish_signature, forecasts, evaluate
    from src.module.common import write_json
    ctx = make_context(args)
    check = preflight(ctx, args)
    if args.stage == "preflight":
        print(json.dumps(check, ensure_ascii=False, indent=2))
        return 0 if check["status"] == "ready" else 1
    if check["missing"]:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(check["missing"]))
    ctx.output.mkdir(parents=True, exist_ok=True)
    establish_signature(ctx)
    write_json(ctx.output / "preflight.json", check)
    failures = []
    if args.stage in {"all", "forecast"}:
        failures = forecasts(ctx, args)
    if args.stage in {"all", "evaluate"}:
        manifest = evaluate(ctx, args)
        if wants_publish:
            publish(ctx.output)
        print(f"Report: {ctx.output / 'notion_report.md'}", flush=True)
        return 0 if manifest["status"] == "complete" else 2
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
