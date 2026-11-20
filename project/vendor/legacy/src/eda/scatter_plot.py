from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "airport_traffic_2022_2026_IFR.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "figures" / "scatter_plot.svg"
DEFAULT_X = "FLT_TOT_1"
DEFAULT_Y = "FLT_TOT_IFR_2"
X_LABEL = "NM_traffic"
Y_LABEL = "APT_traffic"
PLOT_TITLE = "APT_NM_Difference"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show a scatter plot comparing two dataset features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--x", default=DEFAULT_X)
    parser.add_argument("--y", default=DEFAULT_Y)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--point-size", type=float, default=12)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_csv(path, low_memory=False)


def scatter_data(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    missing = [col for col in [x_col, y_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[[x_col, y_col]].copy()
    out[x_col] = pd.to_numeric(out[x_col], errors="coerce")
    out[y_col] = pd.to_numeric(out[y_col], errors="coerce")
    return out.dropna(subset=[x_col, y_col])


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    alpha: float,
    point_size: float,
) -> None:
    plt.figure(figsize=(8, 6))
    plt.scatter(df[x_col], df[y_col], alpha=alpha, s=point_size)
    axis_min = min(df[x_col].min(), df[y_col].min())
    axis_max = max(df[x_col].max(), df[y_col].max())
    plt.plot([axis_min, axis_max], [axis_min, axis_max], color="red", linestyle="--", linewidth=2)
    plt.xlabel(X_LABEL)
    plt.ylabel(Y_LABEL)
    plt.title(PLOT_TITLE)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()


def output_paths(output: Path) -> list[Path]:
    return [output.with_suffix(".svg"), output.with_suffix(".png")]


def main() -> int:
    args = parse_args()
    df = load_dataset(args.input)
    plot_df = scatter_data(df, args.x, args.y)
    plot_scatter(plot_df, args.x, args.y, alpha=args.alpha, point_size=args.point_size)

    paths = output_paths(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path in paths:
        plt.savefig(path)
        print(f"saved: {path}")

    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
