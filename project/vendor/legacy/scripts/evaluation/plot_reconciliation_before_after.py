from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FORECAST_ROOT = ROOT / "outputs" / "forecasting"
TABLE_ROOT = ROOT / "outputs" / "tables" / "forecast_reconciliation_effect"
FIGURE_ROOT = ROOT / "outputs" / "figures" / "forecast_reconciliation_effect"

WIDTH = 1240
HEIGHT = 900
MARGIN = 72
COLORS = {
    "one_step": "#2c5aa0",
    "recursive": "#8c4b1f",
    "after": "#178f67",
    "base": "#6f6f6f",
    "bottom_up": "#178f67",
    "top_down": "#b04a61",
    "grid": "#d8d8d8",
    "text": "#202020",
}

RELATIONS = {
    "europe_region": {
        "title": "Europe - Region",
        "parent_files": [
            FORECAST_ROOT / "europe_region_lstm_base_forecasts" / "europe_region_lstm_forecasts_one_step.csv",
            FORECAST_ROOT / "europe_region_lstm_base_forecasts" / "europe_region_lstm_forecasts_recursive.csv",
        ],
        "gap_col": "abs_gap",
        "parent_experiment": "europe_region",
        "child_experiment": "europe_region",
        "output_name": "europe_region_reconciliation_before_after.svg",
    },
    "region_state": {
        "title": "Region - State",
        "parent_files": [
            FORECAST_ROOT / "region_state_lstm_base_forecasts" / "region_state_lstm_forecasts_one_step.csv",
            FORECAST_ROOT / "region_state_lstm_base_forecasts" / "region_state_lstm_forecasts_recursive.csv",
        ],
        "gap_col": "abs_gap",
        "parent_experiment": "region_state",
        "child_experiment": "region_state",
        "output_name": "region_state_reconciliation_before_after.svg",
    },
    "state_airport": {
        "title": "State - Airport",
        "parent_files": [
            FORECAST_ROOT / "state_airport_lstm_base_forecasts" / "state_airport_lstm_state_forecasts_one_step.csv",
            FORECAST_ROOT / "state_airport_lstm_base_forecasts" / "state_airport_lstm_state_forecasts_recursive.csv",
        ],
        "gap_col": "abs_incoherence",
        "parent_experiment": "state_airport",
        "child_experiment": "state_airport",
        "output_name": "state_airport_reconciliation_before_after.svg",
    },
}


def sx(value: float, domain: tuple[float, float], range_: tuple[float, float]) -> float:
    lo, hi = domain
    left, right = range_
    if abs(hi - lo) < 1e-12:
        return (left + right) / 2
    return left + (value - lo) / (hi - lo) * (right - left)


def sy(value: float, domain: tuple[float, float], range_: tuple[float, float]) -> float:
    lo, hi = domain
    bottom, top = range_
    if abs(hi - lo) < 1e-12:
        return (bottom + top) / 2
    return bottom - (value - lo) / (hi - lo) * (bottom - top)


def text(x: float, y: float, content: str, size: int = 14, weight: str = "400", anchor: str = "start") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{COLORS["text"]}" text-anchor="{anchor}">'
        f"{escape(content)}</text>"
    )


def line(x1: float, y1: float, x2: float, y2: float, color: str = "#000", width: float = 1.0, dash: str = "") -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{dash_attr}/>'


def rect(x: float, y: float, w: float, h: float, color: str, opacity: float = 1.0) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" opacity="{opacity}"/>'


def polyline(points: list[tuple[float, float]], color: str, width: float = 2.4, dash: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>'


def load_parent_timeseries(files: list[Path], gap_col: str) -> pd.DataFrame:
    frames = []
    for path in files:
        data = pd.read_csv(path, parse_dates=["FLT_DATE"])
        if "forecast_mode" not in data.columns:
            data["forecast_mode"] = "recursive" if "recursive" in path.stem else "one_step"
        frames.append(data[["FLT_DATE", "forecast_mode", gap_col]].copy())
    combined = pd.concat(frames, ignore_index=True)
    return (
        combined.groupby(["FLT_DATE", "forecast_mode"], as_index=False)
        .agg(mean_abs_incoherence_before=(gap_col, "mean"))
        .sort_values(["forecast_mode", "FLT_DATE"])
    )


def load_effect_tables(parent_experiment: str, child_experiment: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    parent = pd.read_csv(TABLE_ROOT / "parent_reconciliation_effect_summary.csv")
    child = pd.read_csv(TABLE_ROOT / "child_top_down_effect_summary.csv")
    return (
        parent.loc[parent["experiment"].eq(parent_experiment)].copy(),
        child.loc[child["experiment"].eq(child_experiment)].copy(),
    )


def pct_change(before: float, after: float) -> str:
    if abs(before) < 1e-12 or not np.isfinite(before):
        return "n/a"
    value = (after - before) / before * 100.0
    return f"{value:+.1f}%"


def draw_time_series(ts: pd.DataFrame, title: str) -> list[str]:
    left, right = MARGIN, WIDTH - MARGIN
    top, bottom = 122, 430
    dates = sorted(ts["FLT_DATE"].unique())
    x_vals = [pd.Timestamp(d).toordinal() for d in dates]
    x_domain = (float(min(x_vals)), float(max(x_vals)))
    y_max = max(float(ts["mean_abs_incoherence_before"].max()) * 1.12, 1.0)
    elements = [
        text(left, 82, f"{title}: before vs after reconciliation", 24, "700"),
        text(left, 108, "Mean absolute parent-child forecast incoherence by date", 13),
    ]
    for frac in np.linspace(0, 1, 5):
        y_value = y_max * frac
        y = sy(y_value, (0, y_max), (bottom, top))
        elements.append(line(left, y, right, y, COLORS["grid"], 0.8))
        elements.append(text(left - 12, y + 4, f"{y_value:.0f}", 11, anchor="end"))
    elements.append(line(left, bottom, right, bottom, "#707070", 1.0))
    elements.append(line(left, top, left, bottom, "#707070", 1.0))

    for i, d in enumerate(dates):
        if i % 3 != 0 and i != len(dates) - 1:
            continue
        x = sx(pd.Timestamp(d).toordinal(), x_domain, (left, right))
        elements.append(line(x, bottom, x, bottom + 5, "#707070", 1.0))
        elements.append(text(x, bottom + 22, pd.Timestamp(d).strftime("%m-%d"), 11, anchor="middle"))

    for mode, group in ts.groupby("forecast_mode"):
        group = group.sort_values("FLT_DATE")
        pts = [
            (
                sx(row.FLT_DATE.toordinal(), x_domain, (left, right)),
                sy(float(row.mean_abs_incoherence_before), (0, y_max), (bottom, top)),
            )
            for row in group.itertuples(index=False)
        ]
        elements.append(polyline(pts, COLORS.get(mode, "#333333"), 2.8))
    zero_pts = [(sx(pd.Timestamp(d).toordinal(), x_domain, (left, right)), sy(0, (0, y_max), (bottom, top))) for d in dates]
    elements.append(polyline(zero_pts, COLORS["after"], 3.0))

    legend_x = right - 470
    legend_y = 98
    legend_items = [("Before one-step", COLORS["one_step"]), ("Before recursive", COLORS["recursive"]), ("After reconciliation", COLORS["after"])]
    for idx, (label, color) in enumerate(legend_items):
        x = legend_x + idx * 160
        elements.append(line(x, legend_y, x + 28, legend_y, color, 3.0))
        elements.append(text(x + 36, legend_y + 4, label, 12))
    elements.append(text(28, (top + bottom) / 2, "Incoherence", 12, anchor="middle") + f'<g transform="rotate(-90 28 {(top + bottom) / 2:.1f})"></g>')
    return elements


def draw_bar_panel(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    rows: list[tuple[str, float, str]],
    y_max: float,
) -> list[str]:
    elements = [text(x, y - 18, title, 16, "700")]
    plot_bottom = y + h
    plot_top = y
    elements.append(line(x, plot_bottom, x + w, plot_bottom, "#707070", 1.0))
    elements.append(line(x, plot_top, x, plot_bottom, "#707070", 1.0))
    for frac in np.linspace(0, 1, 4):
        val = y_max * frac
        yy = sy(val, (0, y_max), (plot_bottom, plot_top))
        elements.append(line(x, yy, x + w, yy, COLORS["grid"], 0.8))
        elements.append(text(x - 8, yy + 4, f"{val:.2f}", 10, anchor="end"))

    gap = 10
    bar_w = max(18, (w - gap * (len(rows) + 1)) / max(1, len(rows)))
    for idx, (label, value, color) in enumerate(rows):
        bx = x + gap + idx * (bar_w + gap)
        by = sy(value, (0, y_max), (plot_bottom, plot_top))
        elements.append(rect(bx, by, bar_w, plot_bottom - by, color))
        elements.append(text(bx + bar_w / 2, by - 6, f"{value:.3f}", 10, anchor="middle"))
        label_lines = label.split("\n")
        for line_idx, label_line in enumerate(label_lines):
            elements.append(text(bx + bar_w / 2, plot_bottom + 17 + line_idx * 13, label_line, 10, anchor="middle"))
    return elements


def relation_rows(parent: pd.DataFrame, child: pd.DataFrame) -> tuple[list[tuple[str, float, str]], list[tuple[str, float, str]], list[str]]:
    parent_rows: list[tuple[str, float, str]] = []
    child_rows: list[tuple[str, float, str]] = []
    notes = []
    for mode in sorted(parent["forecast_mode"].unique()):
        mode_label = mode.replace("_", "-")
        base = parent.loc[(parent["forecast_mode"].eq(mode)) & parent["method"].eq("base_direct_unreconciled")]
        bottom = parent.loc[(parent["forecast_mode"].eq(mode)) & parent["method"].eq("bottom_up_reconciled")]
        if not base.empty and not bottom.empty:
            parent_rows.append((f"{mode_label}\nbefore", float(base["WAPE"].iloc[0]), COLORS["base"]))
            parent_rows.append((f"{mode_label}\nafter BU", float(bottom["WAPE"].iloc[0]), COLORS["bottom_up"]))
            notes.append(
                f"{mode_label}: incoherence {float(base['mean_abs_incoherence_after'].iloc[0]):.2f} -> "
                f"{float(bottom['mean_abs_incoherence_after'].iloc[0]):.2f}, parent WAPE {pct_change(float(base['WAPE'].iloc[0]), float(bottom['WAPE'].iloc[0]))}"
            )
    for mode in sorted(child["forecast_mode"].unique()):
        mode_label = mode.replace("_", "-")
        base = child.loc[(child["forecast_mode"].eq(mode)) & child["method"].eq("child_base_or_bottom_up")]
        top_down = child.loc[(child["forecast_mode"].eq(mode)) & child["method"].eq("top_down_reconciled_child")]
        if not base.empty and not top_down.empty:
            child_rows.append((f"{mode_label}\nbefore", float(base["WAPE"].iloc[0]), COLORS["base"]))
            child_rows.append((f"{mode_label}\nafter TD", float(top_down["WAPE"].iloc[0]), COLORS["top_down"]))
    return parent_rows, child_rows, notes


def plot_relation(config: dict[str, object]) -> Path:
    ts = load_parent_timeseries(list(config["parent_files"]), str(config["gap_col"]))
    parent, child = load_effect_tables(str(config["parent_experiment"]), str(config["child_experiment"]))
    parent_rows, child_rows, notes = relation_rows(parent, child)
    max_wape = max([value for _, value, _ in parent_rows + child_rows] + [0.01]) * 1.28

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        rect(0, 0, WIDTH, HEIGHT, "#ffffff"),
    ]
    elements.extend(draw_time_series(ts, str(config["title"])))
    elements.extend(draw_bar_panel(88, 525, 490, 210, "Parent WAPE: direct before vs bottom-up after", parent_rows, max_wape))
    elements.extend(draw_bar_panel(682, 525, 490, 210, "Child WAPE: base before vs top-down after", child_rows, max_wape))
    elements.append(text(88, 820, "Effect summary", 15, "700"))
    for idx, note in enumerate(notes):
        elements.append(text(88, 846 + idx * 20, note, 13))
    elements.append(
        text(
            WIDTH - MARGIN,
            HEIGHT - 28,
            "After reconciliation sets parent-child forecast incoherence to zero by construction.",
            12,
            anchor="end",
        )
    )
    elements.append("</svg>")

    output = FIGURE_ROOT / str(config["output_name"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(elements), encoding="utf-8")
    return output


def main() -> int:
    outputs = [plot_relation(config) for config in RELATIONS.values()]
    print("Generated reconciliation comparison SVGs:")
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
