"""Window splitters for dynamic allocation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


WindowStrategy = Literal["simple_holdout", "sliding_month", "expanding_month"]


@dataclass(frozen=True)
class WindowSplit:
    """Date ranges for one train/validation/test split."""

    strategy: WindowStrategy
    split_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def contains_train(self, dates: pd.Series) -> pd.Series:
        parsed = pd.to_datetime(dates)
        return parsed.between(self.train_start, self.train_end)

    def contains_valid(self, dates: pd.Series) -> pd.Series:
        parsed = pd.to_datetime(dates)
        return parsed.between(self.valid_start, self.valid_end)

    def contains_test(self, dates: pd.Series) -> pd.Series:
        parsed = pd.to_datetime(dates)
        return parsed.between(self.test_start, self.test_end)

    def as_dict(self) -> dict[str, object]:
        return {
            "window_strategy": self.strategy,
            "split_id": self.split_id,
            "train_start": self.train_start.date().isoformat(),
            "train_end": self.train_end.date().isoformat(),
            "valid_start": self.valid_start.date().isoformat(),
            "valid_end": self.valid_end.date().isoformat(),
            "test_start": self.test_start.date().isoformat(),
            "test_end": self.test_end.date().isoformat(),
        }


def month_start(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return pd.Timestamp(ts.year, ts.month, 1)


def month_end(value: str | pd.Timestamp) -> pd.Timestamp:
    return month_start(value) + pd.offsets.MonthEnd(0)


def simple_holdout_split(
    *,
    train_start: str | pd.Timestamp = "2022-01-01",
    train_end: str | pd.Timestamp = "2025-12-31",
    valid_start: str | pd.Timestamp = "2026-01-01",
    valid_end: str | pd.Timestamp = "2026-02-28",
    test_start: str | pd.Timestamp = "2026-03-01",
    test_end: str | pd.Timestamp = "2026-03-31",
) -> WindowSplit:
    return WindowSplit(
        strategy="simple_holdout",
        split_id="simple_holdout",
        train_start=pd.Timestamp(train_start),
        train_end=pd.Timestamp(train_end),
        valid_start=pd.Timestamp(valid_start),
        valid_end=pd.Timestamp(valid_end),
        test_start=pd.Timestamp(test_start),
        test_end=pd.Timestamp(test_end),
    )


def sliding_month_splits(
    *,
    first_train_start: str | pd.Timestamp = "2022-01-01",
    first_valid_month: str | pd.Timestamp = "2024-01-01",
    last_valid_month: str | pd.Timestamp = "2026-02-01",
    train_months: int = 24,
    test_start: str | pd.Timestamp = "2026-03-01",
    test_end: str | pd.Timestamp = "2026-03-31",
) -> list[WindowSplit]:
    splits: list[WindowSplit] = []
    valid_month = month_start(first_valid_month)
    last_month = month_start(last_valid_month)
    min_train_start = month_start(first_train_start)

    while valid_month <= last_month:
        train_start = valid_month - pd.DateOffset(months=train_months)
        train_end = valid_month - pd.DateOffset(days=1)
        if train_start >= min_train_start:
            splits.append(
                WindowSplit(
                    strategy="sliding_month",
                    split_id=f"sliding_valid_{valid_month:%Y%m}",
                    train_start=train_start,
                    train_end=train_end,
                    valid_start=valid_month,
                    valid_end=month_end(valid_month),
                    test_start=pd.Timestamp(test_start),
                    test_end=pd.Timestamp(test_end),
                )
            )
        valid_month += pd.DateOffset(months=1)
    return splits


def expanding_month_splits(
    *,
    train_start: str | pd.Timestamp = "2022-01-01",
    first_valid_month: str | pd.Timestamp = "2024-01-01",
    last_valid_month: str | pd.Timestamp = "2026-02-01",
    test_start: str | pd.Timestamp = "2026-03-01",
    test_end: str | pd.Timestamp = "2026-03-31",
) -> list[WindowSplit]:
    splits: list[WindowSplit] = []
    valid_month = month_start(first_valid_month)
    last_month = month_start(last_valid_month)
    start = pd.Timestamp(train_start)

    while valid_month <= last_month:
        splits.append(
            WindowSplit(
                strategy="expanding_month",
                split_id=f"expanding_valid_{valid_month:%Y%m}",
                train_start=start,
                train_end=valid_month - pd.DateOffset(days=1),
                valid_start=valid_month,
                valid_end=month_end(valid_month),
                test_start=pd.Timestamp(test_start),
                test_end=pd.Timestamp(test_end),
            )
        )
        valid_month += pd.DateOffset(months=1)
    return splits


def make_window_splits(strategies: list[WindowStrategy] | None = None) -> list[WindowSplit]:
    selected = strategies or ["simple_holdout", "sliding_month", "expanding_month"]
    splits: list[WindowSplit] = []
    if "simple_holdout" in selected:
        splits.append(simple_holdout_split())
    if "sliding_month" in selected:
        splits.extend(sliding_month_splits())
    if "expanding_month" in selected:
        splits.extend(expanding_month_splits())
    unknown = sorted(set(selected) - {"simple_holdout", "sliding_month", "expanding_month"})
    if unknown:
        raise ValueError(f"Unknown window strategies: {unknown}")
    return splits


def phase1_non_overlapping_rolling_splits() -> list[WindowSplit]:
    """Return the three pre-specified Phase 1 rolling-origin splits."""

    return [
        WindowSplit(
            strategy="expanding_month",
            split_id="phase1_R1",
            train_start=pd.Timestamp("2022-01-01"),
            train_end=pd.Timestamp("2023-12-31"),
            valid_start=pd.Timestamp("2024-01-01"),
            valid_end=pd.Timestamp("2024-03-31"),
            test_start=pd.Timestamp("2024-04-01"),
            test_end=pd.Timestamp("2024-06-30"),
        ),
        WindowSplit(
            strategy="expanding_month",
            split_id="phase1_R2",
            train_start=pd.Timestamp("2022-01-01"),
            train_end=pd.Timestamp("2024-12-31"),
            valid_start=pd.Timestamp("2025-01-01"),
            valid_end=pd.Timestamp("2025-03-31"),
            test_start=pd.Timestamp("2025-04-01"),
            test_end=pd.Timestamp("2025-06-30"),
        ),
        WindowSplit(
            strategy="expanding_month",
            split_id="phase1_R3",
            train_start=pd.Timestamp("2022-01-01"),
            train_end=pd.Timestamp("2025-12-31"),
            valid_start=pd.Timestamp("2026-01-01"),
            valid_end=pd.Timestamp("2026-02-28"),
            test_start=pd.Timestamp("2026-03-01"),
            test_end=pd.Timestamp("2026-03-31"),
        ),
    ]
