"""Canonical calibration and test-informed reconciliation selectors.

WAPE gains are ratios (not percentages). Base wins when best gain <= 1e-10.
Positive-gain ties use fixed method order. SAS ranks all methods before gates,
uses average percentile ranks, and treats undefined MSESS as ineligible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METHOD_ORDER = ('Bottom-Up', 'TDGSA', 'TDGSF', 'TDFP', 'OLS', 'WLS',
                'MinT-S', 'NSeries', 'LR8', 'LR16', 'LR32')
ACTION_ORDER = ('Base', *METHOD_ORDER)
WAPE_TIE_TOLERANCE = 1e-10
ALIGNMENT_TIE_TOLERANCE = 1e-15


def action_sort_key(method: str) -> int:
    try:
        return ACTION_ORDER.index(method)
    except ValueError as error:
        raise ValueError(f'Method is absent from ACTION_ORDER: {method}') from error


def _validate_condition(condition: pd.DataFrame, tolerance: float) -> None:
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Selection tolerance must be finite and non-negative')
    methods = condition['Reconciliation'].astype(str)
    if methods.duplicated().any() or set(methods) != set(METHOD_ORDER):
        raise ValueError('Each condition must contain each of the 11 methods exactly once')


def tied_actions(
    condition: pd.DataFrame, gain_column: str,
    tolerance: float = WAPE_TIE_TOLERANCE,
) -> tuple[str, tuple[str, ...], float]:
    _validate_condition(condition, tolerance)
    if not np.isfinite(condition[gain_column].to_numpy(dtype=float)).all():
        raise ValueError(f'Selection gains must be finite: {gain_column}')
    gains = {'Base': 0.0,
             **condition.set_index('Reconciliation')[gain_column].astype(float).to_dict()}
    best_gain = max(gains.values())
    if best_gain <= tolerance:
        acceptable = tuple(action for action in ACTION_ORDER if abs(gains[action]) <= tolerance)
        return 'Base', acceptable, 0.0
    acceptable = tuple(action for action in METHOD_ORDER
                       if abs(gains[action] - best_gain) <= tolerance)
    canonical = min(acceptable, key=action_sort_key)
    return canonical, acceptable, float(gains[canonical])


def add_alignment_percentile(
    condition: pd.DataFrame, group_columns: list[str] | None = None,
) -> pd.DataFrame:
    work = condition.copy()
    for original, percentile in [('Calibration Airport WAPE Gain', 'WAPE Percentile'),
                                  ('Calibration MSESS', 'MSESS Percentile')]:
        values = work.groupby(group_columns)[original] if group_columns else work[original]
        work[percentile] = values.rank(pct=True, method='average')
    work['Alignment Percentile'] = np.sqrt(work['WAPE Percentile'] * work['MSESS Percentile'])
    return work


def sas_eligible(condition: pd.DataFrame, tolerance: float = WAPE_TIE_TOLERANCE) -> pd.DataFrame:
    _validate_condition(condition, tolerance)
    gains = condition['Calibration Airport WAPE Gain'].to_numpy(dtype=float)
    msess = condition['Calibration MSESS'].to_numpy(dtype=float)
    if not np.isfinite(gains).all() or np.isinf(msess).any():
        raise ValueError('SAS requires finite gains and finite-or-NaN MSESS')
    return condition.loc[
        (condition['Calibration MSESS'] > 0)
        & (condition['Calibration Airport WAPE Gain'] > tolerance)
        & (condition['Positive MSESS Windows'] >= 3)
        & (condition['Positive WAPE Windows'] >= 3)
    ].copy()


def choose_sas(
    condition: pd.DataFrame, tolerance: float = WAPE_TIE_TOLERANCE,
) -> tuple[str, float]:
    work = add_alignment_percentile(condition)
    eligible = sas_eligible(work, tolerance)
    if eligible.empty:
        return 'Base', np.nan
    best_score = float(eligible['Alignment Percentile'].max())
    tied = eligible.loc[np.isclose(eligible['Alignment Percentile'], best_score,
                                  atol=ALIGNMENT_TIE_TOLERANCE, rtol=0)]
    chosen = min(tied['Reconciliation'].astype(str), key=action_sort_key)
    return chosen, best_score
