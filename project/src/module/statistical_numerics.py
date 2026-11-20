"""Past-only, auditable numerical retries for weekly auto-SARIMA."""
import warnings
import numpy as np


class SarimaConvergenceError(RuntimeError):
    def __init__(self, diagnostics):
        super().__init__('No finite converged auto-SARIMA fit; see node failure diagnostics')
        self.diagnostics = diagnostics


def fit_weekly_sarima(history, params, auto_fit=None):
    """Scale on fit history; choose finite converged candidates by past AIC.

    Optimizer retries are fixed, independent of Validation/Test performance.
    Warning text is recorded locally, not discarded or treated as convergence.
    """
    if auto_fit is None:
        from pmdarima import auto_arima
        auto_fit = auto_arima
    y = np.asarray(history, dtype=float)
    if y.ndim != 1 or len(y) < 14 or not np.isfinite(y).all():
        raise ValueError('SARIMA requires finite univariate fit history')
    offset, scale = float(y.mean()), float(y.std())
    if scale < 1e-10:
        scale = 1.
    z = (y-offset)/scale
    attempts = []
    base = dict(seasonal=True, m=7, start_p=0, start_q=0, start_P=0, start_Q=0,
                max_p=params.get('max_p', 2), max_q=params.get('max_q', 2),
                max_P=params.get('max_P', 1), max_Q=params.get('max_Q', 1),
                max_d=1, max_D=1, stepwise=True, suppress_warnings=False,
                error_action='ignore', n_jobs=1, return_valid_fits=True, maxiter=1000)
    for optimizer in ('lbfgs', 'powell'):
        candidates, valid = [], []
        failure = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                fitted = auto_fit(z, method=optimizer, **base)
                fitted = fitted if isinstance(fitted, (tuple, list)) else [fitted]
                for item in fitted:
                    result = item.arima_res_
                    converged = bool(result.mle_retvals.get('converged', False))
                    aic = float(result.aic)
                    finite_params = bool(np.isfinite(result.params).all())
                    finite_forecast = False
                    if converged and np.isfinite(aic) and finite_params:
                        try:
                            forecast = np.asarray(result.forecast(28))*scale+offset
                            finite_forecast = forecast.shape == (28,) and bool(np.isfinite(forecast).all())
                        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                            pass
                    accepted = converged and np.isfinite(aic) and finite_params and finite_forecast
                    candidates.append({'order':list(item.order),'seasonal_order':list(item.seasonal_order),
                        'aic':aic if np.isfinite(aic) else None,'converged':converged,
                        'finite_params':finite_params,'finite_forecast':finite_forecast,
                        'accepted':bool(accepted)})
                    if accepted:
                        valid.append(item)
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
                failure = f'{type(exc).__name__}: {exc}'
        attempts.append({'optimizer':optimizer,'maxiter':1000,'candidates':candidates,
                         'warnings':sorted({f'{type(w.message).__name__}: {w.message}' for w in caught}),
                         'error':failure})
        diagnostics = {'numerical_protocol':'scaled_sarima_v2',
            'transform':{'offset':offset,'scale':scale,'fit_history_only':True},
            'selection':'past-only stepwise AIC among finite converged fits',
            'attempts':attempts}
        if valid:
            chosen = min(valid, key=lambda x: x.arima_res_.aic)
            diagnostics.update(order=list(chosen.order),seasonal_order=list(chosen.seasonal_order),
                               aic=float(chosen.arima_res_.aic),converged=True,optimizer=optimizer)
            return chosen.arima_res_, diagnostics
    raise SarimaConvergenceError(diagnostics)
