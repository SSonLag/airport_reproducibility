"""Numerically checked solvers; failed fits never silently enter selection."""
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.linear_model import lars_path_gram
from statsmodels.tsa.arima.model import ARIMA

PROTOCOL = "convergence_v1"


@dataclass
class GramLasso:
    alpha: float
    coef_: np.ndarray
    intercept_: float
    kkt_residual_: float
    n_iter_: int
    objective_: float
    solver_warnings_: list

    def predict(self, x):
        return np.asarray(x @ self.coef_).reshape(-1) + self.intercept_


def fit_lasso_grid(x, y, alphas=(1e-5, 1e-4, 1e-3, 1e-2)):
    """Solve the SAME unscaled L1 objective from centered double precision Gram.

    A Gram path avoids slow coordinate updates on the unscaled calendar and
    node columns. The KKT gate checks the original objective, not a surrogate.
    """
    x = x.astype(np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    xm, ym = np.asarray(x.mean(axis=0)).reshape(-1), float(y.mean())
    cross = np.asarray(x.T @ y).reshape(-1) - n * xm * ym
    product = x.T @ x
    gram = product.toarray() if hasattr(product, "toarray") else np.asarray(product)
    gram -= n * np.outer(xm, xm)
    gram = (gram + gram.T) / 2
    yy = float(np.mean((y - ym) ** 2))
    fitted = []
    for alpha in alphas:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, _, path, iterations = lars_path_gram(cross.copy(), gram.copy(), n_samples=n,
                alpha_min=alpha, method="lasso", max_iter=10000, return_n_iter=True)
        coef = path[:, -1]
        gradient = (gram @ coef - cross) / n
        active = np.abs(coef) > 1e-10
        violation = np.maximum(np.abs(gradient) - alpha, 0)
        violation[active] = np.abs(gradient[active] + alpha * np.sign(coef[active]))
        kkt = float(violation.max())
        if not np.isfinite(coef).all() or kkt > 1e-7:
            raise RuntimeError(f"Lasso KKT gate failed: alpha={alpha}, residual={kkt}")
        objective = .5 * (yy - 2 * coef @ cross / n + coef @ gram @ coef / n) + alpha * np.abs(coef).sum()
        fitted.append(GramLasso(alpha, coef, ym - xm @ coef, kkt, iterations,
                                float(objective), [str(w.message) for w in caught]))
    return fitted


def fit_arima_converged(history, order, score_tolerance=1e-4):
    """Fit using only one origin's history, with auditable numerical retries."""
    history = np.asarray(history, dtype=np.float64)
    mean, scale = float(history.mean()), float(history.std())
    if not np.isfinite(history).all():
        raise ValueError("Non-finite ARIMA history")
    if scale < 1e-10:
        return np.full(28, max(mean, 0.)), {"status": "constant_series_exact", "converged": True,
            "score_per_observation": 0., "attempts": [], "history_mean": mean, "history_scale": scale}
    values = (history - mean) / scale
    attempts, start = [], None
    # The statistical order and constraints stay fixed. Alternative optimizers
    # and initialization are selected by fitting diagnostics on history only.
    for initialization in ("default", "approximate_diffuse"):
        for optimizer in ("lbfgs", "powell", "lbfgs"):
            model = ARIMA(values, order=order)
            if initialization == "approximate_diffuse":
                model.initialize_approximate_diffuse()
            options = {"method": optimizer, "maxiter": 1000, "disp": 0}
            if optimizer == "lbfgs":
                options.update(pgtol=1e-7, factr=1e5)
            else:
                options.update(xtol=1e-8, ftol=1e-9)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = model.fit(start_params=start, method_kwargs=options)
                    unconstrained = model.untransform_params(result.params)
                    gradient = np.asarray(model.score(unconstrained, transformed=False)) / len(values)
                    norm = float(np.max(np.abs(gradient)))
                converged = bool(result.mle_retvals.get("converged", False))
                attempts.append({"initialization": initialization, "optimizer": optimizer,
                    "converged": converged, "score_per_observation": norm if np.isfinite(norm) else None,
                    "warnings": sorted(set(type(w.message).__name__ for w in caught))})
                start = result.params if np.isfinite(result.params).all() else None
                if converged and np.isfinite(norm) and norm <= score_tolerance:
                    prediction = np.maximum(np.asarray(result.forecast(28)) * scale + mean, 0)
                    if not np.isfinite(prediction).all():
                        raise ValueError("Non-finite ARIMA forecast")
                    return prediction, {"status": "converged", "converged": True,
                        "score_per_observation": norm, "attempts": attempts,
                        "history_mean": mean, "history_scale": scale}
            except (np.linalg.LinAlgError, ValueError) as exc:
                attempts.append({"initialization": initialization, "optimizer": optimizer,
                                  "converged": False, "error": str(exc)})
                start = None
        start = None
    raise RuntimeError(f"ARIMA did not satisfy convergence gates: order={order}, attempts={attempts}")
