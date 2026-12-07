"""Prospective reconstruction. No saved legacy predictions or checkpoints reused.

Dates named `first` are first TARGET dates; cutoff_date = first - one day.
All supervised windows have their entire target block inside their split.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from src.economic_data import RecordedVintages
from src.checkpoint_storage import POLICY as STORAGE_POLICY, retire_model_blobs
from src.seed_results import save_bundle, validate_bundle, reconciliation_metrics
from src.module.common import configure, legacy, write_json, wape, source
from src.module.economic_overlay import fit_heads, history_features, apply_head

LENGTH, HORIZON = 364, 28
INFOS = ('history', 'timing_only', 'gdp', 'esi', 'gdp_esi')
CLASSICAL = {'ridge', 'lasso', 'xgboost', 'lightgbm'}
STATISTICAL = {'arima', 'sarima_auto_weekly', 'ets_ana_weekly'}
SEASONAL = {'seasonal_naive_7': 7, 'seasonal_naive_364': 364}
TRAIN_START = pd.Timestamp('2016-01-01')
GRID_ANCHOR = pd.Timestamp('2018-01-01')


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def atomic_dump(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    joblib.dump(value, temp)
    temp.replace(path)


def origins(dates, start, end, stride=7, anchor=GRID_ANCHOR):
    """Indices of first targets, on a global grid, full horizon inside split."""
    dates = pd.DatetimeIndex(dates)
    eligible = ((dates >= pd.Timestamp(start)) &
                (dates + pd.Timedelta(days=HORIZON-1) <= pd.Timestamp(end)) &
                ((dates-anchor).days % stride == 0))
    ids = np.flatnonzero(eligible)
    return ids[(ids >= LENGTH) & (ids+HORIZON <= len(dates))]


def training_ids(dates, end, stride):
    return origins(dates, TRAIN_START+pd.Timedelta(days=LENGTH), end,
                   stride=stride, anchor=TRAIN_START+pd.Timedelta(days=LENGTH))


def scaler(values, dates, end):
    mask = (dates >= TRAIN_START) & (dates <= pd.Timestamp(end))
    x = values[mask]
    if len(x) < LENGTH or not np.isfinite(x).all():
        raise ValueError('Insufficient or invalid scaler training data')
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1.
    return mean, scale


def date_marks(dates):
    dates = pd.DatetimeIndex(dates)
    return np.column_stack([dates.month, dates.day, dates.dayofweek, dates.dayofyear]).astype('float32')


def arrays(values, dates, ids, mean, scale, label_len=182):
    """Decoder future is ALWAYS zero; calendar marks contain no target values."""
    ids = np.asarray(ids)
    if not len(ids):
        raise ValueError('Empty window set')
    if ids.min() < LENGTH or ids.max()+HORIZON > len(values):
        raise ValueError('Invalid window bounds')
    x = np.stack([(values[i-LENGTH:i]-mean)/scale for i in ids]).astype('float32')
    y = np.stack([(values[i:i+HORIZON]-mean)/scale for i in ids]).astype('float32')
    xm = np.stack([date_marks(dates[i-LENGTH:i]) for i in ids])
    ym = np.stack([date_marks(dates[i:i+HORIZON]) for i in ids])
    # -0 is 0: handle zero label length explicitly.
    prefix = x[:, -label_len:] if label_len else x[:, :0]
    dec = np.concatenate([prefix, np.zeros((len(ids), HORIZON, values.shape[1]), dtype='float32')], axis=1)
    dm = np.stack([date_marks(dates[i-label_len:i+HORIZON]) for i in ids])
    return {'X': x, 'Y': y, 'X_mark': xm, 'Y_mark': ym, 'X_dec': dec, 'X_dec_mark': dm}


def actuals(values, ids):
    return np.stack([values[i:i+HORIZON] for i in ids])


def mint_projection(s, covariance):
    precision_s = np.linalg.solve(covariance, s)
    return s @ np.linalg.solve(s.T @ precision_s, precision_s.T)


def temporal_basis(values, length):
    """Same per-channel lag-correlation eigensystem as legacy OLinear.

    The caller passes ONLY the current fold's available training observations.
    """
    correlation = np.zeros((length, length), dtype=float)
    count = 0
    for j in range(values.shape[1]):
        lagged = np.lib.stride_tricks.sliding_window_view(values[:, j], length)
        covariance = np.cov(lagged, rowvar=False)
        variance = np.diag(covariance)
        if not np.isfinite(covariance).all() or np.any(variance <= 1e-8):
            continue
        correlation += covariance/np.sqrt(np.outer(variance, variance))
        count += 1
    if not count:
        raise ValueError('No nondegenerate channel for fold-local OLinear basis')
    correlation /= count
    _, eigenvectors = np.linalg.eigh((correlation+correlation.T)/2)
    q = eigenvectors[:, ::-1].T.astype('float32')
    if not np.allclose(q@q.T, np.eye(length), atol=1e-5):
        raise ValueError('OLinear basis not orthogonal')
    return q


def shrink_covariance(errors):
    """Centered Schafer-Strimmer diagonal-target estimator, matching legacy MinT.

    Degenerate variance/PD handling is fixed in advance and audited, never tuned.
    """
    e = np.asarray(errors, dtype=float)
    if e.ndim != 2 or len(e) < 3 or not np.isfinite(e).all():
        raise ValueError('MinT requires >=3 finite OOS error vectors')
    z = e-e.mean(0)
    n, k = z.shape
    c = z.T @ z/n
    v = np.diag(c).copy()
    floor = max(float(v.max())*1e-10, 1e-10)
    safe = np.maximum(v, floor)
    standardized = z/np.sqrt(safe)
    corr = c/np.sqrt(np.outer(safe, safe))
    np.fill_diagonal(corr, 1.)
    cross = standardized.T @ standardized
    var = ((standardized**2).T @ (standardized**2)-cross**2/n)/(n*(n-1))
    np.fill_diagonal(var, 0.)
    den = np.square(corr-np.eye(k)).sum()
    delta = float(np.clip(var.sum()/den, 0, 1)) if den > 0 else 1.
    # Restore prescribed variance floor, retaining ordinary formula otherwise.
    c = c.copy()
    np.fill_diagonal(c, safe)
    w = (1-delta)*c+delta*np.diag(safe)
    minimum = float(np.linalg.eigvalsh(w)[0])
    jitter = max(0., floor-minimum)
    w += jitter*np.eye(k)
    return w, np.diag(safe), {'samples': n, 'shrinkage_intensity': delta,
        'variance_floor': floor, 'floored_nodes': int((v < floor).sum()),
        'jitter': jitter, 'condition_number': float(np.linalg.cond(w)),
        'error_bias': e.mean(0).tolist()}


def features(values, dates, ids, mean, scale, gdp, esi):
    history = np.stack([(values[i-LENGTH:i]-mean)/scale for i in ids])
    # Calendar refers to first target; macro availability uses previous day cutoff.
    h = history_features({'history': history, 'origins': dates[ids]}, 'daily')
    extras = {'history': None, 'timing_only': np.column_stack([gdp[:, 2], esi[:, 2]]),
              'gdp': gdp, 'esi': esi, 'gdp_esi': np.column_stack([gdp, esi])}
    return {key: h if x is None else np.concatenate([h, np.broadcast_to(x[:, None],
            (len(ids), values.shape[1], x.shape[1]))], axis=-1) for key, x in extras.items()}


class Experiment:
    def __init__(self, args):
        self.a = args
        self.out = args.output_dir.resolve()
        if self.out.is_relative_to(args.legacy_root.resolve()):
            raise ValueError('Output must be outside the legacy repository')
        self.factory = None
        if args.data_panel:
            with np.load(args.data_panel, allow_pickle=False) as z:
                self.values = z['values'].astype(float)
                self.dates = pd.DatetimeIndex(z['dates'])
                self.s = z['summing_matrix'].astype(float)
                self.nodes = z['nodes'].astype(str)
                self.levels = z['levels'].astype(str)
                self.bottom = z['bottom_indices'].astype(int)
        else:
            self.factory = configure(args.legacy_root)
            sup = legacy('supplement')
            h = sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
                reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,
                hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
            self.values = np.asarray(h['all_values'], dtype=float)
            self.dates = pd.DatetimeIndex(h['dates'])
            self.s = np.asarray(h['summing_matrix'], dtype=float)
            self.nodes = np.concatenate([np.asarray(h['level_nodes'][level], dtype=str)
                                         for level in ('europe', 'region', 'state', 'airport')])
            self.levels = np.concatenate([np.repeat(level, len(h['level_nodes'][level]))
                                          for level in ('europe', 'region', 'state', 'airport')])
            self.bottom = np.arange(self.s.shape[0])[h['level_slices']['airport']]
        self.validate_data()
        self.gdp = RecordedVintages(args.economic_dir/'raw/ecb_rtd_gdp_history.csv', 'Q')
        self.esi = RecordedVintages(args.economic_dir/'raw/ecb_rtd_esi_history.csv', 'M')
        self.grids = json.loads(args.candidate_grid.read_text()) if args.candidate_grid else {}
        from src.module import MODELS
        if set(self.grids)-set(MODELS):
            raise ValueError('Candidate grid has unknown model keys')
        for model in args.models:
            candidates = self.grids.setdefault(model, [{'params': {}, 'learning_rate': 1e-4}])
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f'Empty/invalid candidate list: {model}')
            for c in candidates:
                if set(c)-{'params', 'learning_rate'} or not isinstance(c.get('params', {}), dict):
                    raise ValueError(f'Invalid candidate: {c}')
                if float(c.get('learning_rate', 1e-4)) <= 0:
                    raise ValueError('learning_rate must be positive')
                if model in SEASONAL and c.get('params'):
                    raise ValueError('Seasonal naive has no tunable parameters')
        self.device = args.device
        neural = set(args.models)-CLASSICAL-STATISTICAL-set(SEASONAL)
        if neural:
            import torch
            torch.set_num_threads(args.workers)
            if self.device == 'auto':
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            if self.device.startswith('cuda') and not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable')
        self.macro_cache = {}

    def validate_data(self):
        if self.values.shape != (len(self.dates), len(self.nodes)) or len(self.levels) != len(self.nodes):
            raise ValueError('Hierarchy dimensions differ')
        if self.s.shape != (103, 71) or len(self.bottom) != 71 or len(set(self.nodes)) != 103:
            raise ValueError('Expected 103 nodes / 71 airports with unique node IDs')
        if not np.array_equal(self.s[self.bottom], np.eye(71)):
            raise ValueError('bottom_indices must follow summing-matrix column order')
        if not np.all(np.diff(self.dates.values) == np.timedelta64(1, 'D')) or not np.isfinite(self.values).all():
            raise ValueError('Raw data must be finite, complete, chronological daily observations')
        if (self.values < 0).any() or not np.allclose(self.values, self.values[:, self.bottom] @ self.s.T, atol=.05):
            raise ValueError('Actual traffic must be nonnegative and coherent')
        if self.dates.min() > TRAIN_START or self.dates.max() < pd.Timestamp(self.a.test_end):
            raise ValueError('Raw data do not cover the protocol period')
        if pd.Timestamp(self.a.test_end) < pd.Timestamp('2023-01-28'):
            raise ValueError('Test end must allow a full Test horizon')
        if set(self.levels) != {'europe', 'region', 'state', 'airport'}:
            raise ValueError('Unexpected hierarchy levels')

    def signature(self):
        settings = {key: value for key, value in vars(self.a).items()
                    if key not in {'stage', 'output_dir', 'candidate_grid'}}
        settings = json.loads(json.dumps(settings, default=str))
        code = [source(Path(__file__)), source(Path(__file__).parents[1]/'scripts/run_prospective_experiment.py'),
                source(Path(__file__).parent/'checkpoint_storage.py'),
                source(Path(__file__).parent/'seed_results.py'),
                source(Path(__file__).parent/'module/economic_overlay.py'),
                source(Path(__file__).parent/'economic_data.py')]
        # Bind all local/legacy model source files, not old checkpoints.
        for root in (Path(__file__).parent/'module', self.a.legacy_root/'src'):
            if root.exists():
                code.extend(source(p) for p in sorted(root.rglob('*.py')))
        for filename in ('run_full_forecast_reconciliation_matrix.py', 'run_prior_study_reconciliation_supplement.py'):
            path = self.a.legacy_root/'scripts/evaluation'/filename
            if path.exists():
                code.append(source(path))
        raw_hash = hashlib.sha256(self.values.tobytes()+self.dates.values.tobytes()+self.s.tobytes()+
                                  self.nodes.tobytes()+self.levels.tobytes()).hexdigest()
        versions = {}
        for package in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'statsmodels', 'lightgbm', 'xgboost', 'pmdarima'):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        return {'protocol': 'prospective_v1', 'storage_policy': STORAGE_POLICY, 'settings': settings, 'grid': self.grids,
                'code': code, 'data_sha256': raw_hash, 'versions': versions,
                'macro': [source(self.a.economic_dir/'raw'/name) for name in
                          ('ecb_rtd_gdp_history.csv', 'ecb_rtd_esi_history.csv')],
                'availability_assumption': 'traffic observed by end of cutoff_date; no publication lag',
                'test_status': 'previously inspected period; leakage-corrected reanalysis, not fresh holdout'}

    def ids(self, split):
        start, end = {'oof': ('2018-01-01', '2020-12-31'),
                      'selection': ('2021-01-01', '2021-12-31'),
                      'calibration': ('2022-01-01', '2022-12-31'),
                      'test': ('2023-01-01', self.a.test_end)}[split]
        return origins(self.dates, start, end)

    def macro(self, ids):
        key = tuple(ids)
        if key not in self.macro_cache:
            gs, es, audit = [], [], []
            for i in ids:
                cutoff = self.dates[i]-pd.Timedelta(days=1)
                g, ga = self.gdp.features(cutoff, self.a.buffer_days)
                e, ea = self.esi.features(cutoff, self.a.buffer_days)
                gs.append(g); es.append(e)
                audit.append({'first_target': str(self.dates[i].date()), 'gdp': ga, 'esi': ea})
            self.macro_cache[key] = np.asarray(gs), np.asarray(es), audit
        return self.macro_cache[key]

    def xfeatures(self, ids, mean, scale):
        g, e, _ = self.macro(ids)
        return features(self.values, self.dates, ids, mean, scale, g, e)

    def builder(self, name, channels, seed, params):
        if name in {'resnet18', 'resnet50', 'lstm'}:
            if params:
                raise ValueError(f'{name}: local architecture has fixed params; tune learning_rate instead')
            from src.module import get_forecaster
            return get_forecaster(name).build(channels)
        if self.factory is None:
            self.factory = configure(self.a.legacy_root)
        if name == 'olinear' and not {'q_input_path', 'q_output_path'} <= set(params):
            raise ValueError('OLinear requires fold-local bases; legacy full-data bases are forbidden')
        return self.factory.build_model(self.factory.ModelConfig(name, random_state=seed, params=params),
                                        input_size=channels, seq_len=LENGTH, pred_len=HORIZON)

    def neural_forward(self, net, ar, ids):
        from src.module.common import marks
        import torch
        x = torch.as_tensor(ar['X'][ids], device=self.device)
        interface = getattr(net, 'forecasting_interface', 'encoder_decoder')
        if interface == 'encoder_only':
            result = net(x)
        else:
            xm = torch.as_tensor(marks(ar['X_mark'][ids]), device=self.device)
            if interface == 'encoder_optional_marks':
                result = net(x, xm if getattr(net, 'use_time_features', False) else None)
            else:
                xd = torch.as_tensor(ar['X_dec'][ids], device=self.device)
                dm = torch.as_tensor(marks(ar['X_dec_mark'][ids]), device=self.device)
                result = net(x, xm, xd, dm)
        return result[0] if isinstance(result, tuple) else result

    def train_neural(self, name, candidate, values, fit_end, folder, seed):
        import torch
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        params = dict(candidate.get('params', {}))
        if name == 'olinear' and {'q_input_path', 'q_output_path'} & set(params):
            raise ValueError('User-supplied OLinear bases are forbidden; bases are regenerated per fold')
        label_len = int(params.get('label_len', min(LENGTH//2, 182)))
        if not 0 <= label_len <= LENGTH:
            raise ValueError('Invalid decoder label_len')
        inner_end = fit_end-pd.Timedelta(days=self.a.inner_days)
        ti = training_ids(self.dates, inner_end, self.a.train_stride)
        vi = origins(self.dates, inner_end+pd.Timedelta(days=1), fit_end)
        if not len(ti) or not len(vi):
            raise ValueError('Insufficient past data for inner early stopping')
        mean, scale = scaler(values, self.dates, inner_end)
        train = arrays(values, self.dates, ti, mean, scale, label_len)
        val = arrays(values, self.dates, vi, mean, scale, label_len)
        def basis_params(end, phase):
            effective = dict(params)
            if name == 'olinear':
                basis_dir = folder/f'basis_{phase}'
                basis_dir.mkdir(parents=True, exist_ok=True)
                past = values[(self.dates >= TRAIN_START) & (self.dates <= end)]
                for kind, length in [('input', LENGTH), ('output', HORIZON)]:
                    path = basis_dir/f'q_{kind}.npy'
                    if not path.exists():
                        q = temporal_basis(past, length)
                        with path.with_suffix('.tmp').open('wb') as stream:
                            np.save(stream, q)
                        path.with_suffix('.tmp').replace(path)
                    effective[f'q_{kind}_path'] = str(path)
                write_json(basis_dir/'audit.json', {'fit_end': str(end.date()),
                    'sources': [source(basis_dir/f'q_{kind}.npy') for kind in ('input', 'output')]})
            return effective

        net = self.builder(name, values.shape[1], seed, basis_params(inner_end, 'inner')).to(self.device)
        rng = np.random.default_rng(seed)

        def epoch(ar, optimizer):
            net.train()
            order = rng.permutation(len(ar['X']))
            for start in range(0, len(order), self.a.batch_size):
                selected = order[start:start+self.a.batch_size]
                # BatchNorm at length one is not used; a single sequence is valid.
                optimizer.zero_grad(set_to_none=True)
                prediction = self.neural_forward(net, ar, selected)
                target = torch.as_tensor(ar['Y'][selected], device=self.device)
                if prediction.shape != target.shape:
                    raise ValueError(f'Network output shape {prediction.shape} != {target.shape}')
                loss = torch.nn.functional.mse_loss(prediction, target)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite neural training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                optimizer.step()

        def predict(ar):
            net.eval()
            predictions = []
            with torch.inference_mode():
                for start in range(0, len(ar['X']), self.a.batch_size):
                    predictions.append(self.neural_forward(net, ar,
                        np.arange(start, min(start+self.a.batch_size, len(ar['X'])))).cpu().numpy())
            return np.concatenate(predictions)

        lr = float(candidate.get('learning_rate', 1e-4))
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        best, selected_epoch, waiting, history = float('inf'), 0, 0, []
        for ep in range(1, self.a.epochs+1):
            epoch(train, optimizer)
            score = wape(actuals(values, vi), predict(val)*scale+mean)
            history.append({'epoch': ep, 'validation_wape_pct': score})
            print(f'  {name} seed={seed} cutoff={fit_end.date()} epoch={ep} inner_WAPE={score:.5f}', flush=True)
            if score < best-1e-6:
                best, selected_epoch, waiting = score, ep, 0
            else:
                waiting += 1
            if waiting >= self.a.patience:
                break
        # Refit on ALL available past data with a fixed number of epochs.
        del train, val, optimizer, net
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        mean, scale = scaler(values, self.dates, fit_end)
        full_ids = training_ids(self.dates, fit_end, self.a.train_stride)
        full = arrays(values, self.dates, full_ids, mean, scale, label_len)
        net = self.builder(name, values.shape[1], seed, basis_params(fit_end, 'full')).to(self.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        for _ in range(selected_epoch):
            epoch(full, optimizer)
        path = folder/f'seed_{seed}.pt'
        temporary = path.with_suffix('.tmp')
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, temporary)
        temporary.replace(path)
        write_json(folder/f'seed_{seed}.json', {'selected_epoch': selected_epoch,
            'inner_train_end': str(inner_end.date()), 'inner_validation_end': str(fit_end.date()),
            'final_train_end': str(fit_end.date()), 'history': history})
        return mean, scale

    def fit_level(self, name, candidate, values, end, folder):
        end = pd.Timestamp(end)
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder/'fit.json'
        if marker.exists():
            record = json.loads(marker.read_text())
            if record['fit_end'] != str(end.date()) or record['candidate'] != candidate:
                raise ValueError(f'Fit cache mismatch: {folder}')
            return record
        mean, scale = scaler(values, self.dates, end)
        params = candidate.get('params', {})
        if name in SEASONAL:
            pass
        elif name in STATISTICAL:
            # Parameters fit only through end. Later observations update states,
            # never coefficients. No Test AIC/order selection or optimizer calls.
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
            data = values[(self.dates >= TRAIN_START) & (self.dates <= end)]
            if name == 'ets_ana_weekly':
                if params:
                    raise ValueError('ETS uses fixed additive/no-trend/weekly structure')
                specifications = [None]
            elif name == 'arima':
                if set(params)-{'order'}:
                    raise ValueError('ARIMA accepts order only')
                specifications = [(tuple(params.get('order', [1, 1, 1])), (0, 0, 0, 0))]
            else:
                if set(params)-{'max_p', 'max_q', 'max_P', 'max_Q'}:
                    raise ValueError('SARIMA accepts max_p/max_q/max_P/max_Q only')
                specifications = []
            for j in range(values.shape[1]):
                path = folder/f'node_{j}.joblib'
                if path.exists():
                    continue
                if name == 'sarima_auto_weekly':
                    from src.module.statistical_numerics import fit_weekly_sarima, SarimaConvergenceError
                    try:
                        best, diagnostics = fit_weekly_sarima(data[:, j], params)
                    except SarimaConvergenceError as exc:
                        failure = folder/f'node_{j}_failure.json'
                        write_json(failure, exc.diagnostics)
                        raise RuntimeError(f'auto-SARIMA did not converge: {failure}') from exc
                    # Persist transform before the model: no completed cache may
                    # exist without the units required by append/forecast.
                    write_json(folder/f'node_{j}.json', diagnostics)
                    atomic_dump(best, path)
                    continue
                best, diagnostics = None, []
                for specification in specifications:
                    if specification is None:
                        model = ExponentialSmoothing(data[:, j], seasonal=7, initialization_method='estimated')
                    else:
                        order, season = specification
                        model = SARIMAX(data[:, j], order=order, seasonal_order=season, trend='n')
                    result = model.fit(disp=False, maxiter=1000)
                    converged = bool(result.mle_retvals.get('converged', False))
                    diagnostics.append({'specification': specification, 'converged': converged, 'aic': float(result.aic)})
                    if converged and np.isfinite(result.aic) and (best is None or result.aic < best.aic):
                        best = result
                if best is None:
                    raise RuntimeError(f'No converged statistical fit: {folder}/node_{j}')
                atomic_dump(best, path)
                write_json(folder/f'node_{j}.json', {'candidate_fits': diagnostics})
        elif name in CLASSICAL:
            if self.factory is None:
                self.factory = configure(self.a.legacy_root)
            ti = training_ids(self.dates, end, self.a.train_stride)
            ar = arrays(values, self.dates, ti, mean, scale)
            x = legacy('supplement').MATRIX.build_classical_design(ar['X'], ar['Y_mark'], origin_indices=np.arange(len(ti)))
            y = ar['Y'].transpose(0, 2, 1).reshape(-1)
            for seed in self.a.seeds:
                if name == 'ridge':
                    from sklearn.linear_model import Ridge
                    model = Ridge(**{'alpha': 1., 'solver': 'lsqr', **params}).fit(x, y)
                elif name == 'lasso':
                    from src.module.numerical import fit_lasso_grid
                    if set(params)-{'alpha'}:
                        raise ValueError('Lasso accepts alpha only')
                    model = fit_lasso_grid(x, y, [params.get('alpha', 1e-3)])[0]
                else:
                    effective = {'n_jobs': self.a.workers, **params}
                    model = self.factory.build_model(self.factory.ModelConfig(name, random_state=seed, params=effective))
                    model.fit(x, y)
                atomic_dump(model, folder/f'seed_{seed}.joblib')
        else:
            for seed in self.a.seeds:
                mean, scale = self.train_neural(name, candidate, values, end, folder, seed)
        supervised_end = None
        if name not in SEASONAL and name not in STATISTICAL:
            supervised_ids = training_ids(self.dates, end, self.a.train_stride)
            supervised_end = str(self.dates[supervised_ids[-1]+HORIZON-1].date())
        record = {'fit_end': str(end.date()), 'candidate': candidate, 'mean': mean.tolist(),
                  'scale': scale.tolist(), 'traffic_availability': 'end-of-day cutoff, zero reporting lag',
                  'max_supervised_target': supervised_end, 'seeds': self.a.seeds}
        write_json(marker, record)
        return record

    def predict_level(self, name, candidate, values, ids, folder, fit,
                      seed_cache=None, seed_nodes=None, seed_levels=None):
        cutoff = self.dates[ids[0]]-pd.Timedelta(days=1)
        if pd.Timestamp(fit['fit_end']) > cutoff:
            raise AssertionError('Forecast checkpoint is from the future')
        if name in SEASONAL:
            period = SEASONAL[name]
            return np.stack([values[i-period+np.arange(HORIZON) % period] for i in ids])
        if name in STATISTICAL:
            end_pos = self.dates.get_loc(pd.Timestamp(fit['fit_end']))
            out = np.empty((len(ids), HORIZON, values.shape[1]))
            for j in range(values.shape[1]):
                result = joblib.load(folder/f'node_{j}.joblib')
                offset, unit = 0., 1.
                if name == 'sarima_auto_weekly':
                    diagnostics = json.loads((folder/f'node_{j}.json').read_text())
                    transform = diagnostics.get('transform', {})
                    offset, unit = transform.get('offset', 0.), transform.get('scale', 1.)
                cursor = end_pos+1
                for k, first in enumerate(ids):
                    if first > cursor:
                        result = result.append((values[cursor:first, j]-offset)/unit, refit=False)
                    cursor = first
                    out[k, :, j] = np.asarray(result.forecast(HORIZON))*unit+offset
                    if not np.isfinite(out[k, :, j]).all():
                        raise RuntimeError(f'Non-finite {name} forecast: {folder}/node_{j}, origin={first}')
            return np.maximum(out, 0)
        mean, scale = np.array(fit['mean']), np.array(fit['scale'])
        params = candidate.get('params', {})
        ar = arrays(values, self.dates, ids, mean, scale, int(params.get('label_len', 182)))
        result = []
        if name in CLASSICAL:
            if self.factory is None:
                self.factory = configure(self.a.legacy_root)
            x = legacy('supplement').MATRIX.build_classical_design(ar['X'], ar['Y_mark'], origin_indices=np.arange(len(ids)))
            for seed in self.a.seeds:
                model = joblib.load(folder/f'seed_{seed}.joblib')
                pred = np.asarray(model.predict(x)).reshape(len(ids), values.shape[1], HORIZON).transpose(0, 2, 1)
                result.append(np.maximum(pred*scale+mean, 0))
        else:
            import torch
            if name == 'olinear':
                params = {**params, 'q_input_path': str(folder/'basis_full/q_input.npy'),
                          'q_output_path': str(folder/'basis_full/q_output.npy')}
            for seed in self.a.seeds:
                net = self.builder(name, values.shape[1], seed, params).to(self.device)
                net.load_state_dict(torch.load(folder/f'seed_{seed}.pt', map_location=self.device, weights_only=True))
                net.eval(); batches = []
                with torch.inference_mode():
                    for start in range(0, len(ids), self.a.batch_size):
                        selected = np.arange(start, min(start+self.a.batch_size, len(ids)))
                        batches.append(self.neural_forward(net, ar, selected).cpu().numpy())
                result.append(np.concatenate(batches)*scale+mean)
                del net
        if seed_cache is not None:
            return save_bundle(seed_cache,ids,self.a.seeds,np.stack(result),
                               actuals(values,ids),seed_nodes,seed_levels)
        return np.mean(result, axis=0)

    def summarize_seed_split(self,name,cidx,split,ids):
        if name in SEASONAL or name in STATISTICAL:
            return
        parent=self.out/'base'/name/f'candidate_{cidx}'
        groups=sorted((parent/'seed_predictions').glob(f'{split}_*.npz'))
        available={}
        for file in groups:
            validate_bundle(file,expected_seeds=self.a.seeds)
            with np.load(file) as z:
                if not np.array_equal(z['nodes'],self.nodes):
                    raise ValueError('Seed node order differs')
                for j,origin in enumerate(z['ids']):
                    if int(origin) in available:
                        raise ValueError('Duplicate origin in seed bundles')
                    available[int(origin)]=z['prediction_by_seed'][:,j]
        covered=np.array([int(i) for i in ids if int(i) in available],dtype=int)
        missing=[int(i) for i in ids if int(i) not in available]
        if len(covered):
            predictions=np.stack([available[int(i)] for i in covered],axis=1)
            save_bundle(parent/f'{split}_by_seed.npz',covered,self.a.seeds,predictions,
                        actuals(self.values,covered),self.nodes,self.levels)
        write_json(parent/f'{split}_seed_coverage.json',{
            'seeds':self.a.seeds,'expected_origins':len(ids),'saved_origins':len(covered),
            'missing_origin_ids':missing,'complete':not missing,
            'note':'Earlier ensemble-only caches are retained; missing seed predictions are not reconstructed'})
        if missing and split in {'calibration','test'}:
            raise RuntimeError(f'{name} {split}: missing seed predictions for {len(missing)} origins; '
                               'do not retire model weights or report seed variability from the ensemble cache')

    def base(self, name, cidx, split):
        candidate = self.grids[name][cidx]
        ids = self.ids(split)
        path = self.out/'base'/name/f'candidate_{cidx}'/f'{split}.npz'
        if path.exists():
            with np.load(path) as z:
                if (not np.array_equal(z['ids'], ids) or
                    z['prediction'].shape != (len(ids), HORIZON, len(self.nodes)) or
                    not np.isfinite(z['prediction']).all()):
                    raise ValueError('Forecast cache origins differ')
                self.summarize_seed_split(name,cidx,split,ids)
                return z['prediction']
        if split == 'oof':
            months = ((self.dates[ids].year-2018)*12+self.dates[ids].month-1)//self.a.refit_months
            groups = []
            for month in np.unique(months):
                positions = np.flatnonzero(months == month)
                start = pd.Timestamp('2018-01-01')+pd.DateOffset(months=int(month)*self.a.refit_months)
                groups.append((positions, start-pd.Timedelta(days=1)))
        else:
            groups = [(np.arange(len(ids)), pd.Timestamp('2020-12-31' if split == 'selection' else '2021-12-31'))]
        output = np.empty((len(ids), HORIZON, len(self.nodes)))
        audits = []
        for positions, fit_end in groups:
            selected = ids[positions]
            group_cache = path.parent/'chunks'/f'{split}_{fit_end.date()}.npz'
            if group_cache.exists():
                with np.load(group_cache) as z:
                    if (not np.array_equal(z['ids'], selected) or
                        z['prediction'].shape != (len(selected), HORIZON, len(self.nodes)) or
                        not np.isfinite(z['prediction']).all()):
                        raise ValueError('Chunk origin mismatch')
                    output[positions] = z['prediction']
                continue
            print(f'Forecast {name} candidate={cidx} {split} cutoff={fit_end.date()} origins={len(selected)}', flush=True)
            seeded=name not in SEASONAL and name not in STATISTICAL
            seed_group=path.parent/'seed_predictions'/f'{split}_{fit_end.date()}.npz'
            seed_output=np.empty((len(self.a.seeds),len(selected),HORIZON,len(self.nodes))) if seeded else None
            for level in ('europe', 'region', 'state', 'airport'):
                ni = np.flatnonzero(self.levels == level)
                values = self.values[:, ni]
                folder = self.out/'models'/name/f'candidate_{cidx}'/str(fit_end.date())/level
                if split == 'test':
                    fit = json.loads(self.require(folder/'fit.json').read_text())
                    if fit['fit_end'] != '2021-12-31' or fit['candidate'] != candidate:
                        raise ValueError('Test requires the frozen final checkpoint')
                else:
                    fit = self.fit_level(name, candidate, values, fit_end, folder)
                seed_level=seed_group.with_suffix('')/f'{level}.npz' if seeded else None
                pred = self.predict_level(name, candidate, values, selected, folder, fit,
                    seed_cache=seed_level,seed_nodes=self.nodes[ni],seed_levels=self.levels[ni])
                if seeded:
                    validate_bundle(seed_level,selected,self.a.seeds)
                    with np.load(seed_level) as z:
                        seed_output[:,:,:,ni]=z['prediction_by_seed']
                if pred.shape != (len(selected), HORIZON, len(ni)) or not np.isfinite(pred).all():
                    raise ValueError('Invalid base forecasts')
                output[np.ix_(positions, np.arange(HORIZON), ni)] = pred
                audits.append({'level': level, 'fit_end': str(fit_end.date()), 'fit_path': str(folder/'fit.json')})
            if seeded:
                save_bundle(seed_group,selected,self.a.seeds,seed_output,
                            actuals(self.values,selected),self.nodes,self.levels)
            atomic_npz(group_cache, ids=selected, prediction=output[positions])
            # Calibration shares the frozen 2021 fit with Test, so retain it
            # until Test predictions have been saved. OOF/selection need only
            # their numeric caches after this point; no fitted objects are reused.
            if split in {'oof','selection','test'}:
                retired, size = retire_model_blobs(
                    self.out/'models'/name/f'candidate_{cidx}'/str(fit_end.date()),
                    group_cache, selected,seed_evidence=seed_group if seeded else None,
                    expected_seeds=self.a.seeds if seeded else None)
                if retired:
                    print(f'Retired {retired} model blobs ({size/2**30:.2f} GiB); predictions retained',flush=True)
        atomic_npz(path, ids=ids, prediction=output)
        self.summarize_seed_split(name,cidx,split,ids)
        # Complete origin-level provenance even when all chunks were resumed.
        fit_ends = np.empty(len(ids), dtype='datetime64[D]')
        for positions, end in groups:
            fit_ends[positions] = np.datetime64(end.date())
        write_json(path.with_suffix('.json'), {'split': split, 'candidate': candidate,
            'origins': [{'first_target': str(self.dates[i].date()),
                         'cutoff_date': str((self.dates[i]-pd.Timedelta(days=1)).date()),
                         'last_target': str(self.dates[i+HORIZON-1].date()),
                         'fit_end': str(pd.Timestamp(end).date())} for i, end in zip(ids, fit_ends)],
            'level_fits_this_invocation': audits})
        return output

    def require(self, path):
        if not path.exists():
            raise FileNotFoundError(f'Missing prerequisite {path}; run the preceding stage')
        return path

    def oof(self):
        for name in self.a.models:
            for cidx in range(len(self.grids[name])):
                self.base(name, cidx, 'oof')
                self.base(name, cidx, 'selection')

    def select(self):
        ids, val_ids = self.ids('oof'), self.ids('selection')
        mean, scale = scaler(self.values, self.dates, '2020-12-31')
        train_x, val_x = self.xfeatures(ids, mean, scale), self.xfeatures(val_ids, mean, scale)
        y, vy = actuals(self.values, ids), actuals(self.values, val_ids)
        for name in self.a.models:
            dest = self.out/'selection'/name/'selection.json'
            if dest.exists():
                continue
            candidates = []
            for cidx in range(len(self.grids[name])):
                path = self.require(self.out/'base'/name/f'candidate_{cidx}'/'selection.npz')
                with np.load(path) as z:
                    score = wape(vy[:, :, self.bottom], z['prediction'][:, :, self.bottom])
                candidates.append({'candidate_index': cidx, 'validation_wape_pct': score})
            cidx = min(candidates, key=lambda row: row['validation_wape_pct'])['candidate_index']
            with np.load(self.require(self.out/'base'/name/f'candidate_{cidx}'/'oof.npz')) as z:
                bp = z['prediction']
            with np.load(self.out/'base'/name/f'candidate_{cidx}'/'selection.npz') as z:
                vb = z['prediction']
            chosen = {}
            for info in INFOS:
                records = [{'alpha': None, 'strength': 0., 'validation_wape_pct': wape(vy[:, :, self.bottom], vb[:, :, self.bottom])}]
                for head in fit_heads(train_x[info], (y-bp)/scale, self.a.alphas):
                    for strength in self.a.strengths:
                        if strength == 0:
                            continue
                        pred = apply_head(vb, head, val_x[info], scale, strength)
                        records.append({'alpha': head.alpha, 'strength': strength,
                            'validation_wape_pct': wape(vy[:, :, self.bottom], pred[:, :, self.bottom])})
                best = min(records, key=lambda row: row['validation_wape_pct'])
                chosen[info] = {'selected': best, 'grid': records}
            write_json(dest, {'candidate_index': cidx, 'base_grid': candidates, 'information': chosen,
                'selection_targets': ['2021-01-01', '2021-12-31'], 'head_fit_targets_end': '2020-12-31',
                'tie_rule': 'first candidate; gamma=0 first; strictly smaller validation WAPE only'})

    def final(self):
        ids = np.concatenate([self.ids('oof'), self.ids('selection')])
        mean, scale = scaler(self.values, self.dates, '2021-12-31')
        xs = self.xfeatures(ids, mean, scale)
        for name in self.a.models:
            record = json.loads(self.require(self.out/'selection'/name/'selection.json').read_text())
            cidx = record['candidate_index']
            # This also fits the final base through 2021, but only forecasts 2022.
            self.base(name, cidx, 'calibration')
            folder = self.out/'heads'/name
            if (folder/'complete.json').exists():
                continue
            bases = []
            for split in ('oof', 'selection'):
                with np.load(self.out/'base'/name/f'candidate_{cidx}'/f'{split}.npz') as z:
                    bases.append(z['prediction'])
            target = (actuals(self.values, ids)-np.concatenate(bases))/scale
            for info in INFOS:
                choice = record['information'][info]['selected']
                head = None if choice['strength'] == 0 else next(fit_heads(xs[info], target, [choice['alpha']]))
                atomic_dump({'head': head, 'strength': choice['strength'], 'mean': mean, 'scale': scale,
                    'fit_targets_end': '2021-12-31', 'candidate_index': cidx}, folder/f'{info}.joblib')
            write_json(folder/'complete.json', {'head_oof_years': [2018, 2021], 'final_base_fit_end': '2021-12-31'})

    def raw(self, name, split):
        record = json.loads(self.require(self.out/'selection'/name/'selection.json').read_text())
        cidx, ids = record['candidate_index'], self.ids(split)
        if split == 'test':
            # Never fit during evaluation: final/calibration must already exist.
            self.require(self.out/'heads'/name/'complete.json')
            for level in ('europe', 'region', 'state', 'airport'):
                self.require(self.out/'models'/name/f'candidate_{cidx}'/'2021-12-31'/level/'fit.json')
        base = self.base(name, cidx, split)
        result = {'base': base}
        for info in INFOS:
            head = joblib.load(self.require(self.out/'heads'/name/f'{info}.joblib'))
            xs = self.xfeatures(ids, head['mean'], head['scale'])
            result[info] = apply_head(base, head['head'], xs[info], head['scale'], head['strength'])
        return result

    def calibrate(self):
        ids = self.ids('calibration')
        y = actuals(self.values, ids)
        s = self.s
        selector = np.eye(len(self.nodes))[self.bottom]
        for name in self.a.models:
            dest = self.out/'reconciliation'/name
            if (dest/'complete.json').exists():
                continue
            matrices, audits = {}, {}
            for info, pred in self.raw(name, 'calibration').items():
                errors = (y-pred)[:, 0, :]
                w, diagonal, audit = shrink_covariance(errors)
                ps = {'Bottom-Up': s@selector, 'OLS': mint_projection(s, np.eye(len(s))),
                      'WLS': mint_projection(s, diagonal), 'MinT-S': mint_projection(s, w)}
                for method, projection in ps.items():
                    if not np.allclose(projection@s, s, atol=1e-6, rtol=1e-8):
                        raise ValueError('Invalid reconciliation projection')
                    matrices[f'{info}__{method}'] = projection
                matrices[f'{info}__W'] = w
                audits[info] = audit
            atomic_npz(dest/'projections.npz', **matrices)
            write_json(dest/'complete.json', {'fit_targets': ['2022-01-01', '2022-12-31'],
                'first_target_dates': [str(self.dates[i].date()) for i in ids],
                'covariance_lead': 1, 'common_projection_for_leads': [1, 28],
                'no_method_selection': True, 'diagnostics': audits})

    def evaluate(self):
        ids = self.ids('test')
        y = actuals(self.values, ids)
        rows, gains, selections = [], [], []
        # Airport size thresholds use only 2016-2021 observed counts.
        train_mask = (self.dates >= TRAIN_START) & (self.dates <= pd.Timestamp('2021-12-31'))
        size = self.values[train_mask][:, self.bottom].mean(0)
        thresholds = np.quantile(size, [1/3, 2/3])
        classes = np.digitize(size, thresholds, right=True)
        for name in self.a.models:
            self.require(self.out/'reconciliation'/name/'complete.json')
            with np.load(self.out/'reconciliation'/name/'projections.npz') as z:
                projections = {key: z[key] for key in z.files}
            raw = self.raw(name, 'test')
            predictions = {}
            for info, p in raw.items():
                predictions[(info, 'Unreconciled')] = p
                for method in ('Bottom-Up', 'OLS', 'WLS', 'MinT-S'):
                    reconciled = p@projections[f'{info}__{method}'].T
                    if not np.allclose(reconciled, reconciled[:, :, self.bottom]@self.s.T, atol=1e-5, rtol=1e-7):
                        raise ValueError('Test predictions not coherent')
                    predictions[(info, method)] = reconciled
            dest = self.out/'test'/name
            atomic_npz(dest/'forecasts.npz', ids=ids, actual=y,
                       **{f'{info}__{method}': p for (info, method), p in predictions.items()})
            if name not in SEASONAL and name not in STATISTICAL:
                cidx=json.loads((self.out/'selection'/name/'selection.json').read_text())['candidate_index']
                bundle=self.out/'base'/name/f'candidate_{cidx}'/'test_by_seed.npz'
                validate_bundle(bundle,ids,self.a.seeds)
                reconciliation_metrics(bundle,projections,dest)
            for (info, method), pred in predictions.items():
                for level in ('europe', 'region', 'state', 'airport'):
                    nodes = np.flatnonzero(self.levels == level)
                    groups = [('all', np.arange(len(ids)), np.arange(HORIZON))]
                    for year in np.unique(self.dates[ids].year):
                        groups.append((f'origin_year_{year}', np.flatnonzero(self.dates[ids].year == year), np.arange(HORIZON)))
                    for lo in range(0, HORIZON, 7):
                        groups.append((f'lead_{lo+1}_{lo+7}', np.arange(len(ids)), np.arange(lo, lo+7)))
                    for group, oi, hi in groups:
                        ix = np.ix_(oi, hi, nodes)
                        error = y[ix]-pred[ix]
                        rows.append({'model': name, 'information': info, 'method': method, 'level': level,
                            'group': group, 'wape_pct': wape(y[ix], pred[ix]), 'mae': float(np.abs(error).mean()),
                            'rmse': float(np.sqrt(np.mean(error**2))), 'negative_rate': float((pred[ix] < 0).mean())})
                for cls, label in enumerate(('small', 'medium', 'large')):
                    ni = self.bottom[classes == cls]
                    if len(ni):
                        rows.append({'model': name, 'information': info, 'method': method, 'level': 'airport',
                            'group': f'size_{label}', 'wape_pct': wape(y[:, :, ni], pred[:, :, ni])})
            for method in ('Unreconciled', 'Bottom-Up', 'OLS', 'WLS', 'MinT-S'):
                comparisons = [('history', info) for info in ('timing_only', 'gdp', 'esi', 'gdp_esi')]
                comparisons += [('timing_only', info) for info in ('gdp', 'esi', 'gdp_esi')]
                comparisons += [('gdp', 'gdp_esi')]
                for control_info, info in comparisons:
                    control = predictions[(control_info, method)][:, :, self.bottom]
                    pred = predictions[(info, method)][:, :, self.bottom]
                    gains.append({'model': name, 'control': control_info, 'information': info, 'method': method,
                        **block_gain(y[:, :, self.bottom], control, pred, self.a.bootstrap_reps,
                                     self.a.block_origins)})
            selection = json.loads((self.out/'selection'/name/'selection.json').read_text())
            for info, item in selection['information'].items():
                selections.append({'model': name, 'information': info,
                                   'candidate_index': selection['candidate_index'], **item['selected']})
        self.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(self.out/'metrics.csv', index=False)
        gains = pd.DataFrame(gains)
        if self.a.bootstrap_reps:
            from statsmodels.stats.multitest import multipletests
            gains['holm_p_all_reported_comparisons'] = multipletests(gains['bootstrap_p_two_sided'], method='holm')[1]
        gains.to_csv(self.out/'economic_gains.csv', index=False)
        pd.DataFrame(selections).to_csv(self.out/'selected_settings.csv', index=False)
        index = pd.DataFrame({'first_target_date': self.dates[ids],
            'cutoff_date': self.dates[ids]-pd.Timedelta(days=1),
            'last_target_date': self.dates[ids+HORIZON-1]})
        index.to_csv(self.out/'test_origins.csv', index=False)
        write_json(self.out/'completion.json', {'status': 'complete', 'models': self.a.models,
            'test_origins': len(ids), 'method_selection_on_test': False,
            'size_thresholds_train_only': thresholds.tolist(),
            'year_grouping': 'first target year; 2026 is partial; cross-year targets retained within Test',
            'bootstrap': 'conditional on frozen fitted pipeline; no refitting',
            'test_status': 'previously inspected holdout, leakage-corrected reanalysis'})

    def preflight(self):
        # Read/validate macro availability before launching expensive OOF fitting.
        report = {'status': 'ready', 'nodes': len(self.nodes), 'airports': len(self.bottom),
                  'models': self.a.models, 'device': self.device, 'splits': {}}
        for split in ('oof', 'selection', 'calibration', 'test'):
            ids = self.ids(split)
            if len(ids) < 3:
                raise ValueError(f'Too few origins: {split}')
            _, _, audit = self.macro(ids)
            report['splits'][split] = {'origins': len(ids), 'first_target': str(self.dates[ids[0]].date()),
                'last_target': str(self.dates[ids[-1]+HORIZON-1].date()),
                'stale_esi_origins': sum(row['esi']['prior_snapshot_after_withdrawal'] for row in audit)}
        # Instantiate each selected backend to detect missing model dependencies.
        for name in self.a.models:
            if name in CLASSICAL:
                if name in {'xgboost', 'lightgbm'}:
                    __import__(name)
                configure(self.a.legacy_root)
            elif name in STATISTICAL:
                import statsmodels.tsa.statespace.sarimax  # noqa: F401
                if name == 'sarima_auto_weekly':
                    import pmdarima  # noqa: F401
            elif name not in SEASONAL:
                for candidate in self.grids[name]:
                    if name == 'olinear':
                        if self.factory is None:
                            self.factory = configure(self.a.legacy_root)
                        from src.models.OLinear import OLinear  # noqa: F401
                        if {'q_input_path', 'q_output_path'} & set(candidate.get('params', {})):
                            raise ValueError('OLinear bases must be generated from each fold')
                    else:
                        self.builder(name, 1, self.a.seeds[0], candidate.get('params', {}))
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return report

    def run(self, stage):
        report = self.preflight()
        if stage == 'preflight':
            return
        self.out.mkdir(parents=True, exist_ok=True)
        import fcntl
        with (self.out/'.run.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Another run is writing to this output directory') from exc
            self.run_locked(stage, report)

    def run_locked(self, stage, report):
        signature = self.signature()
        path = self.out/'protocol.json'
        if path.exists():
            if json.loads(path.read_text()) != signature:
                raise ValueError('Protocol/code/data/environment changed. Use a NEW output directory.')
        elif any(p.name != '.run.lock' for p in self.out.iterdir()):
            raise ValueError('Output directory is nonempty without this protocol; choose a new directory')
        else:
            write_json(path, signature)
        atomic_npz(self.out/'hierarchy.npz', nodes=self.nodes, levels=self.levels,
                   summing_matrix=self.s, bottom_indices=self.bottom, dates=self.dates.values)
        write_json(self.out/'preflight.json', report)
        for split in ('oof', 'selection', 'calibration', 'test'):
            write_json(self.out/'information_audit'/f'{split}.json', self.macro(self.ids(split))[2])
        stages = ('oof', 'select', 'final', 'calibrate', 'evaluate') if stage == 'all' else (stage,)
        for step in stages:
            print(f'\nStage: {step}', flush=True)
            getattr(self, step)()
        print(f'Finished {stage}: {self.out}', flush=True)


def block_gain(actual, control, prediction, reps, length, seed=20261104):
    """Paired circular moving blocks; all nodes and leads stay together."""
    denominator = np.abs(actual).sum(axis=(1, 2))
    difference = (np.abs(actual-control)-np.abs(actual-prediction)).sum(axis=(1, 2))
    result = {'gain_wape_pp': float(100*difference.sum()/denominator.sum())}
    if not reps:
        return result
    n = len(actual)
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for b in range(reps):
        starts = rng.integers(0, n, int(np.ceil(n/length)))
        ids = ((starts[:, None]+np.arange(length)) % n).reshape(-1)[:n]
        draws[b] = 100*difference[ids].sum()/denominator[ids].sum()
    lo, hi = np.quantile(draws, [.025, .975])
    # Null-centered bootstrap distribution for H0: gain=0, not tail counts
    # of an uncentered bootstrap distribution around its fitted effect.
    p = (1+np.sum(np.abs(draws-result['gain_wape_pp']) >= abs(result['gain_wape_pp'])))/(reps+1)
    return {**result, 'ci_low_pp': float(lo), 'ci_high_pp': float(hi),
            'bootstrap_p_two_sided': float(p), 'block_origins': length, 'replications': reps}
