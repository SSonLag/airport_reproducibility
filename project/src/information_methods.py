"""Additional information-injection methods on the frozen prospective protocol.

Original experiment sources and artifacts are read-only. Ridge is imported as
the reference. Each additional family gets its own selection, W/P and Test files.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.module.common import source, write_json, wape
from src.module.economic_overlay import apply_head
from src.prospective_experiment import (
    Experiment, INFOS, LENGTH, HORIZON, SEASONAL, STATISTICAL, CLASSICAL,
    scaler, training_ids, origins, arrays, actuals, temporal_basis,
    atomic_npz, atomic_dump,
)

NEURAL = {'linear', 'nlinear', 'dlinear', 'olinear', 'timemixer', 'lstm', 'autoformer', 'resnet18', 'resnet50'}
DIRECT_GRID = [{'learning_rate': lr, 'weight_decay': wd}
               for lr in (3e-5, 1e-4, 3e-4, 1e-3, 3e-3) for wd in (0., 1e-4)]


def read_json(path):
    return json.loads(Path(path).read_text())


class NodeHead:
    """Independent nodes, 28-output L1 or tree regression; same X as Ridge."""
    def __init__(self, mean, scale, estimators, audit):
        self.mean, self.scale, self.estimators, self.audit = mean, scale, estimators, audit

    def predict(self, x):
        x = (np.asarray(x)-self.mean)/self.scale
        p = np.stack([model.predict(x[:, j]) for j, model in enumerate(self.estimators)], axis=2)
        if not np.isfinite(p).all():
            raise ValueError('Non-finite residual prediction')
        return p


def fit_node_head(x, target, family, config, workers=1):
    x, target = np.asarray(x, dtype=float), np.asarray(target, dtype=float)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1.
    z = (x-mean)/scale
    estimators, diagnostics = [], []
    for j in range(x.shape[1]):
        if family == 'lasso':
            from sklearn.linear_model import Lasso
            from sklearn.exceptions import ConvergenceWarning
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model = Lasso(alpha=config['alpha'], max_iter=100000, tol=1e-10,
                              selection='cyclic').fit(z[:, j], target[:, :, j])
            # Lasso, not MultiTaskLasso: independent L1 penalty for each lead.
            coef = np.atleast_2d(model.coef_).T
            gradient = z[:, j].T@(model.predict(z[:, j])-target[:, :, j])/len(x)
            active = np.abs(coef) > 1e-9
            violation = np.maximum(np.abs(gradient)-config['alpha'], 0.)
            violation[active] = np.abs(gradient[active]+config['alpha']*np.sign(coef[active]))
            kkt = float(violation.max())
            fallback = False
            if kkt > 1e-7:
                # Same objective, alternative numerical solver on past data.
                from src.module.numerical import fit_lasso_grid
                for lead in range(target.shape[1]):
                    fitted = fit_lasso_grid(z[:, j], target[:, lead, j], [config['alpha']])[0]
                    model.coef_[lead] = fitted.coef_
                    model.intercept_[lead] = fitted.intercept_
                coef = np.atleast_2d(model.coef_).T
                gradient = z[:, j].T@(model.predict(z[:, j])-target[:, :, j])/len(x)
                active = np.abs(coef) > 1e-9
                violation = np.maximum(np.abs(gradient)-config['alpha'], 0.)
                violation[active] = np.abs(gradient[active]+config['alpha']*np.sign(coef[active]))
                kkt, fallback = float(violation.max()), True
            if not np.isfinite(coef).all() or kkt > 1e-7:
                raise RuntimeError(f'Lasso KKT failure node={j}, residual={kkt}')
            diagnostics.append({'node_index': j, 'max_kkt': kkt,
                'coordinate_solver_warnings': len(caught), 'gram_solver_retry': fallback})
        elif family == 'extra_trees':
            from sklearn.ensemble import ExtraTreesRegressor
            model = ExtraTreesRegressor(**config, n_jobs=workers, random_state=20261104)
            model.fit(z[:, j], target[:, :, j])
        else:
            raise ValueError(family)
        estimators.append(model)
    return NodeHead(mean, scale, estimators, {'family': family, 'config': config, 'nodes': diagnostics})


class JointCovariateModel(nn.Module):
    """Direct covariate input, optimized jointly against traffic, not OOF errors.

    A shared per-node projection of [backbone's 28 forecasts, origin context]
    produces 28 traffic predictions. ALL backbone weights are trainable.
    """
    def __init__(self, backbone, context_size):
        super().__init__()
        self.backbone = backbone
        self.fusion = nn.Linear(HORIZON+context_size, HORIZON)
        with torch.no_grad():
            self.fusion.weight.zero_()
            self.fusion.weight[:, :HORIZON].copy_(torch.eye(HORIZON))
            self.fusion.bias.zero_()

    def combine(self, forecast, context):
        x = torch.cat([forecast.transpose(1, 2), context], dim=-1)
        return self.fusion(x).transpose(1, 2)


class AdditionalExperiment(Experiment):
    def __init__(self, args, parent, family):
        super().__init__(args)
        self.parent = Path(parent)
        self.family = family
        self.parent_protocol = read_json(self.parent/'protocol.json')
        self.grids = {name: self.parent_protocol['grid'][name] for name in args.models}
        if family == 'direct':
            self.configs = DIRECT_GRID[:args.direct_budget]
        elif family == 'lasso':
            self.configs = [{'alpha': alpha} for alpha in args.lasso_alphas]
        else:
            self.configs = [{'n_estimators': args.trees, 'max_depth': depth, 'min_samples_leaf': 5}
                            for depth in (3, 6, None)]

    def source_selection(self, name):
        return read_json(self.require(self.parent/'selection'/name/'selection.json'))

    def base(self, name, cidx, split):
        path = self.require(self.parent/'base'/name/f'candidate_{cidx}'/f'{split}.npz')
        with np.load(path) as z:
            ids, pred = z['ids'], z['prediction']
        if not np.array_equal(ids, self.ids(split)) or pred.shape != (len(ids), HORIZON, len(self.nodes)):
            raise ValueError(f'Source origin/shape mismatch: {path}')
        if not np.isfinite(pred).all():
            raise ValueError('Invalid source predictions')
        return pred

    def signature(self):
        value = super().signature()
        value['additional_family'] = self.family
        value['configs'] = self.configs
        value['additional_sources'] = [source(Path(__file__)),
            source(Path(__file__).parents[1]/'scripts/run_information_methods.py')]
        files = [self.parent/'protocol.json', self.parent/'completion.json']
        for name in self.a.models:
            files.append(self.parent/'selection'/name/'selection.json')
            cidx = self.source_selection(name)['candidate_index']
            files.extend(self.parent/'base'/name/f'candidate_{cidx}'/f'{split}.npz'
                         for split in ('oof', 'selection', 'calibration', 'test'))
        value['source_artifacts'] = [source(p) for p in files]
        value['fairness'] = {'same_raw_periods_origins_availability': True,
            'same_information_features': True, 'residual_uses_same_oof_as_ridge': True,
            'validation_candidates': len(self.configs) if self.family == 'direct' else
                1+len(self.configs)*sum(s > 0 for s in self.a.strengths),
            'equal_validation_count_not_equal_flops': True,
            'direct_target': 'observed traffic; jointly trained backbone and input fusion',
            'direct_context': 'same History feature vector and optional vintage macro as residual heads'}
        return value

    def oof(self):
        if self.family != 'direct':
            for name in self.a.models:
                cidx = self.source_selection(name)['candidate_index']
                for split in ('oof', 'selection', 'calibration', 'test'):
                    self.base(name, cidx, split)

    def select(self):
        ids, vi = self.ids('oof'), self.ids('selection')
        mean, scale = scaler(self.values, self.dates, '2020-12-31')
        tx, vx = self.xfeatures(ids, mean, scale), self.xfeatures(vi, mean, scale)
        y, vy = actuals(self.values, ids), actuals(self.values, vi)
        for name in self.a.models:
            dest = self.out/'selection'/name/'selection.json'
            if dest.exists():
                continue
            cidx = self.source_selection(name)['candidate_index']
            base = self.base(name, cidx, 'oof')
            vb = self.base(name, cidx, 'selection')
            chosen = {}
            for info in INFOS:
                records = [{'head_index': None, 'alpha': None, 'strength': 0.,
                            'validation_wape_pct': wape(vy[:, :, self.bottom], vb[:, :, self.bottom])}]
                for idx, config in enumerate(self.configs):
                    print(f'{self.family} select {name}/{info} config={idx}', flush=True)
                    folder = self.out/'selection_fits'/name/info/f'config_{idx}'
                    fit_path = folder/'head.joblib'
                    if fit_path.exists():
                        head = joblib.load(fit_path)
                    else:
                        head = fit_node_head(tx[info], (y-base)/scale, self.family, config, self.a.workers)
                        atomic_dump(head, fit_path)
                    hp = head.predict(vx[info])*scale
                    for strength in self.a.strengths:
                        if strength == 0:
                            continue
                        pred = vb+strength*hp
                        records.append({'head_index': idx, 'alpha': config.get('alpha'), 'strength': strength,
                            'validation_wape_pct': wape(vy[:, :, self.bottom], pred[:, :, self.bottom])})
                chosen[info] = {'selected': min(records, key=lambda r: r['validation_wape_pct']), 'grid': records}
            write_json(dest, {'candidate_index': cidx, 'family': self.family, 'configs': self.configs,
                'selection_targets': ['2021-01-01', '2021-12-31'],
                'head_fit_targets_end': '2020-12-31', 'information': chosen})

    def final(self):
        ids = np.concatenate([self.ids('oof'), self.ids('selection')])
        mean, scale = scaler(self.values, self.dates, '2021-12-31')
        xs = self.xfeatures(ids, mean, scale)
        for name in self.a.models:
            record = read_json(self.require(self.out/'selection'/name/'selection.json'))
            cidx = record['candidate_index']
            target = (actuals(self.values, ids)-np.concatenate([
                self.base(name, cidx, split) for split in ('oof', 'selection')]))/scale
            folder = self.out/'heads'/name
            if (folder/'complete.json').exists():
                continue
            for info in INFOS:
                choice = record['information'][info]['selected']
                head = None if choice['strength'] == 0 else fit_node_head(
                    xs[info], target, self.family, self.configs[choice['head_index']], self.a.workers)
                atomic_dump({'head': head, 'strength': choice['strength'], 'mean': mean, 'scale': scale,
                    'fit_targets_end': '2021-12-31'}, folder/f'{info}.joblib')
            write_json(folder/'complete.json', {'family': self.family, 'head_oof_years': [2018, 2021]})

    def raw(self, name, split):
        self.require(self.out/'heads'/name/'complete.json')
        cidx = read_json(self.require(self.out/'selection'/name/'selection.json'))['candidate_index']
        base = self.base(name, cidx, split)
        result = {'base': base}
        for info in INFOS:
            h = joblib.load(self.require(self.out/'heads'/name/f'{info}.joblib'))
            x = self.xfeatures(self.ids(split), h['mean'], h['scale'])[info]
            result[info] = apply_head(base, h['head'], x, h['scale'], h['strength'])
        return result


class DirectExperiment(AdditionalExperiment):
    def fold_params(self, name, candidate, values, end, folder, phase):
        params = dict(candidate.get('params', {}))
        if name == 'olinear':
            if {'q_input_path', 'q_output_path'} & set(params):
                raise ValueError('Direct OLinear requires fold-local Q')
            past = values[(self.dates >= '2016-01-01') & (self.dates <= end)]
            for kind, width in [('input', LENGTH), ('output', HORIZON)]:
                path = folder/f'basis_{phase}'/f'q_{kind}.npy'
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.with_suffix('.tmp').open('wb') as stream:
                        np.save(stream, temporal_basis(past, width))
                    path.with_suffix('.tmp').replace(path)
                params[f'q_{kind}_path'] = str(path)
            write_json(folder/f'basis_{phase}'/'audit.json', {'fit_end': str(end.date())})
        return params

    def context_arrays(self, values, nodes, ids, mean, scale, info, context_stats=None):
        ar = arrays(values, self.dates, ids, mean, scale)
        # xfeatures operates on all nodes, then select the current hierarchy level.
        all_mean, all_scale = np.zeros(len(self.nodes)), np.ones(len(self.nodes))
        all_mean[nodes], all_scale[nodes] = mean, scale
        context = self.xfeatures(ids, all_mean, all_scale)[info][:, nodes]
        if context_stats is None:
            cm, cs = context.mean(0), context.std(0)
            cs[cs < 1e-10] = 1.
        else:
            cm, cs = context_stats
        ar['context'] = ((context-cm)/cs).astype('float32')
        return ar, (cm, cs)

    def joint_forward(self, model, ar, indices):
        forecast = Experiment.neural_forward(self, model.backbone, ar, indices)
        context = torch.as_tensor(ar['context'][indices], device=self.device)
        return model.combine(forecast, context)

    def infer_joint(self, model, ar):
        model.eval(); pieces = []
        with torch.inference_mode():
            for start in range(0, len(ar['X']), self.a.batch_size):
                ids = np.arange(start, min(start+self.a.batch_size, len(ar['X'])))
                pieces.append(self.joint_forward(model, ar, ids).cpu().numpy())
        return np.concatenate(pieces)

    def fit_direct_level(self, name, cidx, info, profile_index, nodes, end, folder):
        marker = folder/'fit.json'
        if marker.exists():
            record = read_json(marker)
            if record['info'] != info or record['fit_end'] != str(end.date()) or record['profile_index'] != profile_index:
                raise ValueError('Direct fit cache mismatch')
            return record
        folder.mkdir(parents=True, exist_ok=True)
        values = self.values[:, nodes]
        candidate = self.grids[name][cidx]
        if 'label_len' in candidate.get('params', {}) and candidate['params']['label_len'] != 182:
            raise ValueError('Direct runner currently uses the standard decoder label_len=182')
        profile = self.configs[profile_index]
        inner_end = end-pd.Timedelta(days=self.a.inner_days)
        ti = training_ids(self.dates, inner_end, self.a.train_stride)
        vi = origins(self.dates, inner_end+pd.Timedelta(days=1), end)
        mean, scale = scaler(values, self.dates, inner_end)
        train, stats = self.context_arrays(values, nodes, ti, mean, scale, info)
        val, _ = self.context_arrays(values, nodes, vi, mean, scale, info, stats)

        def train_epoch(net, data, optimizer, rng):
            net.train()
            order = rng.permutation(len(data['X']))
            for start in range(0, len(order), self.a.batch_size):
                ids = order[start:start+self.a.batch_size]
                optimizer.zero_grad(set_to_none=True)
                pred = self.joint_forward(net, data, ids)
                target = torch.as_tensor(data['Y'][ids], device=self.device)
                if pred.shape != target.shape:
                    raise ValueError('Direct forecast shape mismatch')
                loss = nn.functional.mse_loss(pred, target)
                if not torch.isfinite(loss):
                    raise RuntimeError('Direct training loss is not finite')
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); optimizer.step()

        def build(seed, phase, cutoff, context_size):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            params = self.fold_params(name, candidate, values, cutoff, folder, phase)
            backbone = Experiment.builder(self, name, len(nodes), seed, params)
            return JointCovariateModel(backbone, context_size).to(self.device)

        for seed in self.a.seeds:
            if (folder/f'seed_{seed}.json').exists() and (folder/f'seed_{seed}.pt').exists():
                continue
            net = build(seed, 'inner', inner_end, train['context'].shape[-1])
            optimizer = torch.optim.Adam(net.parameters(), lr=profile['learning_rate'], weight_decay=profile['weight_decay'])
            rng = np.random.default_rng(seed)
            best, epochs, wait, history = float('inf'), 0, 0, []
            for ep in range(1, self.a.epochs+1):
                train_epoch(net, train, optimizer, rng)
                score = wape(actuals(values, vi), self.infer_joint(net, val)*scale+mean)
                history.append({'epoch': ep, 'inner_wape_pct': score})
                print(f'direct {name}/{info} seed={seed} cutoff={end.date()} profile={profile_index} ep={ep} WAPE={score:.4f}', flush=True)
                if score < best-1e-6:
                    best, epochs, wait = score, ep, 0
                else:
                    wait += 1
                if wait >= self.a.patience:
                    break
            del net, optimizer
            fm, fs = scaler(values, self.dates, end)
            full_ids = training_ids(self.dates, end, self.a.train_stride)
            full, full_stats = self.context_arrays(values, nodes, full_ids, fm, fs, info)
            net = build(seed, 'full', end, full['context'].shape[-1])
            optimizer = torch.optim.Adam(net.parameters(), lr=profile['learning_rate'], weight_decay=profile['weight_decay'])
            rng = np.random.default_rng(seed)
            for _ in range(epochs):
                train_epoch(net, full, optimizer, rng)
            temp = folder/f'seed_{seed}.tmp'
            torch.save({key: value.detach().cpu() for key, value in net.state_dict().items()}, temp)
            temp.replace(folder/f'seed_{seed}.pt')
            write_json(folder/f'seed_{seed}.json', {'selected_epoch': epochs, 'history': history,
                'inner_train_end': str(inner_end.date()), 'fit_end': str(end.date()),
                'backbone_trainable': True, 'target': 'observed traffic, not residual'})
            del full, net, optimizer
        # Deterministic full-data normalization is identical for all seeds.
        mean, scale = scaler(values, self.dates, end)
        full_ids = training_ids(self.dates, end, self.a.train_stride)
        _, stats = self.context_arrays(values, nodes, full_ids, mean, scale, info)
        record = {'fit_end': str(end.date()), 'info': info, 'profile_index': profile_index,
            'profile': profile, 'candidate_index': cidx, 'mean': mean.tolist(), 'scale': scale.tolist(),
            'context_mean': stats[0].tolist(), 'context_scale': stats[1].tolist(),
            'max_supervised_target': str(self.dates[full_ids[-1]+HORIZON-1].date()),
            'target': 'observed traffic', 'backbone_trainable': True}
        write_json(marker, record)
        return record

    def predict_direct(self, name, cidx, info, profile, split):
        ids = self.ids(split)
        path = self.out/'direct_predictions'/name/info/f'profile_{profile}'/f'{split}.npz'
        if path.exists():
            with np.load(path) as z:
                if not np.array_equal(z['ids'], ids) or not np.isfinite(z['prediction']).all():
                    raise ValueError('Direct prediction cache mismatch')
                return z['prediction']
        end = pd.Timestamp('2020-12-31' if split == 'selection' else '2021-12-31')
        result = np.empty((len(ids), HORIZON, len(self.nodes)))
        for level in ('europe', 'region', 'state', 'airport'):
            nodes = np.flatnonzero(self.levels == level)
            values = self.values[:, nodes]
            folder = self.out/'direct_models'/name/info/f'profile_{profile}'/str(end.date())/level
            # predict_direct NEVER trains, including for calibration and Test.
            fit = read_json(self.require(folder/'fit.json'))
            if fit['fit_end'] != str(end.date()) or end >= self.dates[ids[0]]:
                raise ValueError('Direct checkpoint is not strictly in the past')
            mean, scale = np.array(fit['mean']), np.array(fit['scale'])
            ar, _ = self.context_arrays(values, nodes, ids, mean, scale, info,
                (np.array(fit['context_mean']), np.array(fit['context_scale'])))
            params = dict(self.grids[name][cidx].get('params', {}))
            if name == 'olinear':
                params.update(q_input_path=str(folder/'basis_full/q_input.npy'),
                              q_output_path=str(folder/'basis_full/q_output.npy'))
            seeds = []
            for seed in self.a.seeds:
                backbone = Experiment.builder(self, name, len(nodes), seed, params)
                net = JointCovariateModel(backbone, ar['context'].shape[-1]).to(self.device)
                net.load_state_dict(torch.load(folder/f'seed_{seed}.pt', map_location=self.device, weights_only=True))
                seeds.append(self.infer_joint(net, ar)*scale+mean)
                del net
            result[:, :, nodes] = np.mean(seeds, axis=0)
        atomic_npz(path, ids=ids, prediction=result)
        return result

    def fit_direct(self, name, cidx, info, profile, end):
        for level in ('europe', 'region', 'state', 'airport'):
            nodes = np.flatnonzero(self.levels == level)
            folder = self.out/'direct_models'/name/info/f'profile_{profile}'/str(end.date())/level
            self.fit_direct_level(name, cidx, info, profile, nodes, end, folder)

    def select(self):
        y = actuals(self.values, self.ids('selection'))
        for name in self.a.models:
            dest = self.out/'selection'/name/'selection.json'
            if dest.exists():
                continue
            cidx = self.source_selection(name)['candidate_index']
            info_records = {}
            for info in INFOS:
                rows = []
                for idx, config in enumerate(self.configs):
                    self.fit_direct(name, cidx, info, idx, pd.Timestamp('2020-12-31'))
                    pred = self.predict_direct(name, cidx, info, idx, 'selection')
                    rows.append({'profile_index': idx, 'alpha': None, 'strength': None, **config,
                                 'validation_wape_pct': wape(y[:, :, self.bottom], pred[:, :, self.bottom])})
                info_records[info] = {'selected': min(rows, key=lambda r: r['validation_wape_pct']), 'grid': rows}
            write_json(dest, {'candidate_index': cidx, 'family': 'direct', 'information': info_records,
                'selection_targets': ['2021-01-01', '2021-12-31'], 'model_fit_targets_end': '2020-12-31',
                'target': 'observed traffic; all backbone and fusion weights jointly trained'})

    def final(self):
        for name in self.a.models:
            record = read_json(self.require(self.out/'selection'/name/'selection.json'))
            for info in INFOS:
                idx = record['information'][info]['selected']['profile_index']
                self.fit_direct(name, record['candidate_index'], info, idx, pd.Timestamp('2021-12-31'))
            write_json(self.out/'direct_models'/name/'complete.json', {'final_fit_end': '2021-12-31'})

    def raw(self, name, split):
        self.require(self.out/'direct_models'/name/'complete.json')
        record = read_json(self.require(self.out/'selection'/name/'selection.json'))
        result = {info: self.predict_direct(name, record['candidate_index'], info,
                    record['information'][info]['selected']['profile_index'], split) for info in INFOS}
        # In this family baseline IS History+calendar direct input, not old Base.
        return {'base': result['history'], **result}

    def preflight(self):
        report = super().preflight()
        # Direct supervised training starts before the OOF period. Verify those
        # earlier macro vintages as well before launching neural fits.
        for end in (pd.Timestamp('2020-12-31'), pd.Timestamp('2021-12-31')):
            self.macro(training_ids(self.dates, end, self.a.train_stride))
            self.macro(training_ids(self.dates, end-pd.Timedelta(days=self.a.inner_days), self.a.train_stride))
        return report


def verify_parent(parent, selected):
    protocol, completion = read_json(parent/'protocol.json'), read_json(parent/'completion.json')
    if completion.get('status') != 'complete' or completion.get('method_selection_on_test') is not False:
        raise ValueError('Source must be a completed prospective run without Test method selection')
    if set(selected)-set(completion['models']):
        raise ValueError('Requested models are missing from the completed source experiment')
    for record in protocol['code']+protocol['macro']:
        if source(record['path'])['sha256'] != record['sha256']:
            raise ValueError(f'Source code/macro changed since source run: {record["path"]}')
    for name in selected:
        selection = read_json(parent/'selection'/name/'selection.json')
        if selection['selection_targets'] != ['2021-01-01', '2021-12-31']:
            raise ValueError('Source selection interval differs')
        calibration = read_json(parent/'reconciliation'/name/'complete.json')
        if calibration['fit_targets'] != ['2022-01-01', '2022-12-31']:
            raise ValueError('Source calibration interval differs')
    return protocol


def aggregate(parent, output, methods, models, direct_models):
    metrics, gains, selected = [], [], []
    for family, folder in [('ridge', parent)]+[(m, output/m) for m in methods]:
        complete = read_json(folder/'completion.json')
        expected = direct_models if family == 'direct' else models
        if complete.get('status') != 'complete' or set(expected)-set(complete['models']):
            raise ValueError(f'Incomplete family: {family}')
        for filename, target in [('metrics.csv', metrics), ('economic_gains.csv', gains),
                                 ('selected_settings.csv', selected)]:
            frame = pd.read_csv(folder/filename)
            frame = frame[frame.model.isin(expected)].copy()
            frame.insert(0, 'injection', family)
            target.append(frame)
    pd.concat(metrics, ignore_index=True).to_csv(output/'comparison_metrics.csv', index=False)
    pd.concat(selected, ignore_index=True).to_csv(output/'comparison_settings.csv', index=False)
    g = pd.concat(gains, ignore_index=True)
    if 'bootstrap_p_two_sided' in g and g.bootstrap_p_two_sided.notna().all():
        from statsmodels.stats.multitest import multipletests
        g['holm_p_joint_reported_family'] = multipletests(g.bootstrap_p_two_sided, method='holm')[1]
    g.to_csv(output/'comparison_effects.csv', index=False)
    effects = g[(g.control == 'history') & (g.information == 'gdp_esi') &
                g.method.isin(['Unreconciled', 'MinT-S'])]
    effects.to_csv(output/'history_vs_economic.csv', index=False)
    write_json(output/'completion.json', {'status': 'complete', 'residual_models': models,
        'direct_models': direct_models, 'injections': ['ridge']+methods,
        'method_selection_on_test': False, 'test_status': 'previously inspected holdout; reanalysis',
        'primary_contrast': 'within each injection, Economic minus its own History control',
        'ridge_reference': str(parent), 'direct_base_alias': 'base = direct History control'})


def run_comparison(cli):
    parent, output = cli.source_dir.resolve(), cli.output_dir.resolve()
    if parent == output or output.is_relative_to(parent) or parent.is_relative_to(output):
        raise ValueError('Use a separate output directory, not the source or its parent/child')
    completed = read_json(parent/'completion.json')
    models = cli.models or completed['models']
    protocol = verify_parent(parent, models)
    direct_models = cli.direct_models if cli.direct_models is not None else [m for m in models if m in NEURAL]
    if len(set(direct_models)) != len(direct_models) or set(direct_models)-set(models) or set(direct_models)-NEURAL:
        raise ValueError('Direct models must be a unique neural subset of --models')
    if 'direct' in cli.methods and not direct_models:
        raise ValueError('No supported trainable neural model selected for direct input')
    if 'direct' not in cli.methods:
        direct_models = []
    original = protocol['settings']
    cases = []
    for family in cli.methods:
        settings = copy.deepcopy(original)
        for key in ('legacy_root', 'economic_dir', 'data_panel'):
            if settings.get(key) is not None:
                settings[key] = Path(settings[key])
        settings.update(output_dir=output/family, candidate_grid=None, stage=cli.stage,
            models=direct_models if family == 'direct' else models,
            device=cli.device, workers=cli.workers, lasso_alphas=cli.lasso_alphas,
            trees=cli.trees, direct_budget=cli.direct_budget)
        if cli.bootstrap_reps is not None:
            settings['bootstrap_reps'] = cli.bootstrap_reps
        if family == 'direct' and cli.direct_epochs is not None:
            settings['epochs'] = cli.direct_epochs
        args = SimpleNamespace(**settings)
        cls = DirectExperiment if family == 'direct' else AdditionalExperiment
        experiment = cls(args, parent, family)
        # Check actual raw panel identity, not only its period/shape.
        if Experiment.signature(experiment)['data_sha256'] != protocol['data_sha256']:
            raise ValueError('Source and additional experiments use different raw hierarchy data')
        cases.append(experiment)
    if cli.stage == 'preflight':
        for case in cases:
            case.preflight()
        print(json.dumps({'status': 'ready', 'source': str(parent), 'residual_models': models,
            'direct_models': direct_models if 'direct' in cli.methods else [],
            'methods': cli.methods, 'ridge_validation_candidates': 10,
            'residual_validation_candidates': 1+3*sum(s > 0 for s in original['strengths']),
            'direct_validation_candidates': cli.direct_budget,
            'direct_model': 'jointly trained backbone + per-node covariate input fusion',
            'nonlinear_model': 'nodewise native multioutput ExtraTreesRegressor',
            'source_untouched': True}, ensure_ascii=False, indent=2), flush=True)
        return
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another comparison is writing this output directory') from exc
        stamp = {'protocol': 'information_methods_v1', 'source': source(parent/'protocol.json'),
            'source_completion': source(parent/'completion.json'),
            'ridge_tables': [source(parent/name) for name in ('metrics.csv', 'economic_gains.csv', 'selected_settings.csv')],
            'arguments': json.loads(json.dumps({k: v for k, v in vars(cli).items() if k != 'stage'}, default=str)),
            'code': [source(Path(__file__)), source(Path(__file__).parents[1]/'scripts/run_information_methods.py')],
            'families': [case.signature() for case in cases]}
        marker = output/'protocol.json'
        if marker.exists():
            if read_json(marker) != stamp:
                raise ValueError('Comparison inputs/code/settings changed; choose a new output directory')
        elif any(p.name != '.run.lock' for p in output.iterdir()):
            raise ValueError('Nonempty output directory without this comparison protocol')
        else:
            write_json(marker, stamp)
        for case in cases:
            case.run(cli.stage)
        if cli.stage in ('all', 'evaluate'):
            aggregate(parent, output, cli.methods, models, direct_models)
        print(f'Comparison {cli.stage} finished: {output}', flush=True)
