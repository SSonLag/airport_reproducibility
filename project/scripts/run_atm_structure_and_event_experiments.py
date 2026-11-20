#!/usr/bin/env python3
"""Fixed-base hierarchy ablation and historical high-movement event analysis."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
from types import SimpleNamespace
import sys
import argparse
import json
import hashlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prospective_experiment import shrink_covariance, mint_projection
from src.module.common import configure, legacy

SRC = ROOT/'outputs/prospective_2026-11-04'
OUT = ROOT/'outputs/atm_structure_events_2026-11-06'
PLAN = ROOT/'docs/paper_ATM/atm_argument_and_experiment_protocol.md'
MODELS = ['seasonal_naive_364', 'dlinear', 'olinear', 'resnet18']
STRUCTURES = {'2_airport_europe': ['europe', 'airport'],
              '3_airport_state_europe': ['europe', 'state', 'airport'],
              '3_airport_region_europe': ['europe', 'region', 'airport'],
              '4_full': ['europe', 'region', 'state', 'airport']}
METHODS = ['Unreconciled', 'Bottom-Up', 'OLS', 'WLS', 'MinT-S']
LEADS = [('all', 0, 28), ('1-7', 0, 7), ('8-14', 7, 14),
         ('15-21', 14, 21), ('22-28', 21, 28)]
EVENT_ATOL = 1e-8


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def metrics(y, p):
    den = y.sum()
    return {'wape_pct': float(100*np.abs(y-p).sum()/den),
            'under_pct': float(100*np.maximum(y-p, 0).sum()/den),
            'over_pct': float(100*np.maximum(p-y, 0).sum()/den),
            'bias_pct': float(100*(p-y).sum()/den),
            'negative_pct': float(100*(p < 0).mean())}


def event_counts(y, p, threshold):
    actual, predicted = y > threshold+EVENT_ATOL, p > threshold+EVENT_ATOL
    return [int((actual & predicted).sum()), int((~actual & predicted).sum()),
            int((actual & ~predicted).sum()), int((~actual & ~predicted).sum())]


def event_metrics(counts):
    tp, fp, fn, tn = counts
    div = lambda a, b: float(a/b) if b else np.nan
    return dict(zip(['tp', 'fp', 'fn', 'tn'], counts)) | {
        'records': sum(counts), 'precision': div(tp, tp+fp), 'recall': div(tp, tp+fn),
        'f1': div(2*tp, 2*tp+fp+fn), 'false_positive_rate': div(fp, fp+tn),
        'actual_event_rate': div(tp+fn, sum(counts)),
        'predicted_event_rate': div(tp+fp, sum(counts))}


def bootstrap(y, p, q, block, seed=20261106, reps=4000):
    # Both predictions use identical resampled origins; all leads/airports stay together.
    n = len(y)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(reps, int(np.ceil(n/block))))
    ix = ((starts[:, :, None]+np.arange(block)) % n).reshape(reps, -1)[:, :n]
    ep = np.abs(y-p).sum(axis=(1, 2))
    eq = np.abs(y-q).sum(axis=(1, 2))
    den = y.sum(axis=(1, 2))
    draws = 100*(ep[ix].sum(1)-eq[ix].sum(1))/den[ix].sum(1)
    return {'delta_wape_pp': float(100*(ep.sum()-eq.sum())/den.sum()),
            'ci_low_pp': float(np.quantile(draws, .025)),
            'ci_high_pp': float(np.quantile(draws, .975)),
            'block_origins': block, 'replicates': reps, 'seed': seed}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, default=SRC,
                   help='Leakage-corrected prospective outputs, never retrospective outputs')
    p.add_argument('--output-dir', type=Path, default=OUT)
    p.add_argument('--models', nargs='+', default=MODELS,
                   help='Model names, remaining, all, or available (completed models in source-dir)')
    p.add_argument('--legacy-root', type=Path,
                   default=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    p.add_argument('--data-panel', type=Path,
                   help='Same portable raw hierarchy NPZ used by the prospective run')
    a = p.parse_args()
    from src.module import MODELS as registry
    if a.models == ['remaining']:
        a.models = [m for m in registry if m not in MODELS]
    elif a.models == ['all']:
        a.models = list(registry)
    elif a.models == ['available']:
        a.models = [m for m in registry if (a.source_dir/'test'/m/'forecasts.npz').is_file()]
    if not a.models or len(a.models) != len(set(a.models)) or set(a.models)-set(registry):
        p.error('Require unique known model names, with at least one completed model')
    if a.output_dir.resolve() == a.source_dir.resolve():
        p.error('Source and output directories must differ')
    return a


def main():
    global SRC, OUT, MODELS
    args = parse_args()
    SRC, OUT, MODELS = args.source_dir.resolve(), args.output_dir.resolve(), args.models
    # Resolve the selected candidate rather than assuming candidate_0.
    candidate = {}
    for model in MODELS:
        selection = SRC/'selection'/model/'selection.json'
        record = json.loads(selection.read_text())
        candidate[model] = f"candidate_{record['candidate_index']}"
        for path in [SRC/f'base/{model}/{candidate[model]}/calibration.npz',
                     SRC/f'test/{model}/forecasts.npz',
                     SRC/f'reconciliation/{model}/projections.npz']:
            if not path.is_file():
                raise FileNotFoundError(f'Missing corrected outputs: {path}; run prospective stages first')
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = {'started_utc': datetime.now(timezone.utc).isoformat(),
                'protocol_sha256': sha(PLAN), 'script_sha256': sha(__file__),
                'models': MODELS, 'structures': STRUCTURES,
                'source_dir': str(SRC), 'selected_candidates': candidate,
                'covariance_year': 2022, 'covariance_lead': 1,
                'matrix_fixed_on_test': True, 'method_selection_on_test': False,
                'event_equality_absolute_tolerance': EVENT_ATOL,
                'test_status': 'Previously inspected Test; exploratory follow-up',
                'bootstrap': {'reps': 4000, 'primary_block': 8, 'sensitivity_blocks': [4, 13]},
                'sources': []}
    if (SRC/'merge_manifest.json').exists():
        manifest['model_sources'] = json.loads((SRC/'merge_manifest.json').read_text())['model_sources']
    dump(OUT/'protocol_snapshot.json', manifest)
    (OUT/'protocol.md').write_text(PLAN.read_text())
    if args.data_panel:
        with np.load(args.data_panel) as panel:
            values, dates = panel['values'].astype(float), pd.DatetimeIndex(panel['dates'])
            raw_s, raw_airports = panel['summing_matrix'], panel['nodes'][panel['bottom_indices']]
    else:
        configure(args.legacy_root)
        sup = legacy('supplement')
        h = sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
            reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,
            hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
        values = np.asarray(h['all_values'], float)
        dates = pd.DatetimeIndex(h['dates'])
        raw_s, raw_airports = h['summing_matrix'], np.asarray(h['level_nodes']['airport'])
    hz = np.load(SRC/'hierarchy.npz')
    levels, nodes, bottom, sfull = (hz[k] for k in ['levels', 'nodes', 'bottom_indices', 'summing_matrix'])
    assert np.array_equal(sfull, raw_s)
    assert np.array_equal(dates.to_numpy().astype('datetime64[D]'), hz['dates'].astype('datetime64[D]'))
    assert np.array_equal(nodes[bottom], raw_airports)
    ref = values[(dates >= '2018-01-01') & (dates <= '2019-12-31')][:, bottom]
    thresholds = {q: np.quantile(ref, q, axis=0) for q in [.8, .9, .95]}
    pd.DataFrame({'airport': nodes[bottom], **{f'p{int(q*100)}': v for q,v in thresholds.items()}}).to_csv(OUT/'event_thresholds.csv', index=False)
    tracked = [SRC/'hierarchy.npz', PLAN, Path(__file__)]
    if (SRC/'merge_manifest.json').exists():
        tracked.append(SRC/'merge_manifest.json')
    if args.data_panel:
        tracked.append(args.data_panel.resolve())
    parent_protocol = json.loads((SRC/'protocol.json').read_text())
    data_hash = hashlib.sha256(values.tobytes()+dates.values.tobytes()+sfull.tobytes()+
                               nodes.tobytes()+levels.tobytes()).hexdigest()
    assert data_hash == parent_protocol['data_sha256']
    manifest['raw_panel_sha256'] = data_hash
    tracked.extend([SRC/'protocol.json', SRC/'metrics.csv'])
    tracked += [SRC/f'{section}/{model}/{file}' for model in MODELS for section,file in
                [('base',f'{candidate[model]}/calibration.npz'), ('base',f'{candidate[model]}/calibration.json'),
                 ('selection','selection.json'),
                 ('test','forecasts.npz'), ('reconciliation','projections.npz'),
                 ('reconciliation','complete.json')]]
    before = {str(p): sha(p) for p in tracked}
    level_rows, node_rows, event_rows, airport_events, condition_rows, ci_rows, audits = [],[],[],[],[],[],[]
    max_replay = 0.
    for model in MODELS:
        print(f'{model}: calibration and hierarchy comparisons', flush=True)
        cz = np.load(SRC/f'base/{model}/{candidate[model]}/calibration.npz')
        ci, cp = cz['ids'], cz['prediction']
        cy = np.stack([values[i:i+28] for i in ci])
        assert len(ci) == 48 and cp.shape == cy.shape
        assert (dates[ci].year == 2022).all() and (dates[ci+27].year == 2022).all()
        tz = np.load(SRC/f'test/{model}/forecasts.npz')
        y, base, ids = tz['actual'], tz['base__Unreconciled'], tz['ids']
        assert np.allclose(y, np.stack([values[i:i+28] for i in ids]), atol=.05, rtol=1e-6)
        assert dates[ci+27].max() < dates[ids].min()
        oldp = np.load(SRC/f'reconciliation/{model}/projections.npz')
        common = {}
        for structure, include in STRUCTURES.items():
            ix = np.flatnonzero(np.isin(levels, include))
            s = sfull[ix]
            sb = np.flatnonzero(levels[ix] == 'airport')
            assert np.array_equal(nodes[ix][sb], nodes[bottom])
            w, diag, audit = shrink_covariance((cy-cp)[:,0,ix])
            selector = np.eye(len(ix))[sb]
            ps = {'Bottom-Up': s@selector, 'OLS': mint_projection(s, np.eye(len(ix))),
                  'WLS': mint_projection(s, diag), 'MinT-S': mint_projection(s, w)}
            yy, bb = y[:,:,ix], base[:,:,ix]
            preds = {'Unreconciled': bb, **{m: bb@p.T for m,p in ps.items()}}
            projection_error = max(float(np.abs(p@s-s).max()) for p in ps.values())
            assert projection_error < 1e-6
            assert np.array_equal(preds['Bottom-Up'][:,:,sb], base[:,:,bottom])
            coherence_error = max(float(np.abs(p-p[:,:,sb]@s.T).max())
                                  for m,p in preds.items() if m != 'Unreconciled')
            assert coherence_error < 1e-5
            if structure == '4_full':
                for m,p in ps.items():
                    assert np.allclose(p, oldp[f'base__{m}'], atol=1e-9, rtol=1e-9)
                    diff = float(np.abs(preds[m]-tz[f'base__{m}']).max())
                    max_replay = max(max_replay, diff)
                    assert diff < 1e-6
            dest = OUT/model/structure
            dest.mkdir(parents=True)
            np.savez_compressed(dest/'projections.npz', node_indices=ix, W=w, **ps)
            np.savez_compressed(dest/'forecasts.npz', ids=ids, node_indices=ix, **preds)
            # Bias vector is not needed in the readable scalar audit.
            scalar_audit = {k:v for k,v in audit.items() if np.isscalar(v)}
            audits.append({'model':model, 'structure':structure, 'nodes':len(ix),
                           'projection_error':projection_error, 'coherence_error':coherence_error,
                           **scalar_audit})
            common[structure] = {m: {'airport':p[:,:,sb],
                'europe':p[:,:,np.flatnonzero(levels[ix]=='europe')]} for m,p in preds.items()}
            for method,p in preds.items():
                tags = {'model':model,'structure':structure,'method':method}
                for level in include:
                    li = np.flatnonzero(levels[ix] == level)
                    for lead,lo,hi in LEADS:
                        level_rows.append({**tags,'level':level,'lead':lead,
                                           **metrics(yy[:,lo:hi,li],p[:,lo:hi,li])})
                for j,node in enumerate(nodes[bottom]):
                    node_rows.append({**tags,'airport':node,
                                      **metrics(yy[:,:,sb[j]],p[:,:,sb[j]])})
                ya, pa = yy[:,:,sb], p[:,:,sb]
                for q,threshold in thresholds.items():
                    for lead,lo,hi in LEADS:
                        a, pred = ya[:,lo:hi], pa[:,lo:hi]
                        counts = event_counts(a,pred,threshold)
                        event_rows.append({**tags,'quantile':q,'lead':lead,**event_metrics(counts)})
                        high = a > threshold+EVENT_ATOL
                        for label, mask in [('high', high), ('other', ~high)]:
                            condition_rows.append({**tags,'quantile':q,'lead':lead,'condition':label,
                                'records':int(mask.sum()),**metrics(a[mask],pred[mask])})
                    for j,node in enumerate(nodes[bottom]):
                        airport_events.append({**tags,'quantile':q,'airport':node,
                            **event_metrics(event_counts(ya[:,:,j],pa[:,:,j],threshold[j]))})
        for level in ['airport','europe']:
            yl = y[:,:,np.flatnonzero(levels == level)]
            for contrast, first, second in [
                ('MinT-S_4_minus_2', common['4_full']['MinT-S'][level], common['2_airport_europe']['MinT-S'][level]),
                ('MinT-S_4_minus_base', common['4_full']['MinT-S'][level], common['4_full']['Unreconciled'][level])]:
                for block in [4,8,13]:
                    ci_rows.append({'model':model,'level':level,'contrast':contrast,
                                    **bootstrap(yl,first,second,block)})
        print(f'{model}: complete', flush=True)
    frames = {'level_metrics':level_rows, 'airport_metrics':node_rows,
              'event_metrics':event_rows, 'airport_event_metrics':airport_events,
              'condition_metrics':condition_rows,'bootstrap_intervals':ci_rows,
              'calibration_audit':audits}
    for name,rows in frames.items():
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    # Independent bookkeeping checks from the exported aggregates.
    ev = pd.DataFrame(event_rows)
    ae = pd.DataFrame(airport_events)
    for row in ev[ev.lead.eq('all')].itertuples():
        sub = ae[(ae.model==row.model)&(ae.structure==row.structure)&(ae.method==row.method)&(ae['quantile']==row.quantile)]
        assert len(sub) == 71
        for key in ['tp','fp','fn','tn','records']:
            assert sub[key].sum() == getattr(row,key)
        assert row.records == 166*28*71
        assert np.isclose(row.recall, row.tp/(row.tp+row.fn))
    lm = pd.DataFrame(level_rows)
    assert np.max(np.abs(lm.wape_pct-lm.under_pct-lm.over_pct)) < 1e-8
    # A coherent seasonal baseline must retain the same event labels after projection.
    sn = ev[ev.model.eq('seasonal_naive_364')]
    for _,sub in sn.groupby(['quantile','lead']):
        assert (sub[['tp','fp','fn','tn']].nunique()==1).all()
    old_metrics = pd.read_csv(SRC/'metrics.csv')
    for row in lm[(lm.structure=='4_full')&(lm.lead=='all')].itertuples():
        old = old_metrics[(old_metrics.model==row.model)&(old_metrics.information=='base')&
            (old_metrics.method==row.method)&(old_metrics.level==row.level)&(old_metrics.group=='all')]
        assert len(old)==1 and abs(old.iloc[0].wape_pct-row.wape_pct)<1e-8
    assert before == {p:sha(p) for p in before}
    assert sha(PLAN) == manifest['protocol_sha256']
    manifest['sources'] = [{'path':p,'sha256':v} for p,v in before.items()]
    manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['rows'] = {k:len(v) for k,v in frames.items()}
    dump(OUT/'manifest.json',manifest)
    dump(OUT/'verification.json',{'status':'passed','existing_4_level_max_prediction_difference':max_replay,
        'source_files_unchanged':len(before),'calibration_cases':len(audits),
        'checks':['2022 targets strictly precede Test','P S equals S','BU preserves airport forecasts',
                  'coherent outputs','4-level forecasts and WAPE match original',
                  'airport confusion counts reproduce pooled counts','WAPE equals under plus over',
                  'input hashes and protocol unchanged']})
    print(json.dumps({'status':'complete', 'output':str(OUT),'rows':manifest['rows']}),flush=True)


if __name__ == '__main__':
    main()
