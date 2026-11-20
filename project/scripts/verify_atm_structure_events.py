#!/usr/bin/env python3
"""Replay exported forecasts and independently verify event and hierarchy results."""
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/'outputs/atm_structure_events_2026-11-06'
S = ROOT/'outputs/prospective_2026-11-04'


def main():
    global P, S
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=P)
    args = parser.parse_args()
    P = args.output_dir.resolve()
    manifest = json.loads((P/'manifest.json').read_text())
    S = Path(manifest.get('source_dir', str(S)))
    for row in manifest['sources']:
        assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
    hz = np.load(S/'hierarchy.npz')
    table = pd.read_csv(P/'event_metrics.csv')
    level = pd.read_csv(P/'level_metrics.csv')
    thresholds = pd.read_csv(P/'event_thresholds.csv')
    count_cases = 0
    max_projection_difference = 0.
    for model in manifest['models']:
        old = np.load(S/f'test/{model}/forecasts.npz')
        for structure in manifest['structures']:
            z = np.load(P/model/structure/'forecasts.npz')
            proj = np.load(P/model/structure/'projections.npz')
            ix = z['node_indices']
            assert np.array_equal(ix,proj['node_indices'])
            assert np.array_equal(z['ids'], old['ids'])
            airport = hz['levels'][ix]=='airport'
            assert np.array_equal(hz['nodes'][ix][airport], thresholds.airport.to_numpy())
            y = old['actual'][:,:,ix]
            s = hz['summing_matrix'][ix]
            base = old['base__Unreconciled'][:,:,ix]
            assert np.array_equal(base,z['Unreconciled'])
            assert np.allclose(proj['OLS'],s@np.linalg.pinv(s),atol=1e-8,rtol=1e-8)
            for method in ['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']:
                pred = z[method]
                if method != 'Unreconciled':
                    diff = np.max(np.abs(base@proj[method].T-pred))
                    max_projection_difference = max(max_projection_difference,float(diff))
                    assert diff < 1e-8
                    assert np.allclose(pred,pred[:,:,airport]@s.T,atol=1e-5,rtol=1e-8)
                for lname in ['airport','europe']:
                    pick = hz['levels'][ix]==lname
                    wape = 100*np.sum(np.abs(y[:,:,pick]-pred[:,:,pick]))/np.sum(y[:,:,pick])
                    row = level[(level.model==model)&(level.structure==structure)&
                        (level.method==method)&(level.level==lname)&(level.lead=='all')].iloc[0]
                    assert abs(wape-row.wape_pct)<1e-8
                for q in [.8,.9,.95]:
                    c = thresholds[f'p{int(q*100)}'].to_numpy()
                    truth = (y[:,:,airport]-c)>1e-8
                    forecast = (pred[:,:,airport]-c)>1e-8
                    # Use a 2x2 histogram, separately from the producer's Boolean sums.
                    cm = np.bincount((truth.astype(int)*2+forecast).reshape(-1),minlength=4)
                    row = table[(table.model==model)&(table.structure==structure)&
                        (table.method==method)&(table['quantile']==q)&(table.lead=='all')].iloc[0]
                    assert np.array_equal(cm,[row.tn,row.fp,row.fn,row.tp])
                    count_cases += 1
    result = {'status':'passed','event_confusion_cases':count_cases,
              'max_saved_projection_replay_difference':max_projection_difference,
              'source_hashes_verified':len(manifest['sources']),
              'checks':['event confusion via independent 2x2 histogram',
                        'common-level WAPE from saved arrays','OLS via Moore-Penrose inverse',
                        'coherence and frozen projection replay','node and origin order']}
    (P/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
