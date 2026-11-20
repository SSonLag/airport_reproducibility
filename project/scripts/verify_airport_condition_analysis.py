#!/usr/bin/env python3
"""Independent aggregate identities for the saved condition analysis."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/airport_conditions_2026-11-05'


def main():
    groups=pd.read_csv(P/'feature_groups.csv')
    levels=pd.read_csv(P/'level_metrics.csv')
    ops=pd.read_csv(P/'operational_conditions.csv')
    weeks=pd.read_csv(P/'weekly_totals.csv')
    nodes=pd.read_csv(P/'node_effects.csv')
    summary=pd.read_csv(P/'airport_effect_summary.csv')
    manifest=json.loads((P/'analysis_manifest.json').read_text())
    keys=['study','model','method']
    airport=levels[levels.level.eq('airport')].set_index(keys)
    max_group=0.
    for tag,a in groups.groupby(keys+['feature']):
        assert a.airports.sum()==71
        assert abs(a.traffic_share_pct.sum()-100)<1e-8
        value=(a.wape_pct*a.traffic_share_pct/100).sum()
        err=abs(value-airport.loc[tag[:3],'wape_pct'])
        max_group=max(max_group,err)
        assert err<1e-8
    assert np.max(np.abs(ops.wape_pct-ops.under_pct-ops.over_pct))<1e-8
    for tag,a in ops.groupby(keys+['lead']):
        assert set(a.condition)=={'all','historic_high','other'}
        whole=a[a.condition.eq('all')].iloc[0]
        subs=a[a.condition.ne('all')]
        assert subs.forecast_records.sum()==whole.forecast_records
    for tag,a in summary.groupby(keys):
        r=a.iloc[0]
        assert r.improved_airports+r.worsened_airports+r.unchanged_airports==71
    assert len(nodes)==(18*12+4*5)*71
    for _,row in weeks.iterrows():
        daily=ops[(ops.study==row.study)&(ops.model==row.model)&(ops.method==row.method)&(ops.lead==row.lead)&ops.condition.eq('all')].iloc[0]
        assert row.wape_pct<=daily.wape_pct+1e-8
    for src in manifest['sources']:
        h=hashlib.sha256((ROOT/src['path']).read_bytes()).hexdigest()
        assert h==src['sha256']
    # Check every corrected Base/MinT result against the existing execution CSV,
    # independently of the new metric implementation.
    reference=pd.read_csv(ROOT/'outputs/prospective_2026-11-04/metrics.csv')
    reference=reference[reference.information.eq('base')&reference.group.eq('all')]
    for _,row in levels[levels.study.eq('corrected_4')].iterrows():
        method='Unreconciled' if row.method=='Base' else row.method
        a=reference[(reference.model==row.model)&(reference.method==method)&(reference.level==row.level)]
        assert len(a)==1 and abs(a.iloc[0].wape_pct-row.wape_pct)<1e-8
    result={'status':'passed','feature_partition_max_wape_error':max_group,
        'node_rows':len(nodes),'saved_prediction_sources_unchanged':len(manifest['sources']),
        'identities':['group traffic weights reproduce pooled WAPE','WAPE equals under plus over',
            'high and other partition each forecast group','airport effects sum to 71',
            'weekly total error no greater than corresponding daily error',
            'all corrected level metrics match original saved metrics']}
    (P/'independent_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()
