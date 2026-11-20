#!/usr/bin/env python3
"""Read saved predictions only; analyse airport features and planning errors."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/airport-condition-mpl')
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'outputs/airport_conditions_2026-11-05'
OLD = ROOT/'outputs/resnet_extension_cuda_2026-11-02'
NEW = ROOT/'outputs/prospective_2026-11-04'
METHODS = ['Base', 'Bottom-Up', 'OLS', 'WLS', 'MinT-S']
FEATURES = ['size', 'annual_seasonality', 'weekly_seasonality', 'irregularity',
            'state_comovement', 'state_share']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def metric(y, p):
    e = y-p
    denominator = y.sum()
    return {'wape_pct': float(100*np.abs(e).sum()/denominator),
            'under_pct': float(100*np.maximum(e, 0).sum()/denominator),
            'over_pct': float(100*np.maximum(-e, 0).sum()/denominator),
            'bias_pct': float(100*(p-y).sum()/denominator),
            'mae': float(np.abs(e).mean()),
            'ae_p95': float(np.quantile(np.abs(e), .95)),
            'negative_pct': float(100*(p < 0).mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    from src.module.common import configure, legacy
    from types import SimpleNamespace
    configure(Path('/mnt/c/research/eurocontrol-airport-traffic-analysis'))
    sup = legacy('supplement')
    h = sup.load_original_hierarchy(SimpleNamespace(raw_glob=sup.ORIGINAL.DEFAULT_RAW_GLOB,
        reference_wide=sup.ORIGINAL.DEFAULT_REFERENCE_WIDE,
        hierarchy_nodes=sup.ORIGINAL.DEFAULT_HIERARCHY_NODES))
    values = np.asarray(h['all_values'], float)
    dates = pd.DatetimeIndex(h['dates'])
    s = h['summing_matrix']
    airports = h['level_nodes']['airport']
    sl = h['level_slices']['airport']
    bottom = values[:, sl]
    saved = np.load(NEW/'hierarchy.npz')
    assert np.array_equal(s, saved['summing_matrix'])
    assert np.array_equal(np.asarray(airports), saved['nodes'][saved['bottom_indices']])
    # Fixed pre-Test feature definitions. 2018-19 seasonal reference avoids
    # mixing pandemic level changes with regular seasonality/irregularity.
    train = (dates >= '2016-01-01') & (dates <= '2021-12-31')
    ref = (dates >= '2018-01-01') & (dates <= '2019-12-31')
    rd = dates[ref]
    ry = bottom[ref]
    design = np.column_stack([np.ones(len(rd)), np.arange(len(rd))/len(rd),
        *[(rd.month == k).astype(float) for k in range(2,13)],
        *[(rd.dayofweek == k).astype(float) for k in range(1,7)]])
    coef = np.linalg.lstsq(design, ry, rcond=None)[0]
    residual = ry-design@coef
    annual = np.vstack([np.zeros(len(airports)), coef[2:13]])
    weekly = np.vstack([np.zeros(len(airports)), coef[13:19]])
    mean = ry.mean(0)
    state_rows = np.arange(len(s))[h['level_slices']['state']]
    state_parent = np.argmax(s[state_rows], axis=0)
    state_counts = s[state_rows].sum(1).astype(int)
    parent_sum = ry@s[state_rows].T
    state_residual = residual@s[state_rows].T
    comovement = np.full(len(airports), np.nan)
    for j in range(len(airports)):
        other = state_residual[:, state_parent[j]]-residual[:, j]
        if state_counts[state_parent[j]] > 1 and other.std() > 1e-10 and residual[:, j].std() > 1e-10:
            comovement[j] = np.corrcoef(residual[:, j], other)[0,1]
    features = pd.DataFrame({'airport': airports, 'size': bottom[train].mean(0),
        'annual_seasonality': np.ptp(annual, axis=0)/mean,
        'weekly_seasonality': np.ptp(weekly, axis=0)/mean,
        'irregularity': residual.std(0)/mean,
        'state_comovement': comovement,
        'state_share': mean/parent_sum.mean(0)[state_parent],
        'state_airports': state_counts[state_parent],
        'state': np.asarray(h['level_nodes']['state'])[state_parent],
        'reference_p90': np.quantile(ry,.9,axis=0),
        'reference_mean': mean})
    group_meta = []
    for f in FEATURES:
        x = features[f].to_numpy()
        valid = np.isfinite(x)
        q = np.quantile(x[valid], [1/3,2/3])
        labels = np.full(len(x), 'undefined', dtype=object)
        labels[valid] = np.asarray(['low','middle','high'])[np.digitize(x[valid],q,right=True)]
        features[f+'_group'] = labels
        group_meta.append({'feature':f,'threshold_low':q[0],'threshold_high':q[1],
                           'defined_airports':int(valid.sum()),'undefined_airports':int((~valid).sum())})
    features.to_csv(OUT/'airport_features.csv',index=False)
    pd.DataFrame(group_meta).to_csv(OUT/'feature_definitions.csv',index=False)
    node_rows, group_rows, ops_rows, week_rows, level_rows, corr_rows, boot_rows = [],[],[],[],[],[],[]
    sources = []
    verification = {'forecast_arrays_finite':True,'actual_alignment':True,
        'bu_airport_identity':True,'metric_csv_matches':True,'wape_under_over_identity':True}
    unique_load_rows = []

    def process(study, model, y, preds, target_dates, path, metrics_ref):
        assert y.shape == (166,28,103)
        assert np.isfinite(y).all()
        yd = pd.DatetimeIndex(target_dates.reshape(-1))
        actual_raw = values[dates.get_indexer(yd)].reshape(y.shape)
        assert np.allclose(y,actual_raw,atol=.05,rtol=1e-6), (study,model,'actual alignment')
        yy = y[:,:,sl]
        assert np.array_equal(preds['Base'][:,:,sl],preds['Bottom-Up'][:,:,sl])
        high = yy > features.reference_p90.to_numpy()[None,None,:]
        assert high.any() and (~high).any()
        tags = {'study':study,'model':model,'information':'base'}
        source_hash = sha(path)
        sources.append({'study':study,'model':model,'path':str(path.relative_to(ROOT)),'sha256':source_hash})
        b = preds['Base'][:,:,sl]
        base_node_wape = 100*np.abs(yy-b).sum((0,1))/yy.sum((0,1))
        masks = [('all',np.ones(yy.shape,bool)),('historic_high',high),('other',~high)]
        # One unique actual date per airport for descriptive high-day prevalence.
        flat = pd.DataFrame(yy.reshape(-1,len(airports)),index=yd).groupby(level=0).first()
        uh = flat.to_numpy() > features.reference_p90.to_numpy()
        unique_load_rows.append({**tags,'unique_dates':len(flat),
            'unique_airport_days':int(uh.size),'historic_high_airport_days':int(uh.sum()),
            'historic_high_unique_pct':float(100*uh.mean()),
            'forecast_records':int(yy.size),'historic_high_forecast_pct':float(100*high.mean()),
            'first_target':str(yd.min().date()),'last_target':str(yd.max().date())})
        for method,p in preds.items():
            assert np.isfinite(p).all()
            pp = p[:,:,sl]
            allm = metric(yy,pp)
            assert abs(allm['wape_pct']-allm['under_pct']-allm['over_pct']) < 1e-8
            if method in metrics_ref:
                assert abs(allm['wape_pct']-metrics_ref[method]) < 1e-8,(study,model,method)
            n_wape = 100*np.abs(yy-pp).sum((0,1))/yy.sum((0,1))
            delta = n_wape-base_node_wape
            for j,apt in enumerate(airports):
                node_rows.append({**tags,'method':method,'airport':apt,'base_wape_pct':base_node_wape[j],
                    'delta_wape_pp':delta[j],**metric(yy[:,:,j],pp[:,:,j]),
                    'mean_abs_adjustment':float(np.abs(pp[:,:,j]-b[:,:,j]).mean())})
            for level in ['europe','region','state','airport']:
                ix=h['level_slices'][level]
                level_rows.append({**tags,'method':method,'level':level,**metric(y[:,:,ix],p[:,:,ix])})
            for f in FEATURES:
                for label in ['low','middle','high','undefined']:
                    ix=np.flatnonzero(features[f+'_group'].eq(label))
                    if not len(ix):continue
                    sub=metric(yy[:,:,ix],pp[:,:,ix]); bm=metric(yy[:,:,ix],b[:,:,ix])
                    group_rows.append({**tags,'method':method,'feature':f,'group':label,
                        'airports':len(ix),'traffic_share_pct':100*yy[:,:,ix].sum()/yy.sum(),
                        **sub,'base_wape_pct':bm['wape_pct'],'delta_wape_pp':sub['wape_pct']-bm['wape_pct'],
                        'airport_delta_median_pp':float(np.median(delta[ix])),
                        'airport_delta_q25_pp':float(np.quantile(delta[ix],.25)),
                        'airport_delta_q75_pp':float(np.quantile(delta[ix],.75)),
                        'worsened_airports':int((delta[ix]>1e-8).sum()),
                        'improved_airports':int((delta[ix]<-1e-8).sum())})
                valid=np.isfinite(features[f])
                rho=float(spearmanr(features.loc[valid,f],delta[valid]).statistic) if np.ptp(delta[valid])>1e-10 else np.nan
                corr_rows.append({**tags,'method':method,'feature':f,'airports':int(valid.sum()),'spearman_rho':rho})
            for label,mask in masks:
                for lead_label,lo,hi in [('all',0,28),('1-7',0,7),('8-14',7,14),('15-21',14,21),('22-28',21,28)]:
                    mm=mask[:,lo:hi,:]; a=yy[:,lo:hi,:][mm]; pr=pp[:,lo:hi,:][mm]; br=b[:,lo:hi,:][mm]
                    if not len(a):continue
                    m=metric(a,pr);bm=metric(a,br)
                    threshold=.2*features.reference_mean.to_numpy()
                    severe=np.abs(pp[:,lo:hi,:]-yy[:,lo:hi,:])>threshold[None,None,:]
                    ops_rows.append({**tags,'method':method,'condition':label,'lead':lead_label,
                        'forecast_records':len(a),'records_pct':100*mm.mean(),**m,
                        'base_wape_pct':bm['wape_pct'],'delta_wape_pp':m['wape_pct']-bm['wape_pct'],
                        'base_under_pct':bm['under_pct'],
                        'severe_error_pct':float(100*severe[mm].mean()),
                        'normalized_ae_p95':float(np.quantile((np.abs(pp[:,lo:hi,:]-yy[:,lo:hi,:])/features.reference_mean.to_numpy())[mm],.95))})
            for lo in range(0,28,7):
                a=yy[:,lo:lo+7,:].sum(1);pr=pp[:,lo:lo+7,:].sum(1);br=b[:,lo:lo+7,:].sum(1)
                m=metric(a,pr);bm=metric(a,br)
                week_rows.append({**tags,'method':method,'lead':f'{lo+1}-{lo+7}',**m,
                    'base_wape_pct':bm['wape_pct'],'delta_wape_pp':m['wape_pct']-bm['wape_pct']})
            if study=='corrected_4' and method=='MinT-S':
                # CIs of descriptive contrasts, frozen forecasts, no fitting.
                # Weekly origins and overlapping windows: sample contiguous origins.
                for label,mask in masks:
                    a=(np.abs(yy-pp)*mask).sum((1,2))
                    bb=(np.abs(yy-b)*mask).sum((1,2))
                    den=(yy*mask).sum((1,2))
                    for block in [4,8,13]:
                        rng=np.random.default_rng(20261105+block)
                        starts=rng.integers(0,166,size=(4000,int(np.ceil(166/block))))
                        ix=((starts[:,:,None]+np.arange(block))%166).reshape(4000,-1)[:,:166]
                        dif=100*((a-bb)[ix].sum(1)/den[ix].sum(1))
                        boot_rows.append({**tags,'method':method,'condition':label,'block_origins':block,
                            'replicates':4000,'delta_wape_pp':100*(a-bb).sum()/den.sum(),
                            'ci_low_pp':float(np.quantile(dif,.025)),'ci_high_pp':float(np.quantile(dif,.975))})

    oldmetrics=pd.read_csv(OLD/'overall_metrics.csv')
    for model in oldmetrics.model.unique():
        path=OLD/'reconciliation'/model/'forecasts.npz'
        with np.load(path) as z:
            y=z['actual'].reshape(166,28,103)
            preds={k:z[k].reshape(y.shape) for k in z.files if k not in ['actual','Test-best fixed','Test-best horizon']}
        dp=OLD/'forecasts'/model/'airport_test.npz'
        with np.load(dp) as z:td=z['target_dates'];assert list(z['channels'])==airports
        mr=oldmetrics[oldmetrics.model.eq(model)].set_index('method').test_wape_pct.to_dict()
        process('retrospective_18',model,y,preds,td,path,mr)
    newmetrics=pd.read_csv(NEW/'metrics.csv')
    for model in json.loads((NEW/'completion.json').read_text())['models']:
        path=NEW/'test'/model/'forecasts.npz'
        with np.load(path) as z:
            y=z['actual'];ids=z['ids'];td=(dates.values[ids,None]+np.arange(28)[None,:]*np.timedelta64(1,'D'))
            preds={k:z['base__'+('Unreconciled' if k=='Base' else k)] for k in METHODS}
        mr=newmetrics[newmetrics.model.eq(model)&newmetrics.information.eq('base')&newmetrics.level.eq('airport')&newmetrics.group.eq('all')].set_index('method').wape_pct.to_dict()
        mr['Base']=mr.pop('Unreconciled')
        process('corrected_4',model,y,preds,td,path,mr)
    frames={'node_effects':node_rows,'feature_groups':group_rows,'feature_correlations':corr_rows,
        'operational_conditions':ops_rows,'weekly_totals':week_rows,'level_metrics':level_rows,
        'bootstrap_intervals':boot_rows,'high_day_prevalence':unique_load_rows}
    for name,rows in frames.items():pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    # A compact complete per-model summary, no Test-best method selection.
    df=pd.DataFrame(node_rows)
    summary=[]
    for (study,model,method),a in df.groupby(['study','model','method']):
        summary.append({'study':study,'model':model,'method':method,
            'improved_airports':int((a.delta_wape_pp < -1e-8).sum()),
            'worsened_airports':int((a.delta_wape_pp > 1e-8).sum()),
            'unchanged_airports':int((a.delta_wape_pp.abs()<=1e-8).sum()),
            'median_delta_pp':a.delta_wape_pp.median(),'q25_delta_pp':a.delta_wape_pp.quantile(.25),
            'q75_delta_pp':a.delta_wape_pp.quantile(.75)})
    pd.DataFrame(summary).to_csv(OUT/'airport_effect_summary.csv',index=False)
    # Stored forecast hashes must be unchanged after the complete analysis.
    for source in sources:assert sha(ROOT/source['path'])==source['sha256']
    feature_meta={'size_period':'2016-2021','seasonality_irregularity_comovement_period':'2018-2019',
        'high_day_threshold':'2018-2019 airport P90; strictly greater',
        'severe_error_threshold':'20% of 2018-2019 airport mean; not operational capacity',
        'groups':'pooled airport feature tertiles; missing comovement separate',
        'analysis_status':'exploratory reanalysis of previously inspected Test',
        'no_training_or_projection_fitting':True,'information':'base only; no residual or economic augmentation',
        'delay_capacity_data_used':False,'hierarchy_ablation_run':False,
        'confidence_intervals':'pointwise frozen-pipeline circular moving blocks, 4000 replicates; no p-value or family significance claim'}
    manifest={'status':'passed','checks':verification,'old_models':18,'corrected_models':4,
        'airports':71,'origins_per_study':166,'rows':{k:len(v) for k,v in frames.items()},
        'features':feature_meta,'sources':sources,'script_sha256':sha(Path(__file__))}
    (OUT/'analysis_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    plot_results(OUT)
    print(json.dumps({'status':'passed','out':str(OUT),'rows':manifest['rows']},ensure_ascii=False))


def plot_results(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    node=pd.read_csv(out/'node_effects.csv')
    ops=pd.read_csv(out/'operational_conditions.csv')
    groups=pd.read_csv(out/'feature_groups.csv')
    primary=node[node.study.eq('corrected_4')&node.method.eq('MinT-S')]
    mods=list(primary.model.unique())
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    axes[0].boxplot([primary[primary.model.eq(m)].delta_wape_pp for m in mods],tick_labels=mods,showfliers=True)
    axes[0].axhline(0,color='gray',lw=1);axes[0].set_ylabel('MinT-S minus Base WAPE (pp)')
    axes[0].set_title('Airport-level effects; corrected experiment');axes[0].tick_params(axis='x',rotation=25)
    for condition,mark in [('historic_high','o'),('other','s')]:
        a=ops[ops.study.eq('corrected_4')&ops.method.eq('MinT-S')&ops.condition.eq(condition)&ops.lead.eq('all')].set_index('model').loc[mods]
        axes[1].plot(mods,a.delta_wape_pp,marker=mark,label=condition)
    axes[1].axhline(0,color='gray',lw=1);axes[1].legend();axes[1].tick_params(axis='x',rotation=25)
    axes[1].set_title('Historical high-volume conditions');axes[1].set_ylabel('Pooled WAPE change (pp)')
    for m in mods:
        a=groups[groups.study.eq('corrected_4')&groups.method.eq('MinT-S')&groups.feature.eq('size')&groups.model.eq(m)].set_index('group').loc[['low','middle','high']]
        axes[2].plot(['small','medium','large'],a.delta_wape_pp,marker='o',label=m)
    axes[2].axhline(0,color='gray',lw=1);axes[2].legend(fontsize=8);axes[2].set_title('Airport size groups');axes[2].set_ylabel('Pooled WAPE change (pp)')
    fig.savefig(out/'conditions_overview.png',dpi=180);fig.savefig(out/'conditions_overview.pdf');plt.close(fig)


if __name__=='__main__':main()
