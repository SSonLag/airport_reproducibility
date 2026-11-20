#!/usr/bin/env python3
"""Extend the preserved 16-model study with temporal ResNet-18/50, then GDP+ESI heads."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,argparse,shutil,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.module import MODELS
from src.module.common import write_json,source,infer_neural,digest
from src.reexperiment import make_context,establish_signature,forecasts,evaluate,load_data,LEVELS
P=ROOT/'outputs/resnet_extension_cuda_2026-11-02'
PRIOR=ROOT/'outputs/reexperiment_2026-11-01_converged'
NEW=('resnet18','resnet50')


def evaluate_economic(ctx,overlay):
    # A separate four-comparison family for the two added models; original D/O tests stay intact.
    import pandas as pd
    from statsmodels.stats.multitest import multipletests
    from src.economic_experiment import gain_interval
    sl=ctx.hierarchy['level_slices']['airport'];rows=[];gains=[];sens=[]
    for model in NEW:
        root=overlay.P/'forecasts/daily'/model
        with np.load(root/'base/test.npz') as z:actual=z['actual'];base=z['prediction']
        with np.load(root/'history/test.npz') as z:history=z['prediction']
        with np.load(root/'timing_only/test.npz') as z:timing=z['prediction']
        for info in ('base',*overlay.INFOS):
            with np.load(root/info/'test.npz') as z:prediction=z['prediction'];assert np.array_equal(actual,z['actual'])
            for lead in [None,1,7,14,28]:
                ix=slice(None) if lead is None else slice(lead-1,lead)
                y,p=actual[:,ix,sl],prediction[:,ix,sl]
                tag={'frequency':'daily','family':model,'information':info,'horizon':'pooled' if lead is None else str(lead)}
                rows.append({**tag,'wape_pct':float(100*np.abs(y-p).sum()/np.abs(y).sum()),'mae':float(np.abs(y-p).mean()),'rmse':float(np.sqrt(np.square(y-p).mean()))})
                if info=='base':continue
                for control,b in [('base',base),('history',history),('timing_only',timing)]:
                    if info!=control:gains.append({**tag,'control':control,**gain_interval(y,b[:,ix,sl],p,4)})
        audit=json.loads((overlay.P/'information_audit/daily_14_test.json').read_text());keep=np.array([not t['esi']['prior_snapshot_after_withdrawal'] for t in audit['traces']])
        with np.load(root/'gdp_esi/test.npz') as z:p=z['prediction']
        for control,b in [('base',base),('history',history),('timing_only',timing)]:
            tag={'frequency':'daily','family':model,'control':control}
            sens.append({**tag,'analysis':'exclude_esi_withdrawal_carry',**gain_interval(actual[keep,:,sl],b[keep,:,sl],p[keep,:,sl],4)})
            for block in [4,8,13]:sens.append({**tag,'analysis':'block_sensitivity',**gain_interval(actual[:,:,sl],b[:,:,sl],p[:,:,sl],block)})
    d=pd.DataFrame(gains);primary=d.information.eq('gdp_esi')&d.control.isin(['base','history'])&d.horizon.eq('pooled');assert primary.sum()==4
    d.loc[primary,'holm_p_resnet_four']=multipletests(d.loc[primary,'bootstrap_p_two_sided'],method='holm')[1]
    pd.DataFrame(rows).to_csv(overlay.P/'accuracy.csv',index=False);d.to_csv(overlay.P/'economic_gains.csv',index=False);pd.DataFrame(sens).to_csv(overlay.P/'sensitivities.csv',index=False)


def economic(ctx):
    import torch
    import scripts.run_strong_economic_overlay as overlay
    from src.economic_experiment import panel
    from src.economic_data import EconomicInputs
    from src.module.economic_overlay import history_features,augment_features
    from src.module import get_forecaster
    overlay.P=P/'economic';overlay.P.mkdir(exist_ok=True);overlay.CASES=tuple(('daily',m) for m in NEW)
    data=panel(ctx,'daily');inputs=EconomicInputs(ROOT/'dataset/economic_2026-11-02');features={info:{} for info in overlay.INFOS}
    for split,s in data['splits'].items():
        history=history_features(s,'daily')
        for buffer in (14,30):
            g,e,audit=inputs.regional_features(s['origins'],buffer)
            write_json(overlay.P/'information_audit'/f'daily_{buffer}_{split}.json',{'buffer_days':buffer,'traces':audit})
            for info in overlay.INFOS:
                if (info=='gdp_esi_30d')!=(buffer==30):continue
                features[info][split]=augment_features(history,info,g,e)
    for model in NEW:
        bases={s:[] for s in ('train','validation','test')}
        for level in LEVELS:
            for split in ('validation','test'):
                with np.load(P/'forecasts'/model/f'{level}_{split}.npz') as z:
                    assert np.array_equal(z['target_dates'],data['splits'][split]['target_dates']);bases[split].append(z['prediction'])
            target=overlay.P/'base_cache'/model/f'{level}_train.npz'
            if target.exists():
                with np.load(target) as z:pred=z['prediction']
            else:
                d=load_data(ctx,level);ids=np.arange(0,len(d['train']['X']),7)
                assert np.array_equal(d['train']['Y_dates'][ids],data['splits']['train']['target_dates'])
                ps=[]
                for seed in ctx.seeds:
                    net=get_forecaster(model).build(len(d['channels'])).to(ctx.device)
                    checkpoint=P/'models'/model/level/f'seed_{seed}/best_model.pt'
                    net.load_state_dict(torch.load(checkpoint,map_location=ctx.device,weights_only=True))
                    ps.append(infer_neural(net,d['train'],ids,ctx.device,ctx.batch_size)*d['scale']+d['mean']);del net
                pred=np.mean(ps,axis=0);target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,prediction=pred,target_dates=d['train']['Y_dates'][ids]);del d,ps
            bases['train'].append(pred)
        overlay.fit_case(ctx,data,model,{s:np.concatenate(v,axis=-1) for s,v in bases.items()},features)
    evaluate_economic(ctx,overlay);overlay.reconcile(ctx)
    write_json(overlay.P/'completion.json',{'status':'complete','references':2,'fitted_head_conditions':12,'information':overlay.INFOS})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=4);p.add_argument('--device',default='cuda');p.add_argument('--stage',choices=['all','forecast','evaluate','economic'],default='all');args=p.parse_args()
    args.legacy_root=Path('/mnt/c/research/eurocontrol-airport-traffic-analysis');args.output_dir=P
    args.seeds=[2021,2022,2023];args.batch_size=32;args.epochs=100;args.patience=10;args.keep_going=False;args.models=list(MODELS)
    ctx=make_context(args);P.mkdir(parents=True,exist_ok=True);establish_signature(ctx)
    import torch
    write_json(P/'device.json',{'device':ctx.device,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if ctx.device.startswith('cuda') else None,'cpu_trial_preserved':'outputs/resnet_extension_2026-11-02; excluded from CUDA run'})
    reused=[]
    for model in MODELS:
        if model in NEW:continue
        for f in sorted((PRIOR/'forecasts'/model).glob('*')):
            t=P/'forecasts'/model/f.name;t.parent.mkdir(parents=True,exist_ok=True)
            if not t.exists():shutil.copy2(f,t)
            assert digest(f)==digest(t);reused.append(source(f))
    write_json(P/'reuse_manifest.json',{'preserved_models':16,'files':reused})
    write_json(P/'status.json',{'status':'running','stage':args.stage,'new_models':NEW,'device':ctx.device,'architecture':'1-D temporal ResNet-v1; canonical widths; 18/50 layers','source':'https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html'})
    if args.stage in ('all','forecast'):
        args.models=list(NEW);forecasts(ctx,args)
    if args.stage in ('all','evaluate'):
        args.models=list(MODELS);result=evaluate(ctx,args);assert result['status']=='complete'
    if args.stage in ('all','economic'):economic(ctx)
    if args.stage=='all':
        from scripts.build_full_metric_report import main as metrics
        metrics();write_json(P/'status.json',{'status':'complete','models':18,'new_models':NEW,'economic_references_added':2})
    print('ResNet extension stage completed:',args.stage,flush=True)
if __name__=='__main__':main()
