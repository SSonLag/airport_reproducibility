from pathlib import Path
import hashlib,json, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path.home()/'research/airport'; O=Path(__file__).resolve().parent
F=P/'outputs/atm_full_period_all11_2026Sep_v1'
PER=P/'outputs/atm_test2023_2025_followup2026_20261123_all11/period_origins.csv'
TH=P/'outputs/atm_decision_scenarios_20261201/thresholds.npz'
S={'2':'Minimal','3-state':'+State','3-region':'+Region','4':'Full'}
H=np.load(F/'hierarchy.npz'); A=np.load(F/'actuals.npz')
codes=H['nodes'][H['bottom_indices']]; nodes=H['nodes']; ids=A['ids']
dates=H['dates'].astype('datetime64[D]')
targets=dates[ids[:,None]+np.arange(28)]
days=pd.DatetimeIndex(targets.ravel()).dayofweek.to_numpy().reshape(targets.shape)
PERS=pd.read_csv(PER); USE={}
for period,n in [('main_test',153),('followup_2026',35)]:
 q=PERS[PERS.period.eq(period)].sort_values('origin_id')
 if len(q)!=n:
  print(PERS.period.value_counts().to_dict()); raise ValueError(period)
 ix=np.flatnonzero(np.isin(ids,q.origin_id))
 assert np.array_equal(ids[ix],q.origin_id) and np.array_equal(targets[ix,0],q.first_target.to_numpy(dtype='datetime64[D]'))
 USE['2023-25' if n==153 else '2026 Jan-Sep']=ix
assert len(ids)-sum(map(len,USE.values()))==4
thr=np.load(TH); assert np.array_equal(thr['nodes'],codes)
threshold=thr['airport_weekday_q90'][days]
assert np.isfinite(threshold).all() and (threshold>0).all()
protocol=dict(status='exploratory retrospective',label='Observed EUROCONTROL airport-arrival ATFM delay C plus G in minutes; absent labels never zero in evaluation',critical_event='>0 minutes primary; >=60 minutes descriptive sensitivity',rank_score='max(0, saved forecast) / fixed airport and weekday 2016-21 q90 from existing decision-scenario protocol; rank ties date then ICAO',historical_baseline='2022 count/rate of recorded C+G positive flags by airport and weekday with 20-day shrinkage toward airport rate. Blank outcomes retained as unknown; the baseline scores record incidence per calendar slot, not actual incidence. Label vintage not independently verified.',rolling_baseline='secondary where at least 180 dated rows are available; use up to 365 days ending 60 days before first target, from fully numeric 2023+ observations; historical data revisions not backdated',budget='0–100% per origin and band, floor(p*n+0.5), no chosen operating point; 0–20% partial normalized area for compact descriptive comparison',bootstrap='paired circular moving blocks of 8 weekly origin rows, 2500 replicates, 95% percentile pointwise explorative, no multiplicity adjustment',period='153 main, 35 subsequent; four year-boundary origins excluded as in PDF21',warning='Flights are arrivals+departures; output a historical screening association, not delay prediction, physical capacity or avoided delays.')
(O/'protocol.json').write_text(json.dumps(protocol,indent=2))
aud=[]; all_data=[]
for y in range(2022,2027):
 f=O/'inputs'/f'apt_dly_{y}.csv.bz2'
 d=pd.read_csv(f,encoding='latin1',usecols=lambda k:k in ['FLT_DATE','APT_ICAO','FLT_ARR_1'] or k.startswith('DLY_APT_ARR') or k.startswith('FLT_ARR_1_DLY'))
 d=d[d.APT_ICAO.isin(codes)].copy()
 d['date']=pd.to_datetime(d.FLT_DATE,utc=True).dt.tz_localize(None)
 d=d[d.date.le('2026-09-30')]
 d['cg']=d[['DLY_APT_ARR_C_1','DLY_APT_ARR_G_1']].sum(axis=1,min_count=2)
 assert not d.duplicated(['date','APT_ICAO']).any()
 assert d.cg.dropna().ge(0).all()
 expected=pd.date_range(f'{y}-01-01',f'{y}-12-31' if y<2026 else '2026-09-30')
 assert len(d)==len(expected)*len(codes) and set(d.APT_ICAO)==set(codes)
 aud.append(dict(year=y,airports=d.APT_ICAO.nunique(),first_date=str(d.date.min().date()),last_date=str(d.date.max().date()),rows=len(d),CG_missing=int(d.cg.isna().sum()),all_delay_fields_blank=int(d[[c for c in d if c.startswith(('DLY_','FLT_ARR_1_DLY'))]].isna().all(axis=1).sum()),CG_zero=int(d.cg.eq(0).sum()),CG_positive=int(d.cg.gt(0).sum()),CG_ge60=int(d.cg.ge(60).sum()),CG_minutes=float(d.cg.sum()),duplicate_keys=0))
 all_data.append(d)
pd.DataFrame(aud).to_csv(O/'data_audit.csv',index=False)
data=pd.concat(all_data)
matrix=data.pivot(index='date',columns='APT_ICAO',values='cg').reindex(columns=codes)
actual=matrix.reindex(pd.DatetimeIndex(targets.ravel())).to_numpy().reshape(len(ids),28,len(codes))
assert np.isfinite(actual[np.concatenate(list(USE.values()))]).all()
cal=matrix.loc['2022']; history=cal.gt(0); prior=history.mean(axis=0)
hist=np.stack([(history[cal.index.dayofweek==k].sum(axis=0)+20*prior)/(sum(cal.index.dayofweek==k)+20) for k in range(7)])
arrays={'baseline':{'2022 recorded-day prior':hist[days]}}
rolling=[]
for t in pd.DatetimeIndex(targets[:,0]):
 cut=t-pd.Timedelta(days=60)
 obs=matrix.loc[max(pd.Timestamp('2023-01-01'),cut-pd.Timedelta(days=364)):cut]
 if len(obs)<180:
  rolling.append(np.full((28,71),np.nan));continue
 assert obs.notna().all().all()
 risk=obs.gt(0); prior=risk.mean(axis=0)
 dow=np.stack([(risk[obs.index.dayofweek==k].sum(axis=0)+20*prior)/(sum(obs.index.dayofweek==k)+20) for k in range(7)])
 rolling.append(dow[pd.date_range(t,periods=28).dayofweek])
arrays['baseline']['Lagged documented prior']=np.array(rolling)
source_paths=[F/'actuals.npz',F/'hierarchy.npz',PER,TH]
wapes=[]; neg=[]
for m in sorted(x.name for x in (F/'base').iterdir() if x.is_dir()):
 dct={}; paths={'Base':F/'base'/m/'forecasts.npz'}|{label:F/m/'weekly'/slug/'forecasts.npz' for slug,label in S.items()}
 for label,f in paths.items():
  source_paths.append(f); n=np.load(f,allow_pickle=False)
  assert np.array_equal(n['ids'],ids)
  index=pd.Index(n['nodes']).get_indexer(codes); assert index.min()>=0
  a=n['prediction' if label=='Base' else 'MinT-S']; pred=a[:,:,index]
  assert pred.shape==actual.shape and np.isfinite(pred).all()
  if label!='Base': assert np.allclose(pred.sum(-1),a[:,:,list(n['nodes']).index('Europe')],rtol=1e-10,atol=1e-6)
  for period,ix in USE.items():
   y=A['actual'][ix][:,:,H['bottom_indices']]; topidx=list(n['nodes']).index('Europe')
   wapes.append((m,label,period,100*np.abs(y-pred[ix]).sum()/y.sum(),100*np.abs(y.sum(-1)-a[ix,:,topidx]).sum()/y.sum()))
  neg.append((m,label,int((pred<0).sum())))
  dct[label]=np.maximum(pred,0)/threshold
 arrays[m]=dct
assert len(arrays)==12
pd.DataFrame(wapes,columns=['model','method','period','airport_WAPE','total_WAPE']).to_csv(O/'manuscript_WAPE_crosscheck.csv',index=False)
pd.DataFrame(neg,columns=['model','method','clipped_negatives_all_192']).to_csv(O/'clipping_audit.csv',index=False)
result=[]; part=[]; overlap=[]; curves_by={}; grid=np.arange(101)/100
BANDS={'1-28':slice(0,28),'1-7':slice(0,7),'8-14':slice(7,14),'15-21':slice(14,21),'22-28':slice(21,28)}
B=2500
for p,ix in USE.items():
 for name,bo in BANDS.items():
  y=actual[ix,bo].reshape(len(ix),-1)
  Y=np.stack([y>0,y,y>=60],axis=1)
  den=Y.sum(axis=-1)
  ks=(grid*y.shape[-1]+.5).astype(int)
  rng=np.random.default_rng(12417)
  starts=rng.integers(0,len(ix),size=(B,int(np.ceil(len(ix)/8))))
  samples=((starts[:,:,None]+np.arange(8))%len(ix)).reshape(B,-1)[:,:len(ix)]
  weight=np.array([np.bincount(t,minlength=len(ix)) for t in samples],dtype=float)
  bden=weight@den
  assert (bden>0).all()
  def run_rank(scr,local=None):
   v=scr[ix,bo].reshape(len(ix),-1)
   idx=np.argsort(-v,axis=-1,kind='stable')
   return np.concatenate([np.zeros((len(ix),3,1)),np.take_along_axis(Y,idx[:,None,:],axis=2).cumsum(axis=2)],axis=-1)[:,:,ks],idx
  for m,methods in arrays.items():
   ranks={}
   for method,scr in methods.items():
    if method=='Lagged documented prior':
     continue
    C,idx=run_rank(scr); ranks[method]=(C,idx)
    agg=C.sum(axis=0)/den.sum(axis=0)[:,None]
    assert np.all(np.diff(agg,axis=-1)>=-1e-12) and np.allclose(agg[:,-1],1)
    curves_by[p,name,m,method]=agg
    for j,metric in enumerate(['event_capture','minute_capture','severe_event_capture']):
     for t,k in enumerate(ks):
      result.append((p,name,m,method,metric,int(t),int(k)*len(ix),y.size,den[:,j].sum(),C[:,j,t].sum(),agg[j,t]))
   if m=='baseline': continue
   ref,ref_idx=ranks['Minimal']
   for method,(C,idx) in ranks.items():
    q=ks[5]
    switches=[q-len(set(a[:q]).intersection(b[:q])) for a,b in zip(idx,ref_idx)]
    overlap.append((p,name,m,method,q,float(np.mean(switches)),int(np.sum(switches))))
    for j,metric in enumerate(['event_capture','minute_capture','severe_event_capture']):
     auc=np.trapezoid(C[:,j,:21],grid[:21],axis=-1)/.2
     refauc=np.trapezoid(ref[:,j,:21],grid[:21],axis=-1)/.2
     denom=den[:,j].sum()
     diff=(weight@(auc-refauc))/bden[:,j]
     lo,hi=np.quantile(diff,[.025,.975])
     d5=((C[:,j,5]-ref[:,j,5]).sum())/denom
     d10=((C[:,j,10]-ref[:,j,10]).sum())/denom
     part.append((p,name,m,method,metric,auc.sum()/denom,(auc-refauc).sum()/denom,lo,hi,d5,d10))
columns=['period','lead_days','model','method','metric','review_pct','reviewed','candidates','actual_target_total','captured','capture_rate']
pd.DataFrame(result,columns=columns).to_csv(O/'capture_curves.csv',index=False)
means=pd.DataFrame(part,columns=['period','lead_days','model','method','metric','pAUC_0_20','delta_vs_Minimal','delta_ci_low','delta_ci_high','delta_at_5pct','delta_at_10pct'])
means.to_csv(O/'partial_area_paired_bootstrap.csv',index=False)
pd.DataFrame(overlap,columns=['period','lead_days','model','method','slots_per_origin_5pct','mean_list_replacements_vs_minimal','total_list_replacements']).to_csv(O/'list_changes_at_5pct.csv',index=False)
late=[]
for p,ix in USE.items():
 ix=ix[np.isfinite(arrays['baseline']['Lagged documented prior'][ix,0,0])]
 y=actual[ix].reshape(len(ix),-1); ks=(grid*y.shape[-1]+.5).astype(int)
 vals=np.stack([y>0,y],axis=1)
 for m,methods in arrays.items():
  for method,scr in methods.items():
   idx=np.argsort(-scr[ix].reshape(len(ix),-1),axis=-1,kind='stable')
   cap=np.concatenate([np.zeros((len(ix),2,1)),np.take_along_axis(vals,idx[:,None,:],axis=2).cumsum(axis=2)],axis=-1)[:,:,ks]
   agg=cap.sum(0)/vals.sum((0,2))[:,None]
   for j,metric in enumerate(['event_capture','minute_capture']):
    late.append((p,m,method,metric,len(ix),agg[j,5],agg[j,10],np.trapezoid(agg[j,:21],grid[:21])/.2))
pd.DataFrame(late,columns=['period','model','method','metric','origins','capture_at_5pct','capture_at_10pct','pAUC_0_20']).to_csv(O/'documented_history_sensitivity.csv',index=False)
display={'ets_ana_weekly':'ETS','sarima_auto_weekly':'SARIMA','xgboost':'XGBoost','dlinear':'DLinear','olinear':'OLinear','lstm':'LSTM'}
colors={'Base':'#444444','Minimal':'#087c9a','+State':'#df751f','+Region':'#7563a9','Full':'#217749'}
for p in USE:
 for b in ['1-28','1-7','8-14','15-21','22-28']:
  fig,axs=plt.subplots(2,3,figsize=(13,7.4),sharex=True,sharey=True)
  for m,ax in zip(display,axs.ravel()):
   for method,c in colors.items():
    agg=curves_by[p,b,m,method]
    ax.plot(grid[:21]*100,agg[0,:21]*100,color=c,label=method,lw=1.55)
    ax.plot(grid[:21]*100,agg[1,:21]*100,color=c,ls='--',lw=1.05)
   historical=curves_by[p,b,'baseline','2022 recorded-day prior']
   ax.plot(grid[:21]*100,historical[0,:21]*100,color='#c23868',lw=1.2,label='2022 recorded-day prior')
   ax.plot(grid[:21]*100,historical[1,:21]*100,color='#c23868',ls='--',lw=1.05)
   ax.plot([0,20],[0,20],color='#888',ls=':',label='Uniform review')
   ax.set(title=display[m],xlim=(0,20),ylim=(0,100));ax.grid(alpha=.2)
  fig.suptitle(f'{p} | lead days {b} | recorded capacity-related ATFM delay')
  fig.supxlabel('Candidate airport–days reviewed (%)',y=.115)
  fig.supylabel('Observed target captured (%)')
  fig.text(.5,.017,'Solid: delayed airport–days  /  dashed: delay minutes',ha='center')
  hs,ls=axs[0,0].get_legend_handles_labels();fig.legend(hs,ls,loc='lower center',bbox_to_anchor=(.5,.045),ncol=7,frameon=False,fontsize=8)
  fig.tight_layout(rect=[.028,.142,1,.95])
  prefix='capture_'+('main' if p=='2023-25' else 'followup')+'_'+b
  for ext in ('pdf','png'): fig.savefig(O/(prefix+'.'+ext),dpi=140)
  plt.close(fig)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
(O/'forecast_input_hashes.json').write_text(json.dumps({str(f.relative_to(P)):sha(f) for f in source_paths},indent=2))
print(pd.DataFrame(aud).to_string(index=False))
print(means.query("lead_days=='1-28' and metric=='event_capture'").sort_values(['period','pAUC_0_20'],ascending=[True,False]).groupby('period').head(8).to_string(index=False))
print('RESULT',len(result),len(part),len(late),flush=True)

# Supplement selected after viewing main result. Within the same historical-risk
# score, only compare date ordering; not an alternative risk model fit.
supp=[]; sup_curve={}
for p,ix0 in USE.items():
 for prior_name in ['2022 recorded-day prior','Lagged documented prior']:
  pr=arrays['baseline'][prior_name]
  ix=ix0[np.isfinite(pr[ix0,0,0])]
  v=pr[ix].reshape(len(ix),-1)
  y=actual[ix].reshape(len(ix),-1)
  Y=np.stack([y>0,y],axis=1)
  den=Y.sum(axis=-1)
  ks=(grid*y.shape[-1]+.5).astype(int)
  def counts(order):
   return np.concatenate([np.zeros((len(ix),2,1)),np.take_along_axis(Y,order[:,None,:],axis=2).cumsum(axis=2)],axis=-1)[:,:,ks]
  ref=counts(np.argsort(-v,axis=-1,kind='stable'))
  rng=np.random.default_rng(21107); B=2500
  start=rng.integers(0,len(ix),size=(B,int(np.ceil(len(ix)/8))))
  samples=((start[:,:,None]+np.arange(8))%len(ix)).reshape(B,-1)[:,:len(ix)]
  ww=np.array([np.bincount(row,minlength=len(ix)) for row in samples],float); denom=ww@den
  for m,methods in arrays.items():
   if m=='baseline': continue
   for method,scr in methods.items():
    vv=scr[ix].reshape(len(ix),-1)
    C=counts(np.lexsort((-vv,-v),axis=-1))
    agg=C.sum(axis=0)/den.sum(axis=0)[:,None]
    static=ref.sum(axis=0)/den.sum(axis=0)[:,None]
    sup_curve[p,prior_name,m,method]=(agg,static)
    for j,metric in enumerate(['event_capture','minute_capture']):
     raw=np.trapezoid((C-ref)[:,j,:21],grid[:21],axis=-1)/.2
     lo,hi=np.quantile((ww@raw)/denom[:,j],[.025,.975])
     supp.append((p,prior_name,m,method,metric,len(ix),static[j,5],agg[j,5],static[j,10],agg[j,10],np.trapezoid(agg[j,:21],grid[:21])/.2,raw.sum()/den[:,j].sum(),lo,hi))
sup=pd.DataFrame(supp,columns=['period','historical_prior','model','tie_break','metric','origins','prior_at_5pct','hybrid_at_5pct','prior_at_10pct','hybrid_at_10pct','hybrid_pAUC_0_20','delta_pAUC','delta_ci_low','delta_ci_high'])
sup.to_csv(O/'historical_tiebreak_exploratory.csv',index=False)
fig, axs=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey=True)
for i,p in enumerate(USE):
 for j,met in enumerate(['Delay days','Delay minutes']):
  ax=axs[i,j]
  z=curves_by[p,'1-28','baseline','2022 recorded-day prior']
  ax.plot(grid[:21]*100,z[j,:21]*100,label='2022 recorded-day prior',lw=2,color='#c23868')
  for m,label,col in [('dlinear','DLinear +State','#df751f'),('sarima_auto_weekly','SARIMA +State','#087c9a'),('ets_ana_weekly','ETS Minimal','#217749')]:
   a=curves_by[p,'1-28',m,'Minimal' if m=='ets_ana_weekly' else '+State']
   ax.plot(grid[:21]*100,a[j,:21]*100,label=label,color=col)
  ax.plot([0,20],[0,20],color='#888',ls=':',label='Uniform review')
  ax.set(title=f'{p} | {met}',xlim=(0,20),ylim=(0,100));ax.grid(alpha=.22)
fig.supxlabel('Candidate airport–days reviewed (%)',y=.09)
fig.supylabel('Observed target captured (%)')
hs,ls=axs[0,0].get_legend_handles_labels()
fig.legend(hs,ls,loc='lower center',bbox_to_anchor=(.5,.015),ncol=5,frameon=False,fontsize=9)
fig.tight_layout(rect=[.04,.11,1,.98])
for ext in ['png','pdf']:fig.savefig(O/f'benchmark_comparison.{ext}',dpi=160)
print(sup.sort_values('delta_pAUC',ascending=False).groupby(['period','historical_prior','metric']).head(1).to_string(index=False))
