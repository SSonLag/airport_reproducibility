from pathlib import Path
import hashlib,json, os
import numpy as np
import pandas as pd
import matplotlib
O=Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"]=str(O/"mpl_cache")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P=O.parent
F=P/'atm_full_period_all11_2026Sep_v1'
srcs=[F/'hierarchy.npz',F/'actuals.npz',P/'atm_test2023_2025_followup2026_20261123_all11/period_origins.csv',P/'atm_decision_scenarios_20261201/thresholds.npz']
H=np.load(srcs[0]); A=np.load(srcs[1]); ids=A['ids']; codes=H['nodes'][H['bottom_indices']]
T=np.load(srcs[3]); assert np.array_equal(T['nodes'],codes)
orig=pd.read_csv(srcs[2],parse_dates=['first_target','last_target'])
D=pd.read_json(O/'nop_input.json',typ='series').to_dict()
records=[]; audit=[]; raw=[]
for edition, (released,start,page,url,sha, lines) in D.items():
 released=pd.Timestamp(released); start=pd.Timestamp(start)
 src=orig[orig.first_target.eq(start)]
 assert len(src)==1
 src=src.iloc[0]; oid=src.origin_id; cutoff=start-pd.Timedelta(days=1)
 assert released<cutoff and (start-released).days==3
 assert src.period in ('main_test','followup_2026')
 i=np.where(ids==oid)[0].item()
 horizon=pd.DatetimeIndex(H['dates'][oid:oid+28].astype('datetime64[D]')); assert horizon[0]==start and horizon[27]==src.last_target
 included=0; missing=[]
 for l in lines:
  apt,seq=l.split(':'); assert len(seq)==(27 if edition==226 else 28)
  for lead,val in enumerate(seq):
   dt=horizon[lead]
   raw.append((edition,released,page,url,dt,apt,int(val)))
   if apt not in codes: continue
   records.append((edition,src.period,released,cutoff,dt,apt,int(val),i,lead,np.where(codes==apt)[0].item()))
  if apt in codes: included+=1
  else: missing.append(apt)
 audit.append((edition,src.period,released,cutoff,start,horizon[len(seq)-1],len(seq),len(lines),included,included*len(seq),','.join(missing),page,url,sha))
raw=pd.DataFrame(raw,columns='edition release_date pdf_page source target airport nop_class'.split())
raw.to_csv(O/'nop_alerts.csv',index=False)
d=pd.DataFrame(records,columns='edition period release_date info_cutoff_date target airport nop_class idx lead col'.split()).sort_values(['edition','target','airport']).reset_index(drop=True)
audit=pd.DataFrame(audit,columns='edition period release_date info_cutoff_date first_target last_used_target days_in_chart chart_airports matched_airports candidates outside_manuscript_panel pdf_page source sha256_of_source_pdf'.split())
assert not d.duplicated(['idx','target','airport']).any()
dh=[]
for y in (2022,2025,2026):
 f=P/f'atm_atfm_delay_capture_20261204/inputs/apt_dly_{y}.csv.bz2'; srcs.append(f)
 w=pd.read_csv(f,encoding='latin1',usecols=['FLT_DATE','APT_ICAO','DLY_APT_ARR_C_1','DLY_APT_ARR_G_1'])
 w=w[w.APT_ICAO.isin(codes)]; w['target']=pd.to_datetime(w.FLT_DATE,utc=True).dt.tz_localize(None)
 w['cg_min']=w[['DLY_APT_ARR_C_1','DLY_APT_ARR_G_1']].sum(axis=1,min_count=2)
 dh.append(w.rename(columns={'APT_ICAO':'airport'}))
delay=pd.concat(dh)
assert not delay.duplicated(['target','airport']).any()
d=d.merge(delay[['target','airport','cg_min']],on=['target','airport'],how='left',validate='many_to_one')
assert d.cg_min.notna().all() and d.cg_min.ge(0).all()
d['event']=d.cg_min.gt(0); d['severe']=d.cg_min.ge(60)
h=delay[delay.target.dt.year.eq(2022)].pivot(index='target',columns='airport',values='cg_min').reindex(columns=codes).gt(0); day=h.index.dayofweek
risk=np.stack([(h[day==k].sum(axis=0)+20*h.mean(axis=0))/(int(sum(day==k))+20) for k in range(7)])
wday=d.target.dt.dayofweek.to_numpy()
d['History']=risk[wday,d.col]
q90=T['airport_weekday_q90'][wday,d.col]; assert (q90>0).all()
scores={'NOP':['nop_class'],'History':['History'],'NOP then History':['nop_class','History'],'History then NOP':['History','nop_class']}
structs={'2':'Minimal','3-state':'+State','3-region':'+Region','4':'Full'}
for m in sorted(x.name for x in (F/'base').iterdir() if x.is_dir()):
 for sl, s in structs.items():
  f=F/m/'weekly'/sl/'forecasts.npz'; srcs.append(f)
  a=np.load(f,allow_pickle=False); assert np.array_equal(a['ids'],ids)
  loc=pd.Index(a['nodes']).get_indexer(codes); assert loc.min()>=0
  key=m+' '+s
  v=a['MinT-S'][d.idx,d.lead,loc[d.col]]
  assert np.isfinite(v).all()
  d[key]=np.maximum(v,0)/q90
  scores[key]=[key]
  # No fitting; ask whether the daily forecast replaces the fixed historical
  # tiebreaker within the exact same NOP tier.
  scores['NOP then '+key]=['nop_class',key]
d.to_csv(O/'matched_scores.csv',index=False)
audit=audit.merge(d.groupby('edition').agg(delayed_days=('event','sum'),delay_minutes=('cg_min','sum'),red=('nop_class',lambda s:s.eq(2).sum()),orange=('nop_class',lambda s:s.eq(1).sum())),on='edition')
audit.to_csv(O/'coverage_by_origin.csv',index=False)
(O/'input_hashes.json').write_text(json.dumps({str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in srcs},indent=2))
def expected_rank(g,cols):
 z=g.sort_values(cols,ascending=False,kind='stable')
 n=z.groupby(cols,dropna=False,sort=False)[['event','cg_min','severe']].transform('mean').to_numpy(float)
 return np.concatenate([np.zeros((1,n.shape[1])),np.cumsum(n,axis=0)])
def calc(g,cols,ks):
 u=expected_rank(g,cols)
 out=u[np.asarray(ks)]
 assert (out>=-1e-9).all() and np.allclose(u[-1],g[['event','cg_min','severe']].sum())
 return out
curves=[]; native=[]; snapshots=[]
def samples(frame):
 return {p:g for p,g in frame.groupby('period')}|{'all':frame}
for period,frame in samples(d).items():
 G=list(frame.groupby('edition'))
 N=np.array([len(g) for _,g in G])
 uses=tuple(g for _,g in G)
 total=frame[['event','cg_min','severe']].sum().to_numpy()
 K=(N[:,None]*np.arange(101)[None,:]/100+.5).astype(int)
 for key,cols in scores.items():
  cap=np.sum([calc(g,cols,k) for g,k in zip(uses,K)],axis=0)
  for j, rr in enumerate(cap):
   curves.append((period,key,j,int(K[:,j].sum()),len(frame),*rr,*np.divide(rr,total,out=np.full(3,np.nan),where=total>0)))
  for threshold in (2,1):
   k=[int(g.nop_class.ge(threshold).sum()) for g in uses]
   rr=np.sum([calc(g,cols,[n])[0] for n,g in zip(k,uses)],axis=0)
   native.append((period,key,threshold,sum(k),len(frame),*rr,*np.divide(rr,total,out=np.full(3,np.nan),where=total>0)))
 for e,g in G:
  for p in (5,10,20):
   k=int(len(g)*p/100+.5)
   for key,cols in scores.items():
    rr=calc(g,cols,[k])[0]
    snapshots.append((period,e,key,p,k,len(g),int(g.event.sum()),g.cg_min.sum(),rr[0],rr[1]))
C=pd.DataFrame(curves,columns='period method budget_pct reviewed candidates caught_days caught_minutes caught_severe day_capture minute_capture severe_capture'.split())
N=pd.DataFrame(native,columns=['period','method','min_nop_class']+list(C.columns[3:]))
C.to_csv(O/'capture_curves.csv',index=False); N.to_csv(O/'matched_native_alert_budgets.csv',index=False)
pd.DataFrame(snapshots,columns='period edition method budget_pct reviewed candidates delayed_days minutes caught_days caught_minutes'.split()).to_csv(O/'capture_by_origin.csv',index=False)
areas=[]
for (period,method),g in C[C.budget_pct.le(20)].groupby(['period','method']):
 g=g.sort_values('budget_pct')
 areas.append((period,method,*np.trapezoid(g[['day_capture','minute_capture','severe_capture']],g.budget_pct/20,axis=0)))
pd.DataFrame(areas,columns='period method day_area_0_20 minute_area_0_20 severe_area_0_20'.split()).to_csv(O/'area_0_20.csv',index=False)
keys=['NOP','History','NOP then History','dlinear Minimal','dlinear +State','xgboost Minimal','xgboost +State']
fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
for row,period in enumerate(['main_test','followup_2026']):
 for col,metric in enumerate(['day_capture','minute_capture']):
  ax=axs[row,col]
  for key in keys:
   g=C[(C.period==period)&(C.method==key)&C.budget_pct.le(25)]
   ax.plot(g.budget_pct,100*g[metric],label=key,linewidth=2 if key in keys[:3] else 1.1)
  ax.grid(alpha=.2);ax.set_title(('2025' if row==0 else '2026')+' | '+('Delay days' if col==0 else 'Delay minutes'))
  ax.set_xlim(0,25);ax.set_ylim(0,100)
fig.supxlabel('Airport-days reviewed (%)',y=.12);fig.supylabel('Observed outcome captured (%)')
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.02),ncol=4,frameon=False)
fig.tight_layout(rect=[.04,.15,1,1]);fig.savefig(O/'capture_comparison.png',dpi=180);plt.close(fig)
print(audit.iloc[:,:13].to_string(index=False))
print('total',len(d),d.airport.nunique(),d.event.sum(),d.cg_min.sum(),len(raw),d[['target','airport']].drop_duplicates().shape[0])
print(C.query("budget_pct ==10")[C.query("budget_pct==10").method.isin(keys)].to_string(index=False))
print(N[N.method.isin(keys[:3])].to_string(index=False))
print(pd.read_csv(O/'area_0_20.csv').query("method in @keys").to_string(index=False))
