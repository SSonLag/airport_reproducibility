from pathlib import Path
import pandas as pd, numpy as np, json
o=Path(__file__).resolve().parent
d=pd.read_csv(o/'matched_scores.csv')
C=pd.read_csv(o/'capture_curves.csv')
keys={'NOP':['nop_class'],'History':['History'],'NOP then History':['nop_class','History'],'dlinear Minimal':['dlinear Minimal'],'dlinear +State':['dlinear +State']}
rg=[]
for name,df in [('lead_1_7',d[d.lead<7])]+[(f'omit_{n}',d[d.edition.ne(n)]) for n in sorted(d.edition.unique())]:
 for period,z in list(df.groupby('period'))+[('all',df)]:
  n=z.groupby('edition').size().to_numpy()
  if not len(n): continue
  K=(n[:,None]*np.arange(21)[None,:]/100+.5).astype(int)
  for m,s in keys.items():
   c=[]
   for (e,g),ks in zip(z.groupby('edition'),K):
    g=g.sort_values(s,ascending=False); a=g.groupby(s,sort=False)[['event','cg_min']].transform('mean').to_numpy()
    c.append(np.concatenate([np.zeros((1,2)),a.cumsum(0)],axis=0)[ks])
   v=np.sum(c,axis=0)/z[['event','cg_min']].sum().to_numpy()
   a=np.trapezoid(v,np.arange(21)/20,axis=0)
   rg.append((name,period,m,len(n),len(z),z[['target','airport']].drop_duplicates().shape[0],z.event.sum(),K[:,10].sum(),*v[10],*a))
s=pd.DataFrame(rg,columns='subset period method origins candidates unique_airport_days delayed_days reviewed_at_10pct day_capture_at_10pct minute_capture_at_10pct day_area_0_20 minute_area_0_20'.split())
s.to_csv(o/'robustness.csv',index=False)
print(s[(s.subset=='lead_1_7')&(s.period=='all')].to_string(index=False))
base=s[(s.period=='all')&s.subset.str.startswith('omit')].pivot(index='subset',columns='method',values=['day_area_0_20','minute_area_0_20'])
for key in ['day_area_0_20','minute_area_0_20']:
 a=base[key]['dlinear +State']-base[key]['dlinear Minimal'];print('omit-one State minus Minimal',key,a.min(),a.max())
print(d.groupby(['period','nop_class']).agg(n=('event','size'),positive=('event','sum'),minutes=('cg_min','sum')).to_string())
print('artifact sizes',[(p.name,p.stat().st_size) for p in sorted(o.glob('*')) if p.is_file()])
