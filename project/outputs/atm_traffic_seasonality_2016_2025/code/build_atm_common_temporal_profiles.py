#!/usr/bin/env python3
"""Across-year medians and IQRs of annually normalized weekday/monthly profiles."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout='constrained');sources=[]
for ax,kind,key,title,labels in zip(axs,['weekday','monthly'],['weekday','month'],['Day-of-week profile','Annual seasonal profile'],[['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']]):
 source=O/'data'/f'{kind}_profiles.csv';sources.append(source);d=pd.read_csv(source);assert set(d.year)==set(range(2016,2026));assert not d.duplicated(['year',key]).any();assert np.allclose(d.mean_daily_movements/d.annual_mean_daily_movements,d.normalized_mean_daily_movements)
 rows=[]
 for category,z in d.groupby(key):
  assert len(z)==10;q=z.normalized_mean_daily_movements.quantile([.25,.5,.75]);rows.append({key:int(category),'years':10,'q1':q.loc[.25],'median':q.loc[.5],'q3':q.loc[.75],'iqr':q.loc[.75]-q.loc[.25]})
 s=pd.DataFrame(rows);s.to_csv(O/'data'/f'common_{kind}_across_year_median_iqr.csv',index=False);x=np.arange(len(s));ax.fill_between(x,s.q1,s.q3,color='#83ADD0',alpha=.35,lw=0,label='Across-year Q1–Q3');ax.plot(x,s['median'],color='#2369A0',lw=1.8,marker='o',ms=3.5,label='Across-year median');ax.axhline(1,c='.45',lw=.7,ls=':');ax.set(title=title,xticks=x,xticklabels=labels,xlim=(-.25,len(s)-.75),ylabel='Daily movements / annual mean');ax.grid(axis='y',alpha=.12);ax.legend(loc='lower left',frameon=False,fontsize=8)
name='common_temporal_profiles_across_year_median_iqr_2016_2025'
for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
plt.close(fig)
(O/'common_temporal_profiles_notes.md').write_text('''# 연도 간 공통 시간 패턴: 중앙값과 IQR

사용자 제시 정의를 적용했다. 2016–2025년 모든 10개 연도(2020·2021 포함), 동일한 71개 공항 합계.

- 요일: 각 연도의 요일별 일평균÷해당 연도 전체 일평균. 이후 같은 요일에 대해 10개 연도 값의 중앙값·Q1·Q3를 계산.
- 월: Z[a,m] = 해당 연도·월 일평균÷해당 연도 전체 일평균. 이후 같은 월에 대해 10개 연도 값의 중앙값·Q1·Q3를 계산.
- 연도별로 같은 가중치를 적용하며 pandas 기본 선형 보간 분위수 사용.
- 실선은 중앙값, 음영은 Q1–Q3다. IQR 폭은 Q3−Q1이며 신뢰구간이 아니다. 각 요일·월의 분위수를 별도로 계산하므로 중앙값 선이 특정 한 연도의 프로필일 필요는 없다.
- 이전 전체 10년 일평균 기준 정규화 및 월평균 기준 요일 정규화와 계산 정의가 다르다. 이번 두 패널은 모두 연도별 일평균을 분모로 사용한다.
- 원고 그림은 변경하지 않았으며 Figure 2(a) 등의 번호를 그림에 넣지 않았다.

Caption candidate: Common temporal profiles of movements at the 71 sample airports, 2016--2025. Weekday and monthly mean daily movements are normalized by the corresponding annual mean. Lines show medians across the ten years; shaded bands show the 25th–75th percentiles across years.
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(name)
