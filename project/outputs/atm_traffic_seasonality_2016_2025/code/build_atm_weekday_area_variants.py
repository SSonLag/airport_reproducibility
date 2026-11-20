#!/usr/bin/env python3
"""Weekday-only area alternatives; descriptive year ranges, not confidence bands."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import hashlib,json,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';w=pd.read_csv(O/'data/weekday_profiles.csv')
G=[('Pre-COVID',2016,2019,'#357ba3'),('COVID',2020,2021,'#ba5147'),('Post-COVID',2022,2025,'#49885a')];X=np.arange(7);L=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];rows=[]
for name,start,end,c in G:
 for weekday,z in w[w.year.between(start,end)].groupby('weekday'):
  v=z.normalized_mean_daily_movements
  rows.append(dict(period=name,weekday=weekday,years=len(v),mean=v.mean(),minimum=v.min(),maximum=v.max(),departure_from_one=v.mean()-1))
s=pd.DataFrame(rows);s.to_csv(O/'data/weekday_period_ranges.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
ylo=np.floor(s.minimum.min()*100)/100-.01;yhi=np.ceil(s.maximum.max()*100)/100+.01
records=[]
def axes(ax,delta=False):
 ax.axhline(0 if delta else 1,c='.4',lw=.8,ls=':');ax.set(xticks=X,xticklabels=L,xlim=(0,6),ylim=(ylo-1,yhi-1) if delta else (ylo,yhi),ylabel='Departure from annual mean' if delta else 'Mean daily movements / annual mean');ax.grid(axis='y',alpha=.12)
def save(fig,name,description):
 for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig);records.append((name,description))
# Overlay ranges.
fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
for name,start,end,c in G:
 z=s[s.period==name];ax.fill_between(X,z.minimum,z.maximum,color=c,alpha=.15,lw=0);ax.plot(X,z['mean'],color=c,alpha=.4,lw=1.4,marker='o',ms=3,label=f'{name} ({start}–{end})')
overall=w.groupby('weekday').normalized_mean_daily_movements.mean().reindex(X)
pd.DataFrame({'weekday':X,'years':10,'mean_normalized_daily_movements':overall.to_numpy()}).to_csv(O/'data/weekday_all_years_profile.csv',index=False)
ax.plot(X,overall.to_numpy(),color='black',lw=2.2,ls='-',marker='o',ms=3.5,label='All years (2016–2025)',zorder=5)
axes(ax);ax.legend(frameon=False,fontsize=9,loc='lower left');save(fig,'D01_overlaid_year_ranges','세 시기의 평균선과 연도별 최소–최대 영역, 그리고 2016–2025년 전체 평균선(검정)을 표시한다. 전체 평균도 10개 연도에 동일 가중치를 적용한다. 음영이 겹치는 구간은 읽기 어려울 수 있다.')
# Small multiples same axes.
fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained',sharey=True)
for ax,(name,start,end,c) in zip(axs,G):
 z=s[s.period==name];ax.fill_between(X,z.minimum,z.maximum,color=c,alpha=.22,lw=0);ax.plot(X,z['mean'],color=c,lw=1.8,marker='o',ms=3);axes(ax);ax.set_title(f'{name} ({start}–{end})')
for ax in axs[1:]:ax.set_ylabel('')
save(fig,'D02_faceted_year_ranges','추천: 시기별 패널에 평균선과 연도별 최소–최대 영역을 표시한다. 공통 y축으로 모양과 변동 폭을 함께 비교한다.')
# Areas from normalized baseline, separate panels.
fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained',sharey=True)
for ax,(name,start,end,c) in zip(axs,G):
 z=s[s.period==name];ax.fill_between(X,1,z['mean'],color=c,alpha=.32,lw=0);ax.plot(X,z['mean'],color=c,lw=1.3);axes(ax);ax.set_title(f'{name} ({start}–{end})')
for ax in axs[1:]:ax.set_ylabel('')
save(fig,'D03_faceted_baseline_areas','연평균 기준선 1과 시기별 평균 프로필 사이를 채운다. 음영은 평균 대비 차이를 나타내며 연도 간 범위가 아니다.')
# Three departure areas, vertical rows, same range.
fig,axs=plt.subplots(3,1,figsize=(8,6.8),layout='constrained',sharex=True,sharey=True)
for ax,(name,start,end,c) in zip(axs,G):
 z=s[s.period==name];ax.fill_between(X,0,z.departure_from_one,color=c,alpha=.38,lw=0);ax.plot(X,z.departure_from_one,color=c,lw=1.2);axes(ax,delta=True);ax.set_title(f'{name} ({start}–{end})',loc='left',fontsize=10)
save(fig,'D04_stacked_departure_areas','세로로 분리한 영역 그림이다. 값은 정규화 프로필−1이며, 0 위·아래로 연평균 대비 높고 낮음을 표시한다. 누적 합산한 stacked area가 아니다.')
# No mean curves: categorical ranges and means; weekday interpolation avoided.
fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained',sharey=True)
for ax,(name,start,end,c) in zip(axs,G):
 z=s[s.period==name]
 ax.bar(X,z.maximum-z.minimum,bottom=z.minimum,width=.6,color=c,alpha=.25,edgecolor='none');ax.scatter(X,z['mean'],color=c,s=26,zorder=3);axes(ax);ax.set_title(f'{name} ({start}–{end})')
for ax in axs[1:]:ax.set_ylabel('')
save(fig,'D05_categorical_range_blocks','요일별 최소–최대 범위를 분리된 사각 영역, 평균을 점으로 표시한다. 요일 사이의 연속 보간을 줄이는 대안이다.')
md=['# Day-of-week 영역 그림 비교','','공통 기간: Pre-COVID 2016–2019 / COVID 2020–2021 / Post-COVID 2022–2025. 기존 71개 공항의 연도별 정규화 요일 프로필을 사용했다. 시기 평균은 연도 동일 가중치다.','','## 버전','']
for name,description in records:md += [f'### {name}','',f'[PNG](png/{name}.png) · [PDF](pdf/{name}.pdf)','',description,'']
md += ['## 추천과 해석','','- D02는 겹침 없이 평균 패턴과 연도 간 변동을 함께 보여주므로 우선 추천한다. 선보다 채운 영역 자체를 강조하려면 D03이 간결하다.','- D01·D02·D05의 범위는 요일마다 연도별 값의 최소–최대다. 신뢰구간이나 표준오차가 아니다. COVID는 2개 연도, 다른 시기는 각각 4개 연도이므로 범위의 폭을 통계적 안정성 순위로 해석하지 않는다.','- 최소·최대 경계는 요일마다 다른 연도에서 나올 수 있다.','- D03·D04의 음영은 평균과 기준선의 차이다. 범위 음영과 구분한다.','- 영역과 선의 요일 사이 연결은 읽기를 돕기 위한 표현이다. 요일은 7개 범주이며 D05는 범주성을 유지한다.','- 세 시기는 서로 더해지는 구성요소가 아니므로 누적 면적 그림은 만들지 않았다.','- 원고는 수정하지 않았다.','','기반 CSV: data/weekday_period_ranges.csv. 원래 연도별 값: data/weekday_profiles.csv. 생성 코드: code/build_atm_weekday_area_variants.py.','']
(O/'weekday_area_notes.md').write_text('\n'.join(md));shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Created five weekday-only PDF/PNG alternatives.')
