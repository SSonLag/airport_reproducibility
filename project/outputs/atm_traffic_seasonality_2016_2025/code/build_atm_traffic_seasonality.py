#!/usr/bin/env python3
"""Descriptive profiles of observed sample-airport traffic, 2016–2025."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';SOURCE=R/'outputs/atm_feedback3_accuracy_review_20261116/saved_checks/raw_panel_used.npz';H=R/'outputs/prospective_atm_selected_12_combined/hierarchy.npz'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 for sub in ['pdf','png','data','code','tex']:(O/sub).mkdir(parents=True,exist_ok=True)
 with np.load(SOURCE,allow_pickle=False) as z:panel={k:z[k] for k in z.files}
 with np.load(H,allow_pickle=False) as z:
  for k in ['nodes','levels','bottom_indices','summing_matrix','dates']:assert np.array_equal(panel[k],z[k]),k
 dates=pd.DatetimeIndex(panel['dates']);idx=panel['bottom_indices'];assert len(idx)==71
 values=panel['values'];assert np.isfinite(values).all() and (values>=0).all();total=values[:,idx].sum(axis=1)
 totalidx=np.flatnonzero(panel['levels']=='europe');assert len(totalidx)==1;assert np.array_equal(total,values[:,totalidx[0]])
 mask=(dates>='2016-01-01')&(dates<='2025-12-31');d=pd.DataFrame({'date':dates[mask],'total_movements':total[mask]})
 assert pd.DatetimeIndex(d.date).equals(pd.date_range('2016-01-01','2025-12-31'))
 d['year']=d.date.dt.year;d['weekday']=d.date.dt.dayofweek;d['month']=d.date.dt.month
 annual=d.groupby('year').total_movements.agg(['mean','sum','count']).rename(columns={'mean':'annual_mean_daily_movements','sum':'annual_total_movements','count':'days'})
 d=d.join(annual.annual_mean_daily_movements,on='year');d['normalized_daily_movements']=d.total_movements/d.annual_mean_daily_movements
 tables={}
 for name,key in [('weekday','weekday'),('monthly','month')]:
  t=d.groupby(['year',key]).agg(mean_daily_movements=('total_movements','mean'),days=('total_movements','size')).reset_index().join(annual.annual_mean_daily_movements,on='year');t['normalized_mean_daily_movements']=t.mean_daily_movements/t.annual_mean_daily_movements
  for year,z in t.groupby('year'):assert np.isclose(np.average(z.normalized_mean_daily_movements,weights=z.days),1)
  tables[name]=t;t.to_csv(O/'data'/f'{name}_profiles.csv',index=False)
 annual.to_csv(O/'data/annual_summary.csv');d.to_csv(O/'data/daily_total_2016_2025.csv',index=False)
 pd.DataFrame({'airport':panel['nodes'][idx]}).to_csv(O/'data/airports.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 years=list(range(2016,2026));colors={};styles={}
 for yy,cmap in [(range(2016,2020),'Blues'),(range(2020,2022),'Reds'),(range(2022,2026),'Greens')]:
  for y,c in zip(yy,plt.get_cmap(cmap)(np.linspace(.48,.9,len(yy)))):colors[y]=c;styles[y]='--' if y in [2020,2021] else '-'
 labels={'weekday':['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],'monthly':['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']};keys={'weekday':'weekday','monthly':'month'}
 def line(ax,name):
  for year in years:
   z=tables[name][tables[name].year==year];ax.plot(np.arange(len(z)),z.normalized_mean_daily_movements,color=colors[year],ls=styles[year],lw=1.5,marker='o',ms=2.5,label=str(year))
  ax.axhline(1,color='.45',lw=.7,ls=':');ax.set(xticks=range(len(labels[name])),xticklabels=labels[name],ylabel='Mean daily movements / annual mean');ax.grid(axis='y',alpha=.15)
 def heat(ax,name):
  z=tables[name].pivot(index='year',columns=keys[name],values='normalized_mean_daily_movements');extent=max(abs(z.to_numpy().min()-1),abs(z.to_numpy().max()-1));im=ax.imshow(z,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=1-extent,vcenter=1,vmax=1+extent),aspect='auto');ax.set(xticks=range(len(labels[name])),xticklabels=labels[name],yticks=range(10),yticklabels=years,ylabel='Year');cb=ax.figure.colorbar(im,ax=ax,pad=.025,fraction=.045);cb.set_label('Mean daily movements / annual mean')
 records=[]
 for name,methods in [('S01_line_profiles',['line','line']),('S02_heatmap_profiles',['heat','heat']),('S03_weekday_heatmap_monthly_lines',['heat','line'])]:
  fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
  for ax,key,method,title in zip(axs,['weekday','monthly'],methods,['(a) Day-of-week pattern','(b) Annual seasonal pattern']):
   (line if method=='line' else heat)(ax,key);ax.set_title(title)
  if 'line' in methods:
   ax=axs[methods.index('line')];handles,ls=ax.get_legend_handles_labels();fig.legend(handles,ls,loc='outside lower center',ncol=10,frameon=False,fontsize=8)
  for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
  plt.close(fig);records.append(name)
 caption='Temporal patterns in daily IFR arrivals and departures aggregated across the 71 sample airports, 2016--2025. (a) Day-of-week profiles. (b) Monthly profiles. Each group mean is divided by the corresponding annual mean daily movements.'
 for name in records:(O/'tex'/f'{name}.tex').write_text('\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{figures/'+name+'.pdf}\n\\caption{'+caption+'}\n\\label{fig:traffic-seasonality}\n\\end{figure}\n')
 text='''# 曜日・季節パターン
'''
 text='''# 요일·월별 운항량 패턴 (2016–2025)

## 산출물

| 파일 | 구성 | 용도 |
|---|---|---|
| S01_line_profiles | 요일·월별 모두 연도별 line plot | 선의 중첩과 연도별 곡선 비교 |
| S02_heatmap_profiles | 요일·월별 모두 연도×범주 heatmap | 연도별 패턴의 위치와 강도 비교 |
| S03_weekday_heatmap_monthly_lines | 요일 heatmap + 월별 line plot | 본문 우선 검토안 |

각 버전은 pdf/와 png/에 저장했다. tex/는 선택한 한 버전만 삽입하기 위한 독립 TeX 예시다. 현재 원고는 수정하지 않았다.

## 계산

1. 기존 실험과 동일한 71개 공항의 FLT_TOT_1 관측값을 날짜별로 합산한다.
2. 각 연도의 모든 날짜로 연간 일평균을 계산한다.
3. 요일별 또는 월별 일평균을 해당 연도의 연간 일평균으로 나눈다. 1은 연평균 수준이다.
4. 월별 값은 월 운항량 합계가 아닌 월별 **일평균**이다. 요일별 값도 관측일 수에 맞춘 평균이다.

공항별 정규화값의 단순평균이 아니라, 같은 공항 표본을 합산한 Total의 패턴이다. 연도 정규화로 연도 간 절대 규모 차이가 제거되므로 팬데믹의 전체 운항량 감소는 annual_summary.csv와 함께 읽는다.

## 시각화

- 2016–2019: 파란 계열, 2020–2021: 붉은 계열·점선, 2022–2025: 초록 계열.
- Heatmap의 색 중심은 1이다. 요일·월별 패널은 변동 폭이 달라 각각의 색 범위를 쓰며 색상 막대를 표시했다.
- 월별 line plot은 월 순서에 따른 계절적 윤곽을 보여준다.
- 전체 10개 연도는 데이터 특성을 기술하는 범위다. 입력 길이를 선택하거나 최적화하는 근거로 사용하지 않았다.

## 3.1 문장 후보

Daily airport movements exhibit recurring day-of-week and annual seasonal patterns over 2016--2025 (Figure~\\ref{fig:traffic-seasonality}). Panel (a) compares year-specific weekday profiles, and panel (b) shows monthly mean daily movements. Both are normalized by the corresponding annual mean. The forecasting task uses a 364-day (52-week) input window to provide approximately one year of historical context with weekday alignment, followed by a 28-day (four-week) forecast horizon.

## 재현과 검증

- data/daily_total_2016_2025.csv: 일별 표본 총계·연간 평균·정규화값.
- data/weekday_profiles.csv, monthly_profiles.csv: 그림의 정확한 값·관측일 수.
- data/annual_summary.csv: 연간 일평균·합계·관측일 수.
- data/airports.csv: 고정 공항 표본.
- code/build_atm_traffic_seasonality.py: 생성 코드.
- 원본 패널의 공항·날짜·계층 행렬을 기존 실험 메타데이터와 대조했다. 결측·음수·날짜 누락이 없고, 공항 합계와 저장된 Total 관측값이 일치함을 검증했다.
- 요일·월별 정규화값을 관측일 수로 가중평균하면 연도마다 1임을 검증했다.
- 기존 실험 결과와 원고는 수정하지 않았고 논문 전체 컴파일은 수행하지 않았다.
'''
 (O/'figure_notes.md').write_text(text);shutil.copyfile(__file__,O/'code'/Path(__file__).name)
 manifest=dict(source=[dict(path=str(p),sha256=sha(p)) for p in [SOURCE,H]],definition='group mean of daily sample total divided by annual daily mean',period=['2016-01-01','2025-12-31'],airports=71,days=len(d),checks=dict(complete_dates=True,total_matches_airport_sum=True,weighted_normalized_mean_one=True),artifacts=[dict(path=str(p.resolve()),sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='manifest.json'])
 (O/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(output=str(O),days=len(d),figures=records)))
if __name__=='__main__':main()
