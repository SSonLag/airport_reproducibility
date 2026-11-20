#!/usr/bin/env python3
"""Separate monthly and weekday bar-chart alternatives, full 2016–2025."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';m=pd.read_csv(O/'data/monthly_profiles.csv');s=pd.read_csv(O/'data/S01a_month_profiles_mean_median.csv').sort_values('weekday');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':240} if ext=='png' else {}))
 plt.close(fig)
fig,ax=plt.subplots(figsize=(13,5.2),layout='constrained');width=.075;x=np.arange(12);colors=[]
for years,cmap in [(range(2016,2020),'Blues'),(range(2020,2022),'Reds'),(range(2022,2026),'Greens')]:colors.extend(plt.get_cmap(cmap)(np.linspace(.48,.9,len(years))))
for i,(year,c) in enumerate(zip(range(2016,2026),colors)):
 z=m[m.year==year].sort_values('month');assert len(z)==12;ax.bar(x+(i-4.5)*width,z.normalized_mean_daily_movements,width=width,color=c,label=str(year),edgecolor='white',linewidth=.15)
ax.axhline(1,c='.4',lw=.8,ls=':');ax.set(xticks=x,xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],ylabel='Daily movements / annual mean',xlabel='Month',ylim=(0,2.2));ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=10,frameon=False,fontsize=9);save(fig,'annual_seasonality_bars_2016_2025')
m.to_csv(O/'data/annual_seasonality_bars_2016_2025.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');x=np.arange(7);width=.34;errs=np.vstack([s['mean']-s.mean_ci_low,s.mean_ci_high-s['mean']]);assert (errs>=0).all()
ax.bar(x-width/2,s['mean'],width,color='#2369A0',label='Mean (95% CI)',yerr=errs,error_kw=dict(ecolor='#164B73',capsize=3,lw=1));ax.bar(x+width/2,s['median'],width,color='#9FC0D9',label='Median');ax.axhline(1,c='.4',ls=':',lw=.8);ax.set(xticks=x,xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],ylabel='Daily movements / monthly mean',xlabel='Day of week',ylim=(0,1.2));ax.legend(loc='lower left',frameon=False);ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True);save(fig,'weekday_mean_median_bars_2016_2025');s.to_csv(O/'data/weekday_mean_median_bars_2016_2025.csv',index=False)
(O/'temporal_bar_chart_notes.md').write_text('''# 時間パターンの棒グラフ

## Annual seasonal pattern

annual_seasonality_bars_2016_2025: 2016–2025年の10年すべて（2020・2021年を含む）。月ごとに10本の棒を並べた。各月の日平均運航量÷同年の年間日平均。月間合計ではない。既存monthly_profiles.csvの値を保持。

## Day-of-week pattern

weekday_mean_median_bars_2016_2025: 現行左パネルと同じMean・Medianを棒で表示。Meanの誤差棒は保存済み20,000回の年単位bootstrapによる曜日別95%区間。12か月の正規化曜日プロフィルを等加重で要約した値であり、生の日次運航量の中央値ではない。

両図とも棒の基準は0、点線は正規化値1。原稿は変更していない。
'''.replace('# 時間パターンの棒グラフ','# 시간 패턴 바 차트').replace('2016–2025年の10年すべて（2020・2021年を含む）。月ごとに10本の棒を並べた。各月の日平均運航量÷同年の年間日平均。月間合計ではない。既存monthly_profiles.csvの値を保持。','2016–2025년 전체 10개 연도(2020·2021 포함). 월마다 연도별 막대 10개를 표시했다. 각 월 일평균÷해당 연도 전체 일평균이며 기존 monthly_profiles.csv 수치를 유지했다.').replace('現行左パネルと同じMean・Medianを棒で表示。Meanの誤差棒は保存済み20,000回の年単位bootstrapによる曜日別95%区間。12か月の正規化曜日プロフィルを等加重で要約した値であり、生の日次運航量の中央値ではない。','현재 왼쪽 패널과 같은 Mean·Median을 막대로 표시했다. Mean 오차막대는 저장된 연도 단위 bootstrap 20,000회의 요일별 95% 구간이다. 12개월 정규화 요일 프로필을 동일 가중치로 요약했으며 일별 원자료의 중앙값과는 다르다.').replace('両図とも棒の基準は0、点線は正規化値1。原稿は変更していない。','두 그림 모두 막대는 0에서 시작하며 점선은 정규화값 1이다. 기존 원고는 변경하지 않았다.'))
shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';mf=json.loads(p.read_text());mf['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(mf,ensure_ascii=False,indent=2)+'\n');print('Created annual and weekday bar charts, all ten years included.')
