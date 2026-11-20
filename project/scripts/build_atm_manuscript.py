#!/usr/bin/env python3
"""Create the ATM manuscript tree from frozen experiment and analysis outputs."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/airport-atm-mpl')
from pathlib import Path
import hashlib
import json
import shutil
import re
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/paper_ATM'
DATA=ROOT/'outputs/airport_conditions_2026-11-05'
NAMES={'seasonal_naive_364':'Seasonal-364','seasonal_naive_7':'Seasonal-7',
       'dlinear':'DLinear','olinear':'OLinear','resnet18':'ResNet-18','resnet50':'ResNet-50',
       'nlinear':'NLinear','linear':'Linear','timemixer':'TimeMixer','lstm':'LSTM',
       'autoformer':'Autoformer','arima':'ARIMA','sarima_auto_weekly':'SARIMA',
       'ets_ana_weekly':'ETS','ridge':'Ridge','lasso':'Lasso','xgboost':'XGBoost','lightgbm':'LightGBM'}


def write(rel,content):
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content.strip()+'\n')


def esc(x):
    return str(x).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


TABLE_CAPTIONS = {'01_airport_accuracy': '공항 수준 WAPE(\\%)', '02_level_accuracy': '계층 수준별 WAPE(\\%)', '03_airport_effects': '공항별 MinT-S 효과', '04_size': '규모별 MinT-S 효과', '05_annual_seasonality': '연간 계절성별 MinT-S 효과', '06_irregularity': '불규칙성별 MinT-S 효과', '07_conditions': '운항량 조건별 WAPE(\\%)', '08_tail': '고운항량일의 오차 분포', '09_weekly': '예측 주차별 총량 WAPE(\\%)', '10_intervals': '블록 길이별 정확도 차이와 95\\% 구간', '11_daily_leads': '예측 시차별 WAPE(\\%)', '12_bias_negative': '공항 수준 편향과 음수 예측', 'a_corrected': '전체 계층 수준별 WAPE(\\%)', 'a_covariance': '공분산 추정 결과', 'a_historical_core': '사후 실험의 공항 WAPE(\\%)', 'a_historical_other': '사후 실험의 보정 방법별 WAPE(\\%)', 'a_historical_state': '사후 실험의 State WAPE(\\%)', 'a_historical_region': '사후 실험의 Region WAPE(\\%)', 'a_historical_europe': '사후 실험의 Europe WAPE(\\%)', 'literature_scope': '실증 연구의 예측 대상과 시간척도'}


def tex_table(filename,caption,label,frame,headers,note='',digits=3):
    caption=TABLE_CAPTIONS.get(filename,caption)
    headers=[h.replace('$\\Delta$WAPE','$\\Delta$WAPE(\\%p)') if h=='$\\Delta$WAPE' else h for h in headers]
    rows=[]
    for row in frame.itertuples(index=False,name=None):
        cells=[]
        for x in row:
            if isinstance(x,(float,np.floating)):
                if not np.isfinite(x):cells.append('--');continue
                if abs(x)<.5*10**(-digits):x=0.
                cells.append(f'{x:.{digits}f}')
            else:cells.append(esc(NAMES.get(x,x) if isinstance(x,str) else x))
        rows.append(' & '.join(cells)+r' \\')
    content=r'''\begin{table}[htbp]
\centering
\caption{CAPTION}
\label{LABEL}
\small
\fitbox{\begin{tabular}{SPEC}
\toprule
HEADER \\
\midrule
ROWS
\bottomrule
\end{tabular}}
NOTE
\end{table}'''.replace('CAPTION',caption).replace('LABEL',label).replace('SPEC','l'+'r'*(len(headers)-1)).replace('HEADER',' & '.join(headers)).replace('ROWS','\n'.join(rows)).replace('NOTE','')
    write('tables/'+filename+'.tex',content)


def tables():
    def read(n):return pd.read_csv(DATA/(n+'.csv'))
    l=read('level_metrics');p=l[l.study.eq('corrected_4')]
    core=p[p.level.eq('airport')].pivot(index='model',columns='method',values='wape_pct').reset_index()
    tex_table('01_airport_accuracy','누출 수정 재실험의 공항 수준 WAPE(\%)','tab:accuracy',core[['model','Base','Bottom-Up','OLS','WLS','MinT-S']],['모형','Base','BU','OLS','WLS','MinT-S'],'원형 Base 정보조건이며 잔차·경제정보 확장은 포함하지 않는다. 낮을수록 좋다.')
    level=p[p.method.isin(['Base','Bottom-Up','MinT-S'])].pivot(index=['model','level'],columns='method',values='wape_pct').reset_index()
    tex_table('02_level_accuracy','계층 수준별 WAPE(\%)','tab:levels',level[['model','level','Base','Bottom-Up','MinT-S']],['모형','수준','Base','BU','MinT-S'],'Europe은 표본 71개 공항의 운항량 합계다. State·Region은 각 수준의 pooled WAPE다.')
    a=read('airport_effect_summary');a=a[a.study.eq('corrected_4')&a.method.eq('MinT-S')]
    tex_table('03_airport_effects','MinT-S 적용 후 공항별 효과 분포','tab:effects',a[['model','improved_airports','worsened_airports','unchanged_airports','median_delta_pp','q25_delta_pp','q75_delta_pp']],['모형','개선','악화','동일','중앙값','Q25','Q75'],'분포는 공항별 $\Delta$WAPE(\%p)이며 음수가 개선이다. $10^{-8}$\%p 이내는 동일로 분류했다.')
    g=read('feature_groups');g=g[g.study.eq('corrected_4')&g.method.eq('MinT-S')&g.model.ne('seasonal_naive_364')]
    for n,f,cap in [('04','size','공항 규모'),('05','annual_seasonality','연간 계절성'),('06','irregularity','불규칙성')]:
        a=g[g.feature.eq(f)]
        tex_table(n+'_'+f,cap+'별 MinT-S 효과','tab:'+f,a[['model','group','airports','delta_wape_pp','worsened_airports']],['모형','그룹','공항 수','$\Delta$WAPE','악화 수'],'low/middle/high는 과거 특성값의 3분위다. $\Delta$WAPE는 그룹 pooled 오차의 차이(\%p)이며 개별 공항 차이의 평균이 아니다.')
    o=read('operational_conditions');o=o[o.study.eq('corrected_4')&o.lead.eq('all')]
    a=o[o.method.eq('MinT-S')&o.model.ne('seasonal_naive_364')]
    tex_table('07_conditions','운항량 조건별 MinT-S 성능과 과소·과대예측 성분','tab:conditions',a[['model','condition','wape_pct','delta_wape_pp','under_pct','over_pct']],['모형','조건','WAPE','$\Delta$WAPE','과소','과대'],'all은 전체, historic\_high는 과거 P90 초과 대상일, other는 나머지다. WAPE·과소·과대는 \%, 차이는 \%p다.')
    a=o[o.condition.eq('historic_high')&o.method.isin(['Base','MinT-S'])]
    tex_table('08_tail','고운항량일의 큰 오차','tab:tail',a[['model','method','ae_p95','severe_error_pct']],['모형','방법','절대오차 P95','큰 오차 비율(\%)'],'절대오차는 운항 횟수다. 큰 오차는 공항별 2018--2019 평균 운항량의 20\%를 초과하는 절대오차이며 실제 수용량 기준이 아니다.')
    w=read('weekly_totals');w=w[w.study.eq('corrected_4')&w.method.eq('MinT-S')]
    tex_table('09_weekly','MinT-S의 예측 주차별 7일 총량 정확도','tab:weekly',w[['model','lead','wape_pct','delta_wape_pp']],['모형','예측일','총량 WAPE(\%)','$\Delta$WAPE(\%p)'],'매 원점에서 7일 실제값과 예측값을 각각 합산한 뒤 오차를 계산했다.')
    c=read('bootstrap_intervals');c=c[c.model.ne('seasonal_naive_364')]
    tex_table('10_intervals','시간 블록 길이별 전체 WAPE 차이의 개별 95\% 구간','tab:intervals',c[c.condition.eq('all')][['model','block_origins','delta_wape_pp','ci_low_pp','ci_high_pp']],['모형','블록 원점 수','$\Delta$WAPE','하한','상한'],'단위 \%p, 고정 예측의 circular moving block 재표집 4,000회다. 동시 신뢰구간이 아니며 모형 재학습 불확실성을 포함하지 않는다.')
    tex_table('a_corrected','수정 재실험의 전체 수준·고정 방법 WAPE(\%)','tab:full-corrected',p.pivot(index=['model','level'],columns='method',values='wape_pct').reset_index()[['model','level','Base','Bottom-Up','OLS','WLS','MinT-S']],['모형','수준','Base','BU','OLS','WLS','MinT-S'])
    old=pd.read_csv(ROOT/'outputs/resnet_extension_cuda_2026-11-02/overall_metrics.csv')
    old=old[~old.method.str.startswith('Test-best')].pivot(index='model',columns='method',values='test_wape_pct').reset_index()
    tex_table('a_historical_core','Test 적합 기반 기존 18개 모형: 공항 WAPE(\%)','tab:historical',old[['model','Base','Bottom-Up','OLS','WLS','MinT-S']],['모형','Base','BU','OLS','WLS','MinT-S'],'독립된 미래 보정 성능이 아닌 사후 비교다. 본문 수정 재실험과 예측·추정 조건이 다르다.')
    tex_table('a_historical_other','Test 적합 기반 기존 18개 모형: 추가 보정 방법','tab:historical-other',old[['model','TDGSA','TDGSF','TDFP','NSeries','LR8','LR16','LR32']],['모형','TDGSA','TDGSF','TDFP','NSeries','LR8','LR16','LR32'],'단위 WAPE(\%). Test-best 및 선택기법 결과는 제외했다.')
    ol=pd.read_csv(ROOT/'outputs/resnet_extension_cuda_2026-11-02/level_metrics.csv')
    for lev in ['state','region','europe']:
        a=ol[ol.level.eq(lev)&ol.method.isin(['Base','Bottom-Up','OLS','WLS','MinT-S'])].pivot(index='model',columns='method',values='test_wape_pct').reset_index()
        tex_table('a_historical_'+lev,'기존 18개 모형의 '+lev+' 수준 WAPE(\%)','tab:historical-'+lev,a[['model','Base','Bottom-Up','OLS','WLS','MinT-S']],['모형','Base','BU','OLS','WLS','MinT-S'],'Test 오차 적합 기반 참고 결과다. 전체 11개 방법의 수준별 값은 동봉 CSV에 보존했다.')
    r=read('reexperiment_covariance')
    tex_table('a_covariance','2022년 원형 Base 오차의 공분산 진단','tab:covariance',r[['model','samples','shrinkage_intensity','condition_number','floored_nodes','jitter']],['모형','표본','축소 강도','조건수','분산 바닥','jitter'],'조건수는 원 단위 공분산의 값으로 단독으로 정확도나 구현 오류를 판단하는 지표가 아니다.',digits=4)
    daily=read('operational_conditions')
    daily=daily[daily.study.eq('corrected_4')&daily.method.eq('MinT-S')&daily.condition.eq('all')&daily.lead.ne('all')]
    tex_table('11_daily_leads','시차 구간별 일별 예측의 Base와 MinT-S 정확도','tab:daily-leads',daily[['model','lead','base_wape_pct','wape_pct','delta_wape_pp']],['모형','예측일','Base','MinT-S','$\\Delta$WAPE'],'Base·MinT-S는 WAPE(\\%), 차이는 \\%p다. 각 구간의 일별 오차를 합산하며, 7일 총량을 먼저 합산하는 Table~\\ref{tab:weekly}와 구분한다.')
    bias=p[p.level.eq('airport')&p.method.isin(['Base','MinT-S'])]
    tex_table('12_bias_negative','공항 수준의 부호 있는 평균 오차와 음수 예측','tab:bias-negative',bias[['model','method','bias_pct','negative_pct']],['모형','방법','운항량 대비 편향(\\%)','음수 비율(\\%)'],'편향은 $100\\sum(\\hat y-y)/\\sum y$이며 음수가 과소예측 방향이다. 개별 예측이 음수인 비율은 공항의 모든 원점·시차 예측에 대해 계산한다. 편향은 절대오차와 다르다.',digits=4)


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(8,3.3));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
    boxes=[(.2,2.45,2.8,.95,'Past data (2016--2021)\nFit four base forecasters'),(3.6,2.45,2.8,.95,'OOS errors (2022)\nEstimate fixed W and P'),(7.0,2.45,2.8,.95,'Sequential Test\n2023--2026 Q1'),(.2,.35,2.8,1.0,'Airport features\nSize: 2016--2021\nOther features: 2018--2019'),(3.6,.35,2.8,1.0,'Reconcile saved forecasts\nBase / BU / OLS / WLS / MinT-S'),(7.,.35,2.8,1.,'Evaluate\nLevels, airports, high-volume\nconditions and weekly totals')]
    for x,y,w,hh,txt in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,hh,boxstyle='round,pad=0.08',facecolor='#edf3f8',edgecolor='#477694'));ax.text(x+w/2,y+hh/2,txt,ha='center',va='center',fontsize=8)
    for a,b in [((3.05,2.9),(3.45,2.9)),((6.45,2.9),(6.85,2.9)),((8.4,2.35),(8.4,1.5)),((8.2,2.3),(6.2,1.5)),((6.45,.85),(6.85,.85))]:ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#364f60'})
    ax.annotate('',xy=(5,1.5),xytext=(5,2.3),arrowprops={'arrowstyle':'->','color':'#364f60'})
    # Features stratify the evaluation; they are not inputs to reconciliation.
    ax.plot([3.05,3.25,3.25,8.4,8.4],[.85,.85,.05,.05,.2],color='#364f60',lw=1)
    ax.annotate('',xy=(8.4,.25),xytext=(8.4,.15),arrowprops={'arrowstyle':'->','color':'#364f60'})
    fig.savefig(DEST/'figures/workflow.pdf',bbox_inches='tight');plt.close(fig)
    n=pd.read_csv(DATA/'node_effects.csv');n=n[n.study.eq('corrected_4')&n.method.eq('MinT-S')]
    mods=['seasonal_naive_364','dlinear','olinear','resnet18']
    fig,ax=plt.subplots(figsize=(6.3,3.5),layout='constrained')
    ax.boxplot([n[n.model.eq(m)].delta_wape_pp for m in mods],tick_labels=[NAMES[m] for m in mods]);ax.axhline(0,color='#666',lw=.8)
    ax.set_ylabel('MinT-S minus Base WAPE (pp)');ax.set_title('Effects across 71 airports',fontsize=11)
    fig.savefig(DEST/'figures/airport_effects.pdf');fig.savefig(DEST/'figures/airport_effects.png',dpi=170);plt.close(fig)
    o=pd.read_csv(DATA/'operational_conditions.csv');o=o[o.study.eq('corrected_4')&o.method.eq('MinT-S')&o.lead.eq('all')]
    fig,ax=plt.subplots(figsize=(6.3,3.5),layout='constrained')
    x=np.arange(4)
    for offset,cond,lab,col in [(-.18,'historic_high','Historical high-volume','#386f9c'),(.18,'other','Other days','#d5964d')]:
        a=o[o.condition.eq(cond)].set_index('model').loc[mods];ax.bar(x+offset,a.delta_wape_pp,width=.34,label=lab,color=col)
    ax.set_xticks(x,[NAMES[m] for m in mods]);ax.axhline(0,color='#666',lw=.8);ax.set_ylabel('Pooled WAPE change (pp)');ax.legend(fontsize=9)
    fig.savefig(DEST/'figures/operating_conditions.pdf');fig.savefig(DEST/'figures/operating_conditions.png',dpi=170);plt.close(fig)


FILES={
'elsarticle-template-harv.tex':r'''\documentclass[preprint,12pt,authoryear]{elsarticle}
\usepackage{kotex}
\setmainhangulfont[BoldFont=UnBatangBold.ttf,ItalicFont=UnBatang.ttf,BoldItalicFont=UnBatangBold.ttf]{UnBatang.ttf}
\usepackage{amsmath,amssymb,graphicx,booktabs,tabularx,longtable,caption}
\DeclareMathSizes{10}{10}{8}{6}
\newcommand{\url}[1]{\begingroup\rmfamily\normalsize\expandafter\paperurlchars\detokenize{#1}\paperurlend\endgroup}
\def\paperurlchars#1{\ifx#1\paperurlend\let\papernext\relax\else#1\allowbreak\let\papernext\paperurlchars\fi\papernext}
\setlength{\emergencystretch}{3em}
\captionsetup[table]{format=plain,labelfont=bf,labelsep=newline,justification=raggedright,singlelinecheck=false,position=top}
\newsavebox{\papertablebox}
\newcommand{\fitbox}[1]{\sbox{\papertablebox}{#1}\ifdim\wd\papertablebox>\linewidth\resizebox{\linewidth}{!}{\usebox{\papertablebox}}\else\usebox{\papertablebox}\fi}
\graphicspath{{figures/}}
\begin{document}
\begin{frontmatter}
\title{Hierarchical Airport Movement Forecasts for Air Traffic Management: Coherence, Accuracy, and Operating Conditions}
\author{}
\begin{abstract}
본 연구는 항공교통관리의 다계층 계획을 배경으로 공항 운항량 예측의 집계 정합성과 수준별 정확도를 평가한다. EUROCONTROL의 일별 IFR 출발·도착 운항량으로 71개 공항, 27개 국가, 4개 지역 및 표본 전체의 103개 노드를 구성했다. 대표 4개 기본모형은 2021년 말까지 학습하고, 2022년 외부표본 오차로 계층 보정행렬을 추정한 뒤 2023년 이후 166개 원점에서 28일 예측을 평가했다. MinT-S 적용 후 공항 WAPE는 DLinear에서 7.344\%에서 7.101\%로 낮아졌지만 21개 공항에서는 악화했고, OLinear에서는 8.482\%에서 8.582\%로 높아졌다. ResNet-18은 26.337\%에서 22.252\%로 낮아졌다. DLinear의 과거 고운항량 기준 초과일 개선은 1.330\%p로 전체 개선 0.243\%p보다 컸다. 공항 규모·계절성·불규칙성과 보정 효과의 관계는 모형별로 달랐으며, 과소예측 감소가 전체 절대오차 감소로 이어지지 않는 사례도 관찰됐다. 이 결과는 다계층 운항량 전망의 정확도를 공항별 효과와 운영 조건에 따라 평가할 필요성을 보여준다.
\end{abstract}
\begin{keyword}
Air traffic management \sep Airport movements \sep Hierarchical forecasting \sep Forecast reconciliation \sep Operating conditions
\end{keyword}
\end{frontmatter}
\input{sections/01_introduction}
\input{sections/02_literature_review/20_literature_review}
\input{sections/03_method/30_method}
\input{sections/04_experiment/40_experiment}
\input{sections/05_results/50_results}
\input{sections/06_discussion}
\input{sections/07_conclusion}
\input{sections/appendix/_0_appendix}
\clearpage
\begingroup\small
\bibliographystyle{elsarticle-harv}
\bibliography{cas-refs}
\endgroup
\end{document}''',
'sections/01_introduction.tex':r'''\section{Introduction}
\label{sec:introduction}
실제 항공운영에서 교통량 전망은 앞으로 필요한 수용량을 판단하고 공항과 공역의 운영 준비를 조정하는 데 사용된다. 항공교통관리(Air Traffic Management; ATM)의 과제는 이러한 판단을 개별 공항과 네트워크 수준에서 연결하는 것이다. EUROCONTROL의 네트워크 운영계획(Network Operations Plan; NOP)은 공항과 지역관제센터(Area Control Centre; ACC)의 예상 교통 수요와 가용 수용량을 함께 검토한다. 매주 갱신되는 NOP Rolling Seasonal Plan은 향후 8주의 일별 예상 수요에 대응하도록 공항과 공역의 수용량을 조율하는 계획이다 \citep{eurocontrolNOP}. 교통량 예측은 이 과정에서 어디에 어느 정도의 운영 부담이 예상되는지 판단하는 기초 정보가 된다.

이러한 계획은 공항과 네트워크에서 각각 완결되지 않는다. SESAR의 공항 운영계획(Airport Operations Plan; AOP)은 항공사, 지상조업, 관제, 기상 및 공항운영 주체의 정보를 종합하며, NOP와의 연계는 공항의 자원 관리와 교통 수요·목표 시간의 조정을 네트워크 계획으로 연결한다 \citep{sesarAOP}. 유럽연합의 2019/123 시행규정도 NOP의 구성에 네트워크·ACC·주요 공항의 교통량 전망과 수용량 요구를 포함하고, 공항 및 항행서비스 제공자의 계획을 NOP와 연계하도록 기술한다 \citep{eu2019network}. 따라서 여러 수준의 전망이 같은 운영 상황을 설명할 수 있는지는 공항과 네트워크의 계획을 함께 해석하는 데 중요한 문제다.

수요와 수용량을 조정하는 관점에서 전망의 불일치는 계획의 전제를 다르게 만든다. 같은 대상과 기간에 대해 광역 전망은 운항 증가를 예상하지만 공항별 전망의 합에는 그 증가가 반영되지 않는다면, 두 수준에서 판단하는 예상 운영 부담이 달라진다. 공항별 준비 수준을 상위 총량과 대조하거나 광역 교통 증가가 어느 공항에 집중되는지 검토하기 위해서는 총량과 공항별 구성이 연결돼야 한다. 동시에 서로 일치하는 전망이라도 실제 운항량을 크게 벗어나면 필요한 운영 규모를 판단하는 정보로서 가치가 제한된다. 즉, 다계층 계획에 사용할 교통량 전망에는 정합성과 예측 정확도가 함께 요구된다. 

계층적 정합성(hierarchical coherence)은 집계 관계를 갖는 전망에서 이 요구를 구체화한다. 동일한 공항 집합·기간·운항량 정의에 대해 공항별 예측의 합과 상위 예측이 일치하면, 광역 총량과 공항별 구성을 같은 수치 기준으로 해석할 수 있다 \citep{hyndman2021fpp,athanasopoulos2024review}. 계층 보정(forecast reconciliation)은 독립적으로 생성한 여러 수준의 예측을 이러한 집계 관계에 맞게 결합한다. 다만 공항 예측을 합산하는 Bottom-Up과 상위 예측까지 사용하는 보정은 모두 정합성을 확보하면서도 서로 다른 정확도를 보일 수 있다. MinT(minimum trace)의 오차 분산 최소화 성질도 모든 개별 공항의 정확도 개선을 보장하지 않는다 \citep{wickramasuriya2019mint}. 따라서 운영계획에 필요한 일관된 전망을 구성할 때 어떤 수준과 공항에서 정확도가 개선되거나 악화하는지 별도 검증이 필요하다.

이 문제는 실제 공항 자료에서 검토해야 한다. 유럽 공항의 도착 과정 예측과 시간별 공항 처리량 연구는 운항 스케줄과 기상 등 운영 조건을 다루며, 브라질의 월별 여객 계층 예측은 기본모형에 따라 보정 방법의 성능이 달라질 수 있음을 보여준다 \citep{lancia2020,feng2024,calixto2026}. 이들 연구는 서로 다른 예측 대상과 시간 단위를 다룬다. 일별 운항량의 다계층 전망에서는 전체 평균과 함께 공항별·운항량 조건별 효과를 살펴볼 필요가 있다. 본 연구는 일별 운항량에서 보정 효과의 수준별 차이와 공항 특성·운항량 조건에 따른 차이를 검토한다.

본 연구는 세 가지 연구 질문을 검토한다. 첫째(RQ1), 계층 보정에 따른 정확도 변화는 공항·국가·지역·표본 전체 수준에서 어떻게 다른가? 둘째(RQ2), 공항 예측을 유지하는 Bottom-Up과 비교할 때 전체 계층 예측을 결합하는 보정의 평균 효과와 개별 공항의 개선·악화 분포는 어떠한가? 셋째(RQ3), 이러한 효과는 공항 특성, 예측 시차 및 운항량 조건에 따라 어떻게 달라지는가?

이를 위해 EUROCONTROL이 제공하는 계기비행규칙(instrument flight rules; IFR)에 따른 일별 출발·도착 운항량을 이용해 71개 공항, 27개 국가, 4개 지역 및 표본 전체의 103개 노드를 구성한다 \citep{eurocontrolTraffic}. 주 분석에서는 네 대표 기본모형에 Bottom-Up, 최소제곱(ordinary least squares; OLS), 가중 최소제곱(weighted least squares; WLS), 축소 공분산을 사용하는 MinT-S를 적용해 비교한다. 기본모형의 학습은 2021년 말까지, 보정행렬의 추정은 2022년 외부표본 오차로 제한하고, 확정한 모형과 보정행렬을 2023년 이후 예측에 적용한다. 

본 연구의 기여는 다음과 같다.
\begin{itemize}
  \item \textbf{정합적인 다계층 운항량 전망을 구성할 때의 정확도 평가.}
  총량과 공항별 구성이 일치하는 전망을 제공한다는 요구 아래, 평가 이전에 추정한 고정 보정행렬로 기본모형·보정 방법별 성능을 비교하고 공항과 상위 집계 수준의 정확도 변화를 제시한다.
  \item \textbf{공항별 보정 효과의 이질성에 대한 분석.}
  전체 pooled 오차와 개별 공항의 개선·악화 분포를 함께 제시하고, 규모·계절성·불규칙성 및 국가 내 다른 공항과의 동조성에 따른 차이를 분석한다.
  \item \textbf{계획 관련 조건과 오차 방향을 반영한 평가.}
  과거 고운항량 기준 초과일의 과소·과대예측, 큰 오차 및 주간 총량을 비교하여, 평균 정확도 변화와 함께 해석해야 할 예측 특성을 제시한다.
\end{itemize}

본 연구는 표본 공항의 출발·도착 횟수를 지리적으로 집계한 4계층에서 계획을 위한 운항량 전망을 평가한다.''',
'sections/02_literature_review/20_literature_review.tex':r'''\section{Literature Review}
\label{sec:literature}
본 장은 실제 운영계획에서 교통 전망을 사용하는 방식, 공항 교통량의 실증 예측 연구, 계층 보정의 원리와 항공 분야 적용을 검토한다. 예측 대상과 시간척도를 구분해 본 연구의 일별 운항량 실험이 다루는 범위를 정리한다.
\input{sections/02_literature_review/21_multilevel_planning}
\input{sections/02_literature_review/22_forecasting_models}
\input{sections/02_literature_review/23_forecast_reconciliation}
\input{sections/02_literature_review/24_empirical_position}''',
'sections/02_literature_review/21_multilevel_planning.tex':r'''\subsection{Traffic Forecasts in Operational Planning}
EUROCONTROL이 2026년 10월 30일 공개한 NOP Rolling Seasonal Plan은 350개 항공사, 68개 ACC, 55개 공항 및 43개 국가의 정보를 통합하고 향후 8주를 대상으로 매주 갱신된다. 계획의 역할은 일별 예상 교통 수요에 대응할 수 있도록 공항과 공역의 수용량을 관계자들과 조정하는 것이다 \citep{eurocontrolNOP}. 

이러한 연계의 제도적 구성은 2019/123 시행규정의 제9조와 부속서 VI에 제시돼 있다. 부속서 VI의 NOP 양식은 네트워크, 항행서비스 제공자와 ACC, 주요 공항의 교통 전망 및 수용량 요구를 함께 다룬다. ACC에 대해서는 교통 변화 시나리오별 필요 수용량과 관제 구역의 운영 구성 정보를, 공항에 대해서는 교통 전망과 활주로 구성별 수용량, 현재·예상 출발 및 도착 정보를 포함한다 \citep{eu2019network}. 교통 전망은 각 주체의 처리 능력과 대조되는 계획 정보다.

AOP는 개별 공항의 공동 운영계획으로 여러 운영 주체의 정보를 종합한다. 계획 진행과 실제 운영의 차이를 모니터링하고 정보를 갱신하며, NOP와의 통합은 자원 관리와 교통 수요·목표 시간 조정을 더 넓은 네트워크와 연계한다 \citep{sesarAOP}. 이 구조에서 전망의 정합성과 정확도는 관계자들이 예상 운영 부담을 함께 해석하기 위한 정보 요건으로 볼 수 있다. 운영계획의 연계는 교통량과 함께 시간·경로·수용량을 조정하는 과정이다.''',
'sections/02_literature_review/22_forecasting_models.tex':r'''\subsection{Empirical Airport Traffic Forecasting}
공항 예측 문헌은 같은 항공 교통을 다루더라도 목표 변수와 시간척도가 다르다. \citet{lancia2020}는 유럽 주요 8개 공항의 도착 자료를 이용해 비동질 Poisson 과정과 사전 스케줄을 반영한 확률 도착 과정을 비교했다. 이 연구는 도착 흐름의 통계적 성질을 재현하는 데 스케줄 기반 접근이 유용함을 보여준다. 분석 대상은 도착 과정이며 본 연구의 일별 출발·도착 합계와 구분된다.

\citet{feng2024}는 애틀랜타 공항의 시간별 운영 처리량을 대상으로 항공기 궤적과 대류성 기상 정보를 결합한 다중 분기 합성곱 모형을 평가했다. 이 실증은 실제 처리량을 과거 운항 패턴만이 아니라 기상과 교통 흐름의 조건에 연결해 분석한다는 점에서 중요하다. 

공항 간 관계를 모형 내부에서 학습하는 접근도 있다. \citet{huang2025}는 중국 35개 공항의 2016년 시간별 자료를 이용해 향후 4시간의 도착량을 예측했다. 비행 스케줄과 소요시간에 기반한 그래프 및 동적 관계를 결합하고 실제 ATFM 자료에서 예측 성능을 평가했다. 이 접근에서 그래프는 공항 간 상호작용을 표현한다. 그래프 기반 예측은 공항 간 관계를 모형화하고, 계층 보정은 상·하위 예측의 집계 관계를 조정한다.

이들 연구는 도착 과정, 기상에 따른 실현 처리량, 공항 네트워크의 도착량을 분석한다. 본 연구의 대상은 일별 출발·도착 횟수와 그 지리적 집계다.''',
'sections/02_literature_review/23_forecast_reconciliation.tex':r'''\subsection{Coherent Forecasts and Aviation Applications}
집계 관계를 갖는 여러 시계열에서 계층 예측은 각 수준의 전망을 동시에 제공하는 문제다. \citet{athanasopoulos2024review}는 정합성을 집계 제약의 충족으로 정의하고 계층 보정의 방법과 응용을 정리한다. Bottom-Up은 최하위 예측을 합산하고, 전체 수준을 사용하는 보정은 독립적으로 생성한 전망을 공통 제약 아래 결합한다. 이 구분은 총량과 공항별 전망을 함께 사용할 때 어떤 예측 정보를 유지하거나 수정하는지 판단하는 데 중요하다.

\citet{wickramasuriya2019mint}는 예측 오차 공분산을 이용하는 MinT를 제안하고 모의실험과 호주 관광 자료에서 평가했다. 오차의 불편성 등을 전제한 전체 공분산 trace 최소화는 개별 공항의 정확도가 반드시 개선된다는 명제와 다르다. 따라서 정합성 달성은 구조적 확인으로, 수준별·공항별 정확도는 별도의 실증 결과로 제시해야 한다.

항공 분야의 직접 적용으로 \citet{calixto2026}는 브라질의 월별 유상여객 자료에 두 가지 3계층 구조를 구성하고 ETS와 SARIMA 기본 예측에 여러 보정을 적용했다. 주요 분석은 2000--2019년 자료를 사용하며 국가·지역·주 또는 국내·국제 구분과 출발 지역을 집계한다. 기본모형에 따라 유리한 보정 방법이 달라지는 결과는 항공 자료에서도 방법의 효과를 일률적으로 가정할 수 없음을 보여준다. 이 논문은 온라인 공개된 연구로 2027년 1월 권호에 배정돼 있다.

이 선행연구의 대상은 월별 여객 수요다. 본 연구는 일별 공항 운항 횟수의 28일 예측을 대상으로 보정 효과의 공항별 분포와 운항량 조건에 따른 차이를 검토한다.''',
'sections/02_literature_review/24_empirical_position.tex':r'''\subsection{Position of the Present Empirical Study}
Table~\ref{tab:literature-scope}는 주요 실증 연구와 본 연구의 대상을 구분한다. 공항 간 관계를 활용한 기본 예측과 집계 제약을 적용하는 사후 보정, 여객 수요와 운항 횟수, 시간별·월별·일별 과업의 차이를 기준으로 정리했다.
\input{tables/literature_scope}

이 비교에서 본 연구가 다루는 문제는 세 가지로 좁혀진다. 첫째, 같은 일별 운항량을 공항·국가·지역·표본 전체에서 전망할 때 정합성 확보에 따른 수준별 정확도 변화를 평가한다. 둘째, 동일한 4계층에서 공항 예측을 보존하는 Bottom-Up과 전체 계층 정보를 사용하는 보정을 비교해 평균 효과와 개별 공항의 개선·악화를 구분한다. 셋째, 과거 자료로 정의한 공항 특성과 운항량 조건에서 효과가 달라지는지 검토한다. 

주 분석은 Seasonal-364, DLinear, OLinear, ResNet-18의 네 기본모형이다. 네 모형은 계절 참조, 분해 기반 선형 예측, 직교 변환 기반 예측, 1차원 합성곱 잔차 신경망의 대표 사례이며 그 방법적 원출처는 각각 \citet{hyndman2021fpp,zeng2023,yue2025olinear,he2016resnet}에 둔다.  보정 통계량은 평가 이전 오차에서 추정하고 이후 예측에 고정 적용한다.''',
'tables/literature_scope.tex':r'''\begin{table}[htbp]
\centering
\caption{실증 연구의 예측 대상과 시간척도}
\label{tab:literature-scope}
\small
\begin{tabularx}{\textwidth}{@{}p{.22\textwidth}XXX@{}}
\toprule
연구 & 실증 대상 & 시간·예측 과업 & 본 연구와의 구분 \\
\midrule
\citet{lancia2020} & 유럽 8개 공항 도착 자료 & 도착 과정 모형 비교 & 스케줄·도착 과정과 일별 집계의 차이 \\
\citet{feng2024} & 애틀랜타 공항 처리량 & 시간별 처리량 예측 & 기상·궤적 입력과 공항 단위 실증 \\
\citet{huang2025} & 중국 35개 공항 도착량 & 시간별 자료, 향후 4시간 & 공항 연결망 학습과 집계 보정의 차이 \\
\citet{calixto2026} & 브라질 유상여객, 2000--2019년 & 월별 3계층 예측·보정 & 여객 수요와 일별 공항 운항량의 차이 \\
본 연구 & 유럽 표본 71개 공항 출발·도착 횟수 & 일별 4계층, 28일 예측 & 과거 오차 기반 보정과 공항·조건별 평가 \\
\bottomrule
\end{tabularx}
\end{table}''',
'sections/03_method/30_method.tex':r'''\section{Method}
\label{sec:method}
전체 절차는 기본 예측 생성, 과거 외부표본 오차를 이용한 고정 계층 보정, 공항 특성·운항량 조건별 평가로 구성된다. Figure~\ref{fig:workflow}는 예측·추정과 평가의 시간 분리를 나타낸다.
\begin{figure}[htbp]
\centering\includegraphics[width=\textwidth]{workflow.pdf}
\caption{연구 절차}
\label{fig:workflow}
\end{figure}
\input{sections/03_method/31_hierarchical_forecasts}
\input{sections/03_method/32_reconciliation}
\input{sections/03_method/33_condition_analysis}''',
'sections/03_method/31_hierarchical_forecasts.tex':r'''\subsection{Hierarchical Movement Forecasts}
공항 관측 벡터를 $\boldsymbol b_t\in\mathbb R^{m}$, 전체 노드 관측 벡터를 $\boldsymbol y_t\in\mathbb R^{n}$이라 하면 집계 관계는
\begin{equation}
\boldsymbol y_t=S\boldsymbol b_t,\qquad S\in\{0,1\}^{n\times m}
\label{eq:aggregation}
\end{equation}
이다. 본 연구에서 $m=71$, $n=103$이다. 예측 원점 $o$는 마지막 입력 관측일, $h$는 1--28일의 예측 시차다. 기본 예측 $\hat{\boldsymbol y}_{o,h}$는 그 원점까지 관측된 364일을 입력으로 생성하며 식~\eqref{eq:aggregation}을 만족할 필요가 없다.

각 계층의 다변량 시계열에 모형을 따로 적용하고 같은 노드 순서로 결합한다. 세 seed를 사용하는 학습 기반 모형은 seed 2021·2022·2023 예측을 평균한다. 기본모형의 출력을 Base로 표기한다. 핵심 표기는 Appendix~\ref{app:notation}에 정리했다.''',
'sections/03_method/32_reconciliation.tex':r'''\subsection{Fixed Forecast Reconciliation}
Bottom-Up(BU)은 공항 노드를 추출하는 행렬 $J$를 사용해 $\tilde{\boldsymbol y}_{o,h}=SJ\hat{\boldsymbol y}_{o,h}$로 구성한다. 따라서 공항 예측을 바꾸지 않고 상위 수준을 합산한다. 나머지 투영 보정은
\begin{equation}
\tilde{\boldsymbol y}_{o,h}=P\hat{\boldsymbol y}_{o,h},\qquad
P=S(S^{\top}W^{-1}S)^{-1}S^{\top}W^{-1}
\label{eq:projection}
\end{equation}
으로 표현한다. OLS는 $W=I$, WLS는 오차 분산의 대각행렬을 사용한다. MinT-S는 표본 공분산 $C$와 대각 target을 결합해
\begin{equation}
W=(1-\delta)C+\delta\operatorname{diag}(C),\qquad 0\le\delta\le1
\label{eq:shrinkage}
\end{equation}
을 사용한다 \citep{wickramasuriya2019mint}. 구현은 명시적 역행렬보다 선형계 풀이를 사용하며, 작은 분산과 특이성에 대한 수치 처리를 기록한다.

주 분석의 $C$와 축소 강도 $\delta$는 2022년 고정 기본모형의 외부표본 1일 시차 오차에서 추정한다. $W_h\approx k_hW_1$ 근사에서는 양의 스칼라 $k_h$가 식~\eqref{eq:projection}에서 상쇄되므로 모든 시차에 같은 $P$를 적용한다. 표본 공분산은 48개 오차 벡터의 평균을 제거한 뒤 외적 합을 표본 수 48로 나누어 계산한다. 축소 강도는 이 오차의 표준화 상관 구조에서 해석적 추정식으로 구하며, Test 정확도로 탐색하지 않는다. 2023년 이후 정답으로 행렬을 갱신하지 않는다. $PS=S$를 수치 검산하여 집계 부분공간의 보존을 확인한다.

공분산은 평균을 제거한 오차의 변동성을 추정한다. 보정값은 추가 절단 처리 없이 평가하고, Base와 MinT-S의 평균 편향 및 음수 비율을 Table~\ref{tab:bias-negative}에 제시한다.''',
'sections/03_method/33_condition_analysis.tex':r'''\subsection{Airport Features and Planning-oriented Errors}
공항 특성은 평가 이전 관측으로 정의한다. 규모는 2016--2021년 평균 운항량이다. 연간·주간 계절성과 불규칙성은 2018--2019년 자료에 절편, 선형 추세, 월 및 요일 지시변수를 적용해 계산한다. 월·요일 효과의 범위를 해당 공항 평균으로 나눈 값을 계절성, 잔차 표준편차를 평균으로 나눈 값을 불규칙성으로 사용한다. 참조 기간은 코로나 이전인 2018--2019년으로 설정했다.

국가 동조성은 해당 공항을 제외한 소속 국가 표본 공항 합계와의 잔차 상관이다.  국가 내 표본 공항이 하나뿐인 경우는 정의하지 않는다. 실제 표본에서는 16개 공항이 이에 해당해 동조성 분석의 유효 공항은 55개다. 국가 내 비중은 소속 국가의 표본 운항량 중 해당 공항의 비중이다. 각 특성의 공항별 3분위 그룹과 연속 순위상관을 함께 사용한다.

운영 관점의 사후 조건은 공항별 2018--2019년 운항량의 90분위수를 넘는 실제 대상일로 정의한다.  오차 $e=y-\hat y$를 사용해
\begin{equation}
U=100\frac{\sum\max(e,0)}{\sum y},\quad
O=100\frac{\sum\max(-e,0)}{\sum y},\quad
\mathrm{WAPE}=U+O
\label{eq:directional}
\end{equation}
로 과소·과대 성분을 분리한다. 합산은 동일한 평가 조건에 속한 관측에 대해 수행한다. 큰 오차는 공항별 참조 평균 운항량의 20\%를 초과하는 절대오차로 정의한다. 절대오차 P95는 같은 조건의 원점·시차·공항 예측을 풀링한 분위수이며 규모에 영향을 받는다. 따라서 참조 평균으로 정규화한 P95도 동봉 자료에 보존한다. 부호 있는 평균 편향은 $100\sum(\hat y-y)/\sum y=O-U$로 계산한다. 음수 비율은 전체 공항 예측 중 음수인 값의 비중이다. 마지막으로 각 발행 원점의 1--7·8--14·15--21·22--28일 실제값과 예측값을 각각 합산해 주간 총량 오차를 평가한다.''',
'sections/04_experiment/40_experiment.tex':r'''\section{Experimental Design}
\label{sec:experiment}
\input{sections/04_experiment/41_data_and_temporal_design}
\input{sections/04_experiment/42_models_and_comparisons}
\input{sections/04_experiment/43_evaluation}''',
'sections/04_experiment/41_data_and_temporal_design.tex':r'''\subsection{Data and Temporal Design}
예측 대상은 EUROCONTROL의 공항별 IFR 출발·도착 운항 횟수 합계인 \texttt{FLT\_TOT\_1}이다 \citep{eurocontrolTraffic}. 2016년 1월 1일--2026년 3월 31일 자료에서 기존 완비 표본 71개 공항을 유지했다. 27개 State와 4개 Region, 표본 전체 Europe으로 103개 노드를 구성한다.  Europe은 표본 71개 공항의 출발·도착 횟수 합계다.

주 분석은 기본모형의 최종 학습을 2021년 말에 종료한다. 학습 중 조기종료에 쓰는 내부 검증도 학습 마감 이전 자료로 제한하고, 신경망의 최종 학습에서는 2021년 10월 2일까지를 내부 학습에, 이후 12월 31일까지를 내부 검증에 사용해 epoch 수를 정한다. 이후 해당 epoch 수로 2021년 말까지의 자료에 다시 적합한다. 표준화 평균·표준편차와 OLinear의 직교 기저도 각 적합 단계의 과거 자료에서 추정한다. 2022년에는 이 모형을 고정해 외부표본 오차를 생성하고, 보정행렬을 확정한다. Table~\ref{tab:temporal}은 시간 분리를 제시한다.
\begin{table}[htbp]\centering
\caption{주 분석의 시간 분리}\label{tab:temporal}
\begin{tabularx}{\textwidth}{llX}\toprule
단계 & 기간 & 역할 \\\midrule
기본 학습·과거 검증 & 2016--2021 & 내부 검증 및 최종 기본모형 확정 \\
보정 추정 & 2022 & 고정 모형의 h=1 외부표본 오차로 $W,P$ 추정 \\
평가 & 2023--2026.03 & 고정 기본모형·고정 $P$의 순차 예측 평가 \\
\bottomrule\end{tabularx}
\end{table}
모형별 기본 설정은 한 가지씩 사용했다.

평가 원점은 7일 간격의 공통 격자로 정하고, 28개 정답이 모두 해당 구간 안에 들어오는 창만 사용한다. 원점 수는 166개이며 실제 평가 정답은 2023년 1월 2일--2026년 3월 29일이다. 입력 이력은 원점마다 관측된 값으로 갱신하되 모형 가중치와 $P$는 고정한다. 2026년은 부분연도다.''',
'sections/04_experiment/42_models_and_comparisons.tex':r'''\subsection{Base Models and Comparison Conditions}
주 비교는 Seasonal-364, DLinear, OLinear, ResNet-18이다. Seasonal-364는 364일 전 값을 이용하며, DLinear와 OLinear는 각각 분해 기반 선형 및 직교 변환 기반 예측을 사용한다 \citep{zeng2023,yue2025olinear}. ResNet-18은 BasicBlock [2,2,2,2]와 global average pooling, 28일 직접 예측 head를 사용하는 1차원 구현이다 \citep{he2016resnet}. 모든 학습 기반 모형은 네 계층별로 적합하며 3개 seed를 평균한다. 신경망은 표준화 운항량의 MSE 손실과 Adam을 사용하며 gradient norm은 1로 제한한다. 기본 학습률은 $10^{-4}$, 내부 검증의 최대 학습 길이는 100 epoch, patience는 10, batch는 32다. 최종 epoch 수는 과거 내부 검증에서 정한다. 네 계층과 세 seed의 12개 최종 적합 기록에서 선택된 epoch 범위는 DLinear 12--99, OLinear 2--24, ResNet-18 4--24였다. 

각 모형에서 Base와 BU·OLS·WLS·MinT-S를 모두 보고한다. Base는 보정 전 예측이고 BU는 공항 예측 보존 기준이다. 2022년 h=1 오차 벡터는 48개로 103차원보다 적으므로 축소 공분산 진단도 함께 확인한다. 네 보정 방법을 고정해 평가한다.

기존 18개 모형의 사후 비교 결과는 \ref{app:historical}에 제시한다.''',
'sections/04_experiment/43_evaluation.tex':r'''\subsection{Metrics, Subgroups, and Uncertainty}
주 지표는 공항 수준 pooled weighted absolute percentage error(WAPE)다.
\begin{equation}
\begin{aligned}
\mathrm{WAPE}_{L}&=100\frac{\sum_{o,h,i\in L}|y_{o+h,i}-\hat y_{o,h,i}|}{\sum_{o,h,i\in L}|y_{o+h,i}|},\\
\Delta\mathrm{WAPE}_{L}&=\mathrm{WAPE}_{L}^{\mathrm{R}}-\mathrm{WAPE}_{L}^{\mathrm{B}}.
\end{aligned}
\label{eq:wape}
\end{equation}
$L$은 공항 집합 또는 하나의 계층 수준이다. 음의 차이가 개선이며 단위는 \%p다. 공항·국가·지역·표본 전체의 WAPE를 수준별로 계산한다. 공항별 개선·악화 수와 $\Delta$WAPE의 중앙값·사분위수, 식~\eqref{eq:directional}의 성분, 절대오차 P95, 음수 비율 및 주간 총량을 함께 보고한다.

규모 그룹은 과거 평균 168.225·401.358회를 경계로 24·23·24개 공항이다. 다른 유효 특성도 공항별 3분위로 구분한다. 국가 동조성은 55개 공항에서만 정의되며 나머지 16개를 별도 표시한다. 조건별 비교에는 동일한 관측 집합을 적용한다. 주 분석의 330,008개 발행 예측에서 고운항량 조건은 12.504\%이고, 날짜 중복을 제거한 83,993개 공항-날짜 중 비중은 12.387\%다. 표의 low/middle/high는 특성별 3분위, all/historic\_high/other는 전체·고운항량·나머지 조건이다. 공항별 $\Delta$WAPE의 절댓값이 $10^{-8}$\%p 이내이면 동일로 분류한다.

MinT-S와 Base의 차이에 대해 전체·고운항량·나머지 조건별 95\% 신뢰구간을 산출한다. 고정된 예측 쌍을 원점 단위 circular moving block으로 4,000회 재표집하며, 한 원점의 28개 시차와 모든 공항을 함께 유지한다. 블록 길이는 4·8·13개 주간 원점이다. 각 모형·조건의 개별 구간을 계산한다.''',
'sections/05_results/50_results.tex':r'''\section{Results}
\label{sec:results}
\input{sections/05_results/51_level_and_airport_accuracy}
\input{sections/05_results/52_airport_characteristics}
\input{sections/05_results/53_operating_conditions}''',
'sections/05_results/51_level_and_airport_accuracy.tex':r'''\subsection{Accuracy Across Levels and Airports}
Table~\ref{tab:accuracy}는 공항 수준 예측 정확도를 보여준다. DLinear는 MinT-S 적용 후 공항 WAPE가 7.344\%에서 7.101\%로 약 0.243\%p 낮아졌다. 반면 OLinear는 8.482\%에서 8.582\%로 약 0.100\%p 높아졌다. ResNet-18은 26.337\%에서 22.252\%로 낮아졌지만 최종 공항 WAPE는 DLinear보다 높다. Seasonal-364의 기본 예측은 이미 정합적이며 투영 보정에 따른 변화가 없다.
\input{tables/01_airport_accuracy}

Table~\ref{tab:levels}는 State·Region·Europe 결과를 구분한다. 정합성을 만족해도 수준별 정확도는 다르다. 특히 공항 예측을 바꾸지 않는 BU도 상위 예측을 공항 합계로 대체하므로 상위 오차를 바꾼다. ResNet-18은 공항 WAPE가 낮아져도 Europe에서는 12.716\%에서 16.448\%로 높아졌다. 보정 효과는 집계 수준에 따라 방향이 달랐다.
\input{tables/02_level_accuracy}

Table~\ref{tab:effects}와 Figure~\ref{fig:airport-effects}는 공항별 분포를 제시한다. DLinear는 50개에서 개선했지만 21개에서 악화했고, OLinear는 31개 개선·40개 악화였다. ResNet-18은 56개 개선·15개 악화였다. 개선과 악화가 같은 모형의 공항들에서 함께 나타났다.
\input{tables/03_airport_effects}

Table~\ref{tab:bias-negative}는 부호 있는 오차와 음수 예측을 보여준다. DLinear의 운항량 대비 평균 편향은 $-2.6244$\%에서 $-0.2540$\%로 변했고, MinT-S 이후 공항 예측의 0.0191\%가 음수였다. OLinear의 음수 비율은 0.0358\%에서 0.1024\%로 높아졌다. 
\input{tables/12_bias_negative}
\begin{figure}[htbp]\centering\includegraphics[width=.95\textwidth]{airport_effects.pdf}
\caption{공항별 보정 전후 WAPE 차이}\label{fig:airport-effects}\end{figure}

Table~\ref{tab:intervals}에서 DLinear 전체 차이의 구간은 블록 4개에서 $[-0.446,\allowbreak-0.031]$\%p였다. 블록 13개에서는 $[-0.469,\allowbreak0.007]$\%p로 0을 포함했다. OLinear는 세 길이 모두 0을 포함했다. ResNet-18의 구간은 세 블록 길이에서 모두 음수였다.
\input{tables/10_intervals}''',
'sections/05_results/52_airport_characteristics.tex':r'''\subsection{Airport Characteristics}
Table~\ref{tab:size}에서 DLinear는 세 규모 그룹 모두 pooled WAPE가 낮아졌지만 소형 24개 중 12개 공항에서는 악화했다. OLinear는 세 규모에서 소폭 높아졌고 소형 그룹의 증가가 더 컸다. ResNet-18은 대형 그룹에서 $-4.823$\%p로 개선 폭이 가장 컸다. 
\input{tables/04_size}

연간 계절성에 대한 관계는 모형별로 달랐다(Table~\ref{tab:annual_seasonality}). DLinear는 높은 계절성 그룹에서 $-0.416$\%p로 낮은 그룹의 $-0.089$\%p보다 개선 폭이 컸다. 반면 OLinear는 높은 그룹에서 $+0.547$\%p 악화했고 중간 그룹에서는 $-0.192$\%p 개선했다. 높은 계절성 그룹에서 DLinear와 OLinear의 효과는 반대 방향이었다.
\input{tables/05_annual_seasonality}

불규칙성별 결과도 단조롭지 않았다(Table~\ref{tab:irregularity}). ResNet-18은 낮은 그룹 $-5.310$\%p, 높은 그룹 $-1.110$\%p이며 높은 그룹에서 11개 공항이 악화했다. DLinear의 중간 그룹은 거의 변화가 없었다. 
\input{tables/06_irregularity}

국가 동조성과 공항별 $\Delta$WAPE의 Spearman 상관은 DLinear $-0.200$, OLinear $-0.381$, ResNet-18 $+0.173$이었다. ResNet-18은 불규칙성과 $+0.502$의 관계가 관찰됐다. 국가 동조성과 보정 효과의 관계는 모형별로 방향이 달랐다.''',
'sections/05_results/53_operating_conditions.tex':r'''\subsection{Forecast Horizons and Operating Conditions}
Table~\ref{tab:daily-leads}는 각 시차 구간의 일별 정확도를 비교한다. DLinear는 전체 기간 평균이 개선됐지만 1--7일에서는 6.028\%에서 6.250\%로 약 0.221\%p 악화했다. 22--28일에서는 8.510\%에서 7.812\%로 약 0.698\%p 개선했다. OLinear는 네 구간 모두 소폭 악화했고 ResNet-18은 모두 개선했다. DLinear의 개선은 중장기 시차에서 더 컸다.
\input{tables/11_daily_leads}

Table~\ref{tab:conditions}와 Figure~\ref{fig:conditions}에서 DLinear의 고운항량 조건 $\Delta$WAPE는 $-1.330$\%p로 나머지 조건의 $-0.098$\%p보다 개선 폭이 컸다. 고운항량 조건의 과소 성분은 7.401\%에서 5.132\%로 줄었지만 과대 성분은 0.459\%에서 1.397\%로 늘었다. 
\input{tables/07_conditions}
\begin{figure}[htbp]\centering\includegraphics[width=.95\textwidth]{operating_conditions.pdf}
\caption{운항량 조건별 WAPE 변화}\label{fig:conditions}\end{figure}

OLinear는 전체 WAPE가 높아져도 과소 성분은 6.463\%에서 5.798\%로 줄고 과대 성분은 2.019\%에서 2.784\%로 늘었다. 따라서 절대오차의 평균 변화와 방향별 오차 변화는 다른 정보를 제공한다. 

Table~\ref{tab:tail}에서 DLinear의 고운항량일 큰 오차 비율은 20.292\%에서 16.031\%로 줄었고 절대오차 P95도 89.246회에서 73.977회로 낮아졌다. ResNet-18은 큰 오차 비율이 낮아졌어도 95.272\%로 여전히 높았다. 
\input{tables/08_tail}

Table~\ref{tab:weekly}는 주간 총량을 평가한다. DLinear의 22--28일 총량 WAPE는 6.277\%로 Base보다 1.010\%p 낮았다. OLinear는 네 주간 구간 모두 소폭 높아졌다. 주간 총량에서는 일별 오차가 상쇄되면서 DLinear의 개선 폭이 커졌다.
\input{tables/09_weekly}''',
'sections/06_discussion.tex':r'''\section{Discussion}
\label{sec:discussion}
계층 보정의 효과는 기본모형, 집계 수준, 공항 및 예측 시차에 따라 달랐다. DLinear와 ResNet-18은 전체 공항 WAPE가 낮아졌지만 일부 공항에서는 악화했고, ResNet-18은 Europe 수준에서 오차가 커졌다. DLinear의 개선은 중장기 시차에 집중됐다. 이러한 결과는 정합성을 확보하는 과정에서 각 수준과 공항의 정확도를 함께 평가해야 함을 보여준다.

운영계획에 활용할 전망에서는 오차의 방향과 발생 조건도 중요하다. DLinear는 고운항량일의 과소예측을 줄였고, OLinear는 과소예측 감소와 과대예측 증가가 함께 나타났다. 공항별 처리 규모를 전망하는 목적에 따라 이 차이의 의미가 달라진다. 정합성은 총량과 공항별 구성을 연결하고, 조건별 정확도는 그 전망의 오차가 어디에서 발생하는지 보여준다.

본 분석은 네 대표 모형과 이미 검토한 평가 기간을 대상으로 한 탐색적 재분석이다. 2022년 공분산 추정에는 48개 오차 벡터를 사용했고, 고정 예측의 재표집 구간은 학습·추정 불확실성을 포함하지 않는다. 공항 특성과 큰 오차 기준의 민감도, 미사용 기간의 검증은 후속 과제다. 또한 지리적 운항량 집계에서 얻은 결과를 실제 공역·수용량 계획에 연결하려면 시간대별 수요와 운영 제약을 함께 평가해야 한다.''',
'sections/07_conclusion.tex':r'''\section{Conclusion}
본 연구는 다계층 공항 운항량 전망에서 계층 보정의 정확도 효과를 수준별·공항별·운항량 조건별로 평가했다. 과거 구간에서 보정행렬을 추정한 네 대표 모형에서 MinT-S는 DLinear와 ResNet-18의 전체 공항 WAPE를 낮췄고 OLinear에서는 높였다. 개선된 모형에서도 일부 공항은 악화했으며 공항 특성과 예측 시차에 따라 효과가 달랐다.

다계층 운항량 전망의 평가는 집계 정합성, 수준별 정확도, 공항별 효과 분포 및 오차 방향을 함께 다뤄야 한다. 이러한 평가를 통해 총량과 공항별 전망의 일관성을 확보하면서 운영 조건에 따른 예측 오차를 파악할 수 있다.''',
'sections/appendix/_0_appendix.tex':r'''\clearpage\appendix
\input{sections/appendix/_1_notation}
\input{sections/appendix/_2_corrected_results}
\input{sections/appendix/_3_historical_results}
\input{sections/appendix/_4_provenance}''',
'sections/appendix/_1_notation.tex':r'''\section{Notation and Supplementary Definitions}
\label{app:notation}
\noindent\begin{tabularx}{\textwidth}{lX}\toprule
기호 & 정의 \\\midrule
$\boldsymbol b_t,\boldsymbol y_t$ & 공항 및 전체 노드 관측 벡터 \\
$S,J$ & 합산행렬 및 공항 추출행렬 \\
$o,h$ & 마지막 입력 날짜 및 예측 시차 \\
$\hat{\boldsymbol y},\tilde{\boldsymbol y}$ & 기본 예측 및 계층 보정 예측 \\
$C,W,\delta$ & 중심화 표본 공분산, 보정 가중행렬, 축소 강도 \\
$P$ & 전체 시차에 공통 적용하는 고정 보정행렬 \\
$U,O$ & 과소예측·과대예측의 운항량 대비 성분 \\
$\Delta$WAPE & 보정 후 WAPE에서 Base WAPE를 뺀 \%p 차이 \\
\bottomrule\end{tabularx}

공항 특성 회귀는 참조 기간에서 $y_{t,i}=a_i+b_i t+\sum_{m=2}^{12}c_{i,m}\mathbb{1}(\mathrm{month}_t=m)+\sum_{d=1}^{6}q_{i,d}\mathbb{1}(\mathrm{weekday}_t=d)+r_{t,i}$로 적합한다. 생략한 월·요일의 효과를 0으로 포함한 계수 범위를 참조 평균으로 나누어 각각 계절성을 계산한다.  동조성에는 $r_{t,i}$와 같은 국가의 다른 표본 공항 잔차 합의 Pearson 상관을 사용한다. 특성과 공항별 효과의 관계는 Spearman 순위상관으로 기술한다.''',
'sections/appendix/_2_corrected_results.tex':r'''\section{Complete Corrected Results}
\setcounter{table}{0}
\label{app:corrected}
Table~\ref{tab:full-corrected}는 네 모형의 4개 수준과 5개 고정 조건을 모두 제시한다. Table~\ref{tab:covariance}는 2022년 원형 Base 오차의 저장 진단이다.
\input{tables/a_corrected}
\input{tables/a_covariance}
공분산 구현은 $C=R^{-1}\sum_{r=1}^{R}(e_r-\bar e)(e_r-\bar e)^{\top}$, $R=48$을 사용한다. 대각 분산의 하한은 $\tau=\max(10^{-10}\max_i C_{ii},10^{-10})$로 정하고, 축소 후 최소 고유값이 하한보다 작으면 대각 jitter를 더한다. 네 모형의 분산 하한 적용 노드 수와 추가 jitter는 모두 0이었다. 
\clearpage''',
'sections/appendix/_3_historical_results.tex':r'''\section{Retrospective Eighteen-model Benchmark}
\setcounter{table}{0}
\label{app:historical}
이 절은 Test 오차로 보정 통계량을 추정한 기존 실험의 참고 결과다. 기본모형은 Seasonal-7·364, ETS, SARIMA, ARIMA, Ridge, Lasso, XGBoost, LightGBM, Linear, NLinear, DLinear, OLinear, TimeMixer, LSTM, Autoformer, ResNet-18·50이다. 고정 보정은 BU, TDGSA, TDGSF, TDFP, OLS, WLS, MinT-S, NSeries, LR8·16·32다. 

이 사후 실험은 평가 구간의 오차로 보정 통계량을 추정했다. 평가 정답 범위는 2023-01-01--2026-03-28이다. 기본 학습과 공분산의 시차 규칙도 본문 실험과 다르다.
\input{tables/a_historical_core}
\input{tables/a_historical_other}
\clearpage
\input{tables/a_historical_state}
\input{tables/a_historical_region}
\input{tables/a_historical_europe}
\clearpage''',
'sections/appendix/_4_provenance.tex':r'''\section{Data and Code Availability}
\label{app:provenance}
EUROCONTROL의 공항 교통량 자료를 사용했다 \citep{eurocontrolTraffic}. 성능표와 조건별 분석의 원자료는 동봉한 \texttt{data/}의 CSV에 제공한다. \texttt{source\_manifest.json}에는 파일 출처와 해시를 기록했다. 재현 절차와 실행 설정은 프로젝트의 README에 정리했다.''',
}


def references():
    write('cas-refs.bib',"@article{wickramasuriya2019mint,\n  author    = {{Wickramasuriya}, Shanika L. and {Athanasopoulos}, George and {Hyndman}, Rob J.},\n  title     = {{Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization}},\n  journal   = {Journal of the American Statistical Association},\n  year      = {2019},\n  volume    = {114},\n  number    = {526},\n  pages     = {804--819},\n  doi       = {10.1080/01621459.2018.1448825},\n  url       = {https://doi.org/10.1080/01621459.2018.1448825}\n}\n\n@book{hyndman2021fpp,\n author = {Hyndman, Rob J. and Athanasopoulos, George},\n title = {Forecasting: Principles and Practice},\n edition = {3},\n year = {2021},\n publisher = {OTexts},\n address = {Melbourne, Australia},\n url = {https://otexts.com/fpp3/}\n}\n\n@inproceedings{zeng2023,\n  author    = {{Zeng}, Ailing and {Chen}, Muxi and {Zhang}, Lei and {Xu}, Qiang},\n  title     = {{Are Transformers Effective for Time Series Forecasting?}},\n  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},\n  year      = {2023},\n  volume    = {37},\n  number    = {9},\n  pages     = {11121--11128},\n  doi       = {10.1609/aaai.v37i9.26317},\n  url       = {https://doi.org/10.1609/aaai.v37i9.26317}\n}\n\n@inproceedings{yue2025olinear,\n  author    = {{Yue}, Wenzhen and {Liu}, Yong and {Wang}, Hao and {Li}, Haoxuan and {Ying}, Xianghua and {Guo}, Ruohao and {Xing}, Bowei and {Shi}, Ji},\n  title     = {{OLinear: A Linear Model for Time Series Forecasting in Orthogonally Transformed Domain}},\n  booktitle = {Advances in Neural Information Processing Systems},\n  year      = {2025},\n  pages     = {67394--67453},\n  volume    = {38},\n  doi       = {10.52202/085713-2025},\n  url       = {https://doi.org/10.52202/085713-2025}\n}\n\n@inproceedings{he2016resnet,\n  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},\n  title={{Deep Residual Learning for Image Recognition}},\n  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},\n  year={2016},\n  pages={770--778},\n  doi={10.1109/CVPR.2016.90},\n  url={https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html}\n}\n\n@misc{eurocontrolNOP,\nauthor={{EUROCONTROL}}, year={2026},\ntitle={European Network Operations Plan 2026 Rolling Seasonal Plan},\nurl={https://www.eurocontrol.int/publication/european-network-operations-plan-2026-rolling-seasonal-plan},\nnote={Edition 276, published 30 October 2026; accessed 5 November 2026}}\n\n@misc{sesarAOP,\nauthor={{SESAR Joint Undertaking}}, year={n.d.},\ntitle={Airport operations plan (AOP) and its seamless integration with the network operations plan (NOP)},\nurl={https://sesar.eu/sesar-solutions/airport-operations-plan-aop-and-its-seamless-integration-network-operations-plan},\nnote={Accessed 5 November 2026}}\n\n@misc{eurocontrolTraffic,\nauthor={{EUROCONTROL}}, year={2026}, title={Airport Traffic Dataset},\nurl={https://ansperformance.eu/reference/dataset/airport-traffic/},\nnote={Variable FLT\\_TOT\\_1: IFR arrivals plus departures; accessed 5 November 2026}}\n\n@article{lancia2020,\n  author    = {{Lancia}, Carlo and {Lulli}, Guglielmo},\n  title     = {{Predictive modeling of inbound demand at major European airports with Poisson and Pre-Scheduled Random Arrivals}},\n  journal   = {European Journal of Operational Research},\n  year      = {2020},\n  volume    = {280},\n  number    = {1},\n  pages     = {179--190},\n  doi       = {10.1016/j.ejor.2019.06.056},\n  url       = {https://doi.org/10.1016/j.ejor.2019.06.056}\n}\n\n@article{feng2024,\n  author = {Feng, Huang and Zhang, Yu},\n  title = {{Prediction of Hourly Airport Operational Throughput with a Multi-Branch Convolutional Neural Network}},\n  journal = {Aerospace},\n  year = {2024},\n  volume = {11},\n  number = {1},\n  pages = {78},\n  doi = {10.3390/aerospace11010078},\n  url = {https://doi.org/10.3390/aerospace11010078}\n}\n\n@article{huang2025,\n  author    = {{Huang}, Yunyang and {Yang}, Hongyu and {Yan}, Zhen},\n  title     = {{A Dynamic Multi-Graph Convolutional Spatial-Temporal Network for Airport Arrival Flow Prediction}},\n  journal   = {Aerospace},\n  year      = {2025},\n  volume    = {12},\n  number    = {5},\n  pages     = {395},\n  doi       = {10.3390/aerospace12050395},\n  url       = {https://doi.org/10.3390/aerospace12050395}\n}\n\n@article{calixto2026,\n  author    = {{Brand{\\~{a}}o Calixto}, J{\\'{u}}lia and {Meira}, Erick and {Cyrino Oliveira}, Fernando Luiz and {Gunter}, Ulrich and {Lila}, Maur{\\'{i}}cio Franca and {Calixto}, Lucas Turbay Rangel},\n  title     = {{Hierarchical forecasting of air traffic demand in Brazil: Evidence from forecast reconciliation}},\n  journal   = {Journal of Air Transport Management},\n  year      = {2027},\n  volume    = {138},\n  pages     = {103091},\n  doi       = {10.1016/j.jairtraman.2026.103091},\n  url       = {https://doi.org/10.1016/j.jairtraman.2026.103091}\n}\n\n% Catalog E02\n\n@misc{eu2019network,\nauthor={{European Commission}}, year={2019},\ntitle={Commission Implementing Regulation (EU) 2019/123: ATM Network Functions},\nurl={https://eur-lex.europa.eu/eli/reg_impl/2019/123/oj/eng},\nnote={Article 9 and Annex VI, including ACC and airport appendices; adopted 24 January 2019; accessed 5 November 2026}}\n\n@article{athanasopoulos2024review,\nauthor={Athanasopoulos, George and Hyndman, Rob J. and Kourentzes, Nikolaos and Panagiotelis, Anastasios},\ntitle={Forecast reconciliation: A review}, journal={International Journal of Forecasting},\nyear={2024}, volume={40}, number={2}, pages={430--456},\ndoi={10.1016/j.ijforecast.2023.10.010}, url={https://doi.org/10.1016/j.ijforecast.2023.10.010}}\n")


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for rel,content in FILES.items():
        # elsarticle appendix references already include the word Appendix.
        write(rel,content.replace(r'Appendix~\ref',r'\ref'))
    (DEST/'figures').mkdir(exist_ok=True)
    for name in ['UnBatang.ttf','UnBatangBold.ttf']:
        source=Path('/tmp/airport-overleaf-check-4y1dlawu')/name
        if not source.exists():source=ROOT/'docs/paper_economic_latex_2026-11-02'/name
        shutil.copy2(source,DEST/name)
    shutil.copy2(ROOT/'docs/paper_feed01/elsarticle-harv.bst',DEST/'elsarticle-harv.bst')
    references();tables();figures()
    paths=['level_metrics.csv','node_effects.csv','feature_groups.csv','feature_correlations.csv',
           'airport_effect_summary.csv','operational_conditions.csv','weekly_totals.csv','bootstrap_intervals.csv',
           'airport_features.csv','feature_definitions.csv','high_day_prevalence.csv','analysis_manifest.json',
           'independent_verification.json','reexperiment_audit.json','reexperiment_covariance.csv',
           'reexperiment_before_after.csv','reexperiment_chronology.csv','reexperiment_projection_audit.csv']
    sources=[]
    for name in paths:
        source=DATA/name;target=DEST/'data'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(source,target)
        sources.append({'source':str(source.relative_to(ROOT)),'copy':'data/'+name,'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    for name in ['overall_metrics.csv','level_metrics.csv']:
        source=ROOT/'outputs/resnet_extension_cuda_2026-11-02'/name
        target=DEST/'data'/('historical_'+name);shutil.copy2(source,target)
        sources.append({'source':str(source.relative_to(ROOT)),'copy':str(target.relative_to(DEST)),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    write('source_manifest.json',json.dumps({'scope':'corrected four-model base only; 18-model retrospective appendix',
        'excluded':['selection policies','economic information','residual augmentation','unrun hierarchy ablations'],
        'generated_from_frozen_outputs':True,'sources':sources},ensure_ascii=False,indent=2))
    write('README.md','''# ATM 국문 원고

기존 paper_feed01과 같은 elsarticle 저자-연도 형식 및 sections/tables/figures 구조다. Main document는 elsarticle-template-harv.tex다. Overleaf에서는 XeLaTeX를 선택한다. 한글 폰트 2개와 bst를 포함했다.

본문은 누출 수정 기본 재실험 4개 모형과 공항 특성별·운영 관점 분석이다. ResNet-50을 포함한 기존 18개 모형의 사후 결과는 부록으로 분리했다. 선택기법·경제정보·잔차 확장은 제외했다. 계층 구성 비교나 지연·수용량 실험은 새로 실행하지 않았다.

## 구조

1. Introduction
2. Literature Review: ATM 다계층 계획, 기본모형, 정합성과 정확도
3. Method: 계층 예측, 고정 보정, 공항 특성과 계획 관련 오차
4. Experimental Design: 자료·시간 분리, 비교조건, 지표·불확실성
5. Results: 수준별 정확도, 공항 특성, 고운항량일·주간 총량
6. Discussion
7. Conclusion
A–D. 기호, 전체 수정 결과, 기존 18개 참고 결과, 출처·검증

표는 scripts/build_atm_manuscript.py가 저장 CSV에서 생성한다. source_manifest.json에 원자료 사본과 해시를 기록했다. 기본모형 재학습은 하지 않는다. 저자 정보는 제공되지 않아 비워 두었다.

## 빌드

`make`는 tectonic으로 PDF를 생성한다. 로컬 환경에서는 다음처럼 캐시를 사용한다.

```bash
XDG_CACHE_HOME=/tmp/airport-latex-cache /tmp/airport-tectonic/tectonic --only-cached --keep-logs --keep-intermediates elsarticle-template-harv.tex
```

overleaf_upload.zip은 TeX·BibTeX·bst·폰트·그림·CSV·검증 자료를 묶는다. source tree를 수정한 뒤 재생성하면 원고를 덮어쓰므로 문장 수정 전 생성 스크립트를 함께 수정한다.
''')
    write('Makefile','''ENGINE ?= tectonic

.PHONY: all
all:
\t$(ENGINE) --keep-logs --keep-intermediates elsarticle-template-harv.tex
''')
    print(json.dumps({'destination':str(DEST),'sections':len(FILES)-1,'source_files':len(sources)}))


if __name__=='__main__':main()
