#!/usr/bin/env python3
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/atm_seasonality_mpl')
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'outputs/atm_traffic_seasonality_2016_2025';s=pd.read_csv(O/'data/weekday_by_month_period.csv');colors=['#4A8FBD','#24689B','#94C78D','#58A65C','#287C3E','#ED8B80','#D9554D','#B52E35','#BE9973','#A47950','#85583E','#8BB9D6'];months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
texts=[('W01_weekly_calibration_bands','Reconciliation: seven-day horizon bands','Each seven-day band spans one complete weekday cycle.\nCalibration errors are grouped over horizons 1–7, 8–14, 15–21, and 22–28.\nThese descriptive weekday profiles motivate a weekly grouping; they do not select an optimal band width.'),('W02_model_pooling_context','Model-internal smoothing and pooling','Weekly profiles describe the input’s day-of-week structure.\nVerified implementation: DLinear uses a 25-day moving average; TimeMixer uses 2-fold average pooling.\nA seven-day model-internal pooling window would be a separate design choice requiring evaluation.')]
for name,title,text in texts:
 fig,ax=plt.subplots(figsize=(10,6.1));fig.subplots_adjust(bottom=.22,top=.94,left=.1,right=.97)
 for month,label,c in zip(range(1,13),months,colors):
  z=s[(s.period=='All years')&(s.month==month)].sort_values('weekday');ax.plot(z.weekday,z.ratio,color=c,lw=.85,marker='o',ms=3,label=label,ls='-')
 ax.axhline(1,color='.4',ls=':',lw=.7);ax.set(title='Day-of-week patterns by calendar month (2016–2025)',xticks=range(7),xticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],xlim=(-.25,6.25),ylabel='Weekday daily movements / monthly mean');ax.grid(axis='y',alpha=.15);fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.53,.01),ncol=6,title='Calendar month',frameon=False,fontsize=9,handlelength=3)
 for ext in ['pdf','png']:fig.savefig(O/ext/f'{name}.{ext}',bbox_inches='tight',**({'dpi':220} if ext=='png' else {}))
 plt.close(fig)
(O/'weekly_window_explanations.md').write_text('''# 7일 묶음과 모형 내부 pooling

W01: 현재 보정 민감도 분석의 7일 시차 묶음 설명 버전. 각 묶음은 예측 원점에 따라 시작 요일이 달라도 7개 요일을 모두 한 번씩 포함한다. 28일을 네 주로 분할하고 한 주의 오차 행들을 모으는 설계다. 일별 공분산 변화는 묶음 안에서 평균화되므로 실제 정확도 효과는 민감도 결과로 평가한다.

W02: 모형 내부 처리 설명 버전. 확인한 DLinear.py의 kernel_size는 25이며 stride=1의 이동평균이다. src/module.py의 TimeMixer 기본 down_sampling_window는 2이고 method는 avg다. 7일 pooling을 실제 공통 모형 설정으로 기술하지 않았다. 특정 최종 체크포인트의 개별 설정까지 일반화하는 문구는 사용하지 않았다.

두 그림의 그래프 수치는 동일한 월별 요일 프로필이며, pooling 후 결과를 새로 계산하거나 모형을 재학습하지 않았다. 하단 문장은 설명 후보로, 원고에는 아직 넣지 않았다. 요일 그래프만으로 최적 window 크기를 판단하지 않는다.

확인 경로:
- docs/paper_ATM_eng/sections/03_experimental_design/36_sensitivity_and_random.tex
- /mnt/c/research/eurocontrol-airport-traffic-analysis/src/Models/DLinear.py
- /mnt/c/research/eurocontrol-airport-traffic-analysis/src/module.py
''');shutil.copyfile(__file__,O/'code'/Path(__file__).name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=O/'manifest.json';m=json.loads(p.read_text());m['artifacts']=[dict(path=str(f.resolve()),sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file() and f.name!='manifest.json'];p.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print('Created two explanation variants, with verified distinctions.')
