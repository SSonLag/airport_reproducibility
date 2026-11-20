#!/usr/bin/env python3
from pathlib import Path
import re,sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.figure_path_overlay import draw
D=Path('docs/paper_economic_latex_2026-11-02');draw(pd.read_csv(D/'front_three_paths.csv'),D)
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 cap=('그림 1. 계열 대표 모형의 공항 Test WAPE. 연파랑 Base·연빨강 Econ은 막대, 각각에 대응하는 진파랑 Recon·진빨강 Econ+Recon은 같은 행의 점이다. 점은 MinT-S 후 WAPE이며 오차막대가 아니다. 왼쪽일수록 오차가 작다. D/M은 일별/월별이며 월별 과업은 별도로 해석한다.' if lang=='ko' else 'Figure 1. Airport Test WAPE across family representatives. Light-blue Base and light-red Econ are bars; dark-blue Recon and dark-red Econ+Recon are points on their respective bar rows. Points show absolute WAPE after MinT-S, not uncertainty intervals. Further left indicates lower error. D/M denotes daily/monthly tasks; interpret the monthly task separately.')
 s=re.sub(r'!\[[^\n]*\]\(figures/three_path_comparison.png\)',lambda m:'!['+cap+'](figures/three_path_comparison.png)',s);p.write_text(s)
print('Figure 1: paired Base/Econ bars with respective reconciled points; height 8.2 -> 5.0 inches')
