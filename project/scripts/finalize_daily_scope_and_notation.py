#!/usr/bin/env python3
"""Restrict active paper to daily forecasts and standardise Economic notation as E."""
from pathlib import Path
import re,json,csv
import pandas as pd
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.figure_path_overlay import draw
D=ROOT/'docs/paper_economic_latex_2026-11-02'
# Capture exact original locations before editing active manuscript sources/outputs.
pattern=re.compile(r'\\mathbf\s+Z|f_Z|fZ|\^\{(?:\\,)?Z\}|\bRZ\b|\bZ\b|Z\|H')
records=[]
paths=[D/'manuscript_ko.md',D/'manuscript_en.md',*list((D/'sections').rglob('*.tex')),*list((D/'tables').rglob('*.tex'))]
for p in paths:
 for line_no,line in enumerate(p.read_text().splitlines(),1):
  if pattern.search(line):records.append({'file':str(p.relative_to(ROOT)),'line_before':line_no,'text_before':line.strip()})
audit=D/'notation_Z_to_E_inventory.csv'
if not audit.exists():
 with audit.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['file','line_before','text_before']);w.writeheader();w.writerows(records)

def notation(s):
 s=s.replace(r'\mathbf Z',r'\mathbf E').replace('Z_o','E_o').replace('Z(o)','E(o)')
 s=s.replace('f_Z','f_E').replace('fZ','fE').replace('Z|H','E|H')
 s=s.replace('RZ','RE');s=re.sub(r'\bZ\b','E',s)
 return s
KO={
 '국가 단위 월별 예측에서는':'국가 단위 운항량 연구에서는',
 '국가 월별 운항량에서 계절 모형과 rolling 1개월 예측을 평가했다.':'국가 운항량에서 계절 모형과 rolling 예측을 평가했다.',
 '남아공 월별 운항량에':'남아공 운항량에',
 '상품별 월별 수요':'상품별 수요',
 '월별 예측에서는 3/6/12개월 창과 3개월·6개월 평균 차이를 사용한다. ':'',
 '일별 시차 구간은 1–7일, 8–14일, 15–21일, 22–28일이며 월별은 2개월 단위다.':'시차 구간은 1–7일, 8–14일, 15–21일, 22–28일이다.',
 '월별 참고 과업은 같은 실측값을 월별 합계로 변환하여 입력 12개월, 예측 6개월을 사용한다. ':'',
 '마지막 평가 대상은 일별 2026년 3월 28일, 월별 2026년 3월이다.':'마지막 평가 대상은 2026년 3월 28일이다.',
 '일별 7일 간격, 월별 1개월 간격의 원점을 사용한다.':'7일 간격의 원점을 사용한다.',
 '일별 258/49/166개, 월별 55/7/34개다.':'258/49/166개다.',
 '일별 주기는 $s=7,364$이며 월별 계절 기준선은 $s=12$다':'주기는 $s=7,364$다',
 '일별 18개 모형과 월별 Seasonal-12 참고 모형에서 19×7=133개 예측 조건을 비교한다.':'일별 18개 모형에서 18×7=126개 예측 조건을 비교한다.',
 '월별 Seasonal-12는 주 분석의 모형 간 순위나 검정군에 포함하지 않는 참고 과업이다.':'',
 '월별 기본 블록은 6개 원점, 민감도는 9·12개이며 재추정 반복수는 각각 4,999회와 1,999회다. ':'',
 '블록 민감도와 월별 참고 분석에는':'블록 민감도에는',
 '일별 회/일 또는 월별 회/월':'회/일',
 '그림 1은 일별 18개 모형과 월별 Seasonal-12의 네 처리 경로를 보여준다.':'그림 1은 일별 18개 모형의 네 처리 경로를 보여준다.',
 '월별 결과는 일별 모형 수에 포함하지 않았다.':'',
 '네 모형·빈도 조합 모두 history보다 높은 WAPE를 보였다.':'두 일별 모형 모두 History보다 높은 WAPE를 보였다.'}
EN={
 'national monthly studies':'national movement studies',
 'seasonal models and rolling one-month forecasts of national traffic including overflights':'seasonal models and rolling forecasts of national traffic including overflights',
 'monthly South African movements':'South African movements',
 'monthly SKU-demand forecasts':'SKU-demand forecasts',
 'Monthly predictions use 3/6/12-month windows and a 3-month minus 6-month mean. ':'',
 'Daily groups cover leads 1–7, 8–14, 15–21 and 22–28; monthly groups span two months.':'Lead groups cover 1–7, 8–14, 15–21 and 22–28 days.',
 'The monthly reference task aggregates the same actuals by month, using 12 input months and six forecast months. ':'',
 'Final targets are 28 March 2026 for daily forecasts and March 2026 for monthly forecasts.':'The final forecast target is 28 March 2026.',
 'origins seven days apart for daily forecasts and one month apart for monthly forecasts':'origins seven days apart',
 '258/49/166 daily and 55/7/34 monthly':'258/49/166',
 'with daily periods $s=7,364$; monthly persistence uses $s=12$':'with periods $s=7,364$',
 'Eighteen daily models and the monthly Seasonal-12 reference yield 19×7=133 forecast conditions.':'Eighteen daily models yield 18×7=126 forecast conditions.',
 'Monthly Seasonal-12 is a reference task outside the daily ranking and primary testing family.':'',
 'Monthly block lengths are six origins with sensitivities of nine and twelve, using 4,999 primary and 1,999 sensitivity refits. ':'',
 'block sensitivities or monthly references':'block sensitivities',
 'movements/day or movements/month':'movements/day',
 'Figure 1 presents all 18 daily models and the monthly Seasonal-12 reference.':'Figure 1 presents all 18 daily models.',
 'Monthly results are outside the daily model counts.':'',
 'all four model/frequency combinations':'both daily models'}
for lang,replacements in [('ko',KO),('en',EN)]:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 for old,new in replacements.items():s=s.replace(old,new)
 # Remove all monthly forecast rows, including appendix comparisons.
 s='\n'.join(line for line in s.splitlines() if not(line.startswith('|') and ('monthly' in line.lower() or 'Seasonal-12' in line)))+'\n'
 if lang=='ko':
  s=re.sub(r'일별 GDP\+ESI는 Ridge 13\.9203%.*?(?=\n\n)', '일별 GDP+ESI는 Ridge 13.9203%에서 18.7907%로, LightGBM은 12.5005%에서 13.9227%로 증가했다.',s,flags=re.S)
  s=re.sub(r'계절 anchor 잔차를 적합한 별도 모형에서.*?(?=\n\n)', '계절 anchor 잔차를 적합한 별도 모형에서 일별 LightGBM은 8.4646%에서 8.7153%로 증가했다.',s,flags=re.S)
 else:
  # Replace the historical appendix paragraphs as daily-only descriptive comparisons.
  a=s.index('## Appendix A.');b=s.index('## Appendix B.',a);part=s[a:b]
  paras=part.split('\n\n')
  for i,para in enumerate(paras):
   if ('13.5386' in para or '45.9999' in para) and not para.startswith('|'):paras[i]='Daily GDP+ESI WAPE increased from 13.9203% to 18.7907% for Ridge and from 12.5005% to 13.9227% for LightGBM.'
   if ('36.4041' in para or '33.4642' in para) and not para.startswith('|'):paras[i]='On the common 25-country/61-airport coverage sample, both daily models had higher WAPE than History. The daily seasonal-anchor LightGBM comparison increased from 8.4646% to 8.7153%.'
  s=s[:a]+'\n\n'.join(paras)+s[b:]
 s=notation(s);s=re.sub(r' +\n','\n',s);p.write_text(s)
# Keep active table CSVs aligned with the displayed daily-only scope and E labels.
for name in ['front_three_paths.csv','front_information.csv','results_overlay_all.csv']:
 p=D/name;df=pd.read_csv(p)
 if 'Freq' in df:df=df[df.Freq.eq('daily')]
 if 'Model' in df:df=df[~df.Model.str.contains('Seasonal-12',regex=False)]
 df.to_csv(p,index=False)
for name in ['results_family_absolute.csv','results_family_relative.csv']:
 p=D/name;df=pd.read_csv(p);df['Condition']=df.Condition.replace({'Z':'E','RZ':'RE'});df.to_csv(p,index=False)
draw(pd.read_csv(D/'front_three_paths.csv'),D)
for name in ['front_family_coverage.json','results_revision.json']:
 p=D/name;q=json.loads(p.read_text())
 if name.startswith('front'):
  q.update(cases=18,economic_cases=18);q['sources']=[x for x in q.get('sources',[]) if x['frequency']=='daily']
 else:
  q['figure1_cases']=18;q['relative_conditions']=['RH','RE'];q['table_rows']['OVERLAY_ALL']=18
 p.write_text(json.dumps(q,ensure_ascii=False,indent=2))
p=D/'chapter3_revision.json';q=json.loads(p.read_text());q['symbols']['economic']='E';p.write_text(json.dumps(q,indent=2))
# Remove monthly sections from the active compiled supplement; original outputs remain intact.
p=D/'supplementary_results.tex';s=p.read_text();chunks=re.split(r'(?=\\clearpage\\section\{)',s);s=''.join(x for x in chunks if not(x.startswith(r'\clearpage\section{') and ' / monthly / ' in x.split('\n',1)[0]));s=s.replace('All completed experimental conditions and all 14','All daily experimental conditions and all 14')
if r'\end{document}' not in s:s+='\n'+r'\end{document}'+'\n'
p.write_text(s)
a=pd.read_csv(ROOT/'outputs/full_metrics_2026-11-02/airport_metrics.csv');a=a[a.frequency.eq('daily')];conditions=a.groupby(['study','frequency','model','information']).size().reset_index(name='rows')
p=D/'complete_results_coverage.json';q=json.loads(p.read_text());q.update(economic_conditions=126,supplement_conditions=len(conditions),supplement_airport_rows=len(a),all_level_rows=5*len(a),conditions=conditions.to_dict('records'));p.write_text(json.dumps(q,indent=2))
(D/'daily_scope_revision.json').write_text(json.dumps({'active_frequency':'daily','models':18,'economic_conditions':126,'supplement_conditions':len(conditions),'supplement_rows':len(a),'original_monthly_outputs_preserved':True,'monthly_indicator_ESI_retained':True,'economic_symbol':'E','reconciled_economic_symbol':'RE','inventory':'notation_Z_to_E_inventory.csv'},indent=2))
lines=['# Economic 표기 Z → E 변경 목록','', '| 위치 | 변경 전 | 변경 후 |','|---|---|---|',r'| 3.1 경제정보 벡터 | $\mathbf Z_o$ | $\mathbf E_o$ |',r'| 3.1 추가 예측식 | $\widehat y^{Z}$ | $\widehat y^{E}$ |',r'| 3.1 Economic 대조 예측 | $f_Z$ | $f_E$ |',r'| 3.2 정보 조건 집합 | $k\in\{0,H,A,Z\}$ | $k\in\{0,H,A,E\}$ |',r'| 3.2 보정 예측·추가효과 수식 | $\widetilde{\mathbf y}^{Z}$ 등 | $\widetilde{\mathbf y}^{E}$ 등 |','| 5.3 설명 및 표 4·5 | Z / RZ | E / RE |','| 생성된 국·영문 LaTeX와 표 CSV | 동일 표기 | E / RE로 통일 |','','원래 파일·행·문장은 notation_Z_to_E_inventory.csv에 보관했다. 월간 예측의 원본 실험 파일은 outputs에 보존했다. ESI의 월별 갱신 빈도는 경제정보의 속성이므로 유지했다.']
(D/'notation_Z_to_E_changes.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'scope':'daily only','forecast_conditions':126,'supplement_conditions':len(conditions),'captured_Z_locations':len(records),'figure_models':18}))
