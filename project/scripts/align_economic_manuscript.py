#!/usr/bin/env python3
"""Present economic inputs before augmentation and align terminology/references."""
from pathlib import Path
import re,json
D=Path('docs/paper_economic_latex_2026-11-02')
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text();a=s.index('## 3.');b=s.index('## 4.',a)
 if '### 3.1' not in s[a:b]:
  section=s[a:b];parts=[v.strip() for v in section.split('\n\n') if v.strip()];heading=parts.pop(0)
  prefixes=(['경제정보는 유럽중앙은행','GDP 특징은'] if lang=='ko' else ['Quarterly GDP','GDP features are'])
  inputs=[]
  for prefix in prefixes:
   found=[v for v in parts if v.startswith(prefix)];assert len(found)==1,(lang,prefix)
   inputs.extend(found);parts.remove(found[0])
  # Keep equation/variable definitions/training before defining matched comparisons.
  control_prefix=('기준 예측 f0','가중절대백분율오차') if lang=='ko' else ('Let f0','Using weighted absolute percentage error')
  controls=[]
  for prefix in control_prefix:
   found=[v for v in parts if v.startswith(prefix)];assert len(found)==1
   controls.extend(found);parts.remove(found[0])
  reconciliation=parts.pop();assert reconciliation.startswith('계층 보정에는' if lang=='ko' else 'Hierarchical reconciliation')
  parts[0]=('이 경제정보를 과거 운항량·예측 시점 특징에 추가한 예측은 다음과 같다.' if lang=='ko' else 'The forecast augmented with this economic information, in addition to movement histories and calendar features, is')
  heading='## 3. 경제정보와 추가 예측 모형' if lang=='ko' else '## 3. Economic information and forecast augmentation'
  s=s[:a]+heading+'\n\n'+'\n\n'.join(inputs+parts+controls+[reconciliation])+'\n\n'+s[b:]
 a=s.index('### 4.3');b=s.index('## 5.',a);section=s[a:b]
 section=re.sub(r'(?m)^\d+\. (?=(?:WAPE|MAE|MSE |RMSE|MAPE|AveRel|MSESS|정합성|Coherence))','',section)
 s=s[:a]+section+s[b:]
 if lang=='ko':
  s=s.replace('### 4.1 공항 자료와 시간 분할','### 4.1 공항 자료와 평가 설계')
  old='계층 보정은 집계 제약과 오차 구조를 이용하지만 공항 수준의 모든 오차 지표를 항상 낮추지는 않았다. 특히 체계적인 평균오차가 크면 보정 후 정합성과 점예측 정확도가 서로 다른 방향으로 움직일 수 있다. 기준 예측·보정만·경제정보 추가만·결합 적용을 같은 실측값에서 비교하면 입력정보 추가와 이후 조정 단계의 변화를 각각 확인할 수 있다.'
  new='계층 보정은 집계 제약과 오차 구조를 이용하지만 공항 수준의 모든 오차 지표를 항상 낮추지는 않았다. 기준 예측·보정만·경제정보 추가만·결합 적용을 같은 실측값에서 비교하면 입력정보 추가와 이후 조정 단계의 변화를 각각 확인할 수 있다. 원형 예측의 보정과 history·경제정보 예측의 보정을 구분해 해석해야 한다.'
  s=s.replace(old,new)
  old='계층 보정은 경제정보 적용 이후의 집계 조정 단계로 비교했다.'
  new='계층 보정은 경제정보 적용 이후의 집계 조정 단계로 비교했다. 공분산과 보정 행렬의 재추정을 포함하면 보정 후 경제정보의 추가 개선이 다중비교 보정 후 유의한 모형은 없었다. 이 결과만으로 경제정보의 효과가 없거나 보정이 기존 이득을 유의하게 역전시킨다고 단정할 수는 없다.'
  if new not in s:s=s.replace(old,new)
  s=s.replace('경제정보 보정 후 예측','경제정보를 추가한 예측')
  s=s.replace('분기 GDP와 월별','분기 국내총생산(GDP)과 월별')
  s=s.replace('σ(n)',r'$\sigma_n$').replace('H(o)',r'$\mathbf H_o$').replace('Z(o)',r'$\mathbf Z_o$')
  s=s.replace('기준 예측과의 비교는 보정 전후의 전체 변화를','기준 예측과의 비교는 경제정보 추가에 따른 전체 변화를')
  s=s.replace('본 연구의 질문은 GDP·','본 연구의 질문은 국내총생산(GDP)·')
 else:
  s=s.replace('We ask which forecasting models gain accuracy from GDP and','We ask which forecasting models gain accuracy from gross domestic product (GDP) and')
  s=s.replace('comparison measures the combined correction','comparison measures the overall augmentation change')
  s=s.replace('### 4.1 Airport data and temporal split','### 4.1 Airport data and evaluation design')
  a=s.index('## 6.');b=s.index('## 7.',a);discussion=s[a:b]
  paras=discussion.split('\n\n')
  new='Reconciliation uses aggregation constraints and error structure, but it did not lower every airport-level error metric. Comparing raw, reconciliation-only, economic-only and combined paths on identical outcomes separates the effects of information augmentation from subsequent adjustment. Raw-base reconciliation and reconciliation of history or economic forecasts require separate interpretation.'
  ix=[i for i,v in enumerate(paras) if 'Reconciliation' in v and not v.startswith('##')]
  if ix:paras[ix[0]]=new
  s=s[:a]+'\n\n'.join(paras)+s[b:]
  old='Reconciliation is evaluated as a subsequent aggregation adjustment.'
  new='Reconciliation is evaluated as a subsequent aggregation adjustment. With covariance and matrix re-estimation, no model showed a significant additional economic gain after multiplicity adjustment. This leaves uncertainty about the effects and about whether reconciliation reverses earlier gains.'
  if new not in s:s=s.replace(old,new)
 # Clarify what the plotted Recon actually represents without changing any values.
 s=s.replace('Base와 Recon은 연파랑·진파랑','Recon은 MinT-S 적용 결과다. Base와 Recon은 연파랑·진파랑') if 'Recon은 MinT-S 적용 결과다.' not in s else s
 s=s.replace('Base/Recon use light/dark blue','Recon denotes MinT-S. Base/Recon use light/dark blue') if 'Recon denotes MinT-S.' not in s else s
 p.write_text(s)
(D/'alignment_revision.json').write_text(json.dumps({'chapter3_order':['GDP_ESI_sources_features_availability','augmented_forecast_equation','features_and_training','controls_and_error_contrasts','MinT_S_reconciliation'],'metric_heading_numbers':False,'terminology':'economic augmentation distinguished from MinT-S reconciliation','statistics_location':'4.1','resnet_diagnostic_discussion':False,'result_values_changed':False},indent=2))
print('Economic inputs lead chapter 3; metric numbers removed; bilingual narrative aligned')
