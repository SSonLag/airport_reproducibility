#!/usr/bin/env python3
"""Monitor already running experiment, verify saved output, then publish an atomic handoff.
No model fitting, experiment resumption, manuscript edits, or final figures/tables.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,fcntl,hashlib,json,subprocess,sys,time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
HANDOFF=ROOT/'outputs/atm_pipeline_handoff'
RUNS=[ROOT/'outputs/atm_feedback2_random_5models_R30_20261111',
      ROOT/'outputs/atm_feedback2_random_remaining5_R30_20261112',
      ROOT/'outputs/atm_feedback2_random_sarima_R30_20261112']
SARIMA=RUNS[-1]
POST=ROOT/'outputs/atm_feedback2_20261111'
DENSE=ROOT/'outputs/atm_feedback2_dense_20261111'
ANALYSIS=ROOT/'outputs/atm_structure_events_selected_12_v2'
BASE=ROOT/'outputs/prospective_atm_selected_12_combined'
NEGATIVE=ROOT/'outputs/atm_negative_impact_20261112'
VERIFY_SARIMA=HANDOFF/'sarima_verification'
VERIFY_OLD=[ROOT/'outputs/atm_feedback2_verification_20261112/verification.json',
            ROOT/'outputs/atm_random_10models_analysis_20261112/new5_verification/verification.json',
            NEGATIVE/'verification.json']
MODELS=['ets_ana_weekly','sarima_auto_weekly','ridge','lasso','xgboost','lstm','linear','nlinear','dlinear','olinear','timemixer']
LABELS=['ETS','SARIMA','Ridge','Lasso','XGBoost','LSTM','Linear','NLinear','DLinear','OLinear','TimeMixer']
NAMES=dict(zip(MODELS,LABELS))
STRUCTURES={'2':'2_airport_europe','3-state':'3_airport_state_europe','3-region':'3_airport_region_europe','4':'4_full'}

def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 temp=path.with_suffix(path.suffix+'.tmp')
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
def atomic_text(path,text):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(text);temp.replace(path)
def log(text):print(f'[{now()}] {text}',flush=True)
def live_experiments():
 result=subprocess.run(['ps','-eo','pid=,comm=,args='],check=True,capture_output=True,text=True)
 found=[]
 for line in result.stdout.splitlines():
  parts=line.strip().split(None,2)
  if len(parts)==3 and parts[1].startswith('python') and 'run_atm_feedback2.py' in parts[2] and SARIMA.name in parts[2]:found.append(dict(pid=int(parts[0]),args=parts[2]))
 return found

def monitor(interval):
 last=None
 while True:
  completion=SARIMA/'random/completion.json'
  if completion.exists():
   status=json.loads(completion.read_text()).get('status')
   if status!='complete':raise RuntimeError(f'SARIMA 완료 기록이 정상 상태가 아님: {status}')
   log('SARIMA status=complete 확인. 추가 검산을 시작합니다.');return
  p=SARIMA/'random/random_metrics.csv'; count=0
  if p.exists():
   try:
    with p.open() as f:count=len({r['condition'] for r in csv.DictReader(f) if r.get('condition')})
   except (OSError,KeyError):pass
  processes=live_experiments()
  state=(count,tuple(p['pid'] for p in processes))
  atomic_json(HANDOFF/'monitor_status.json',dict(status='waiting',updated_kst=now(),completed_repetitions=count,
      total_repetitions=30,processes=processes,completion_marker=str(completion)))
  if state!=last:log(f'SARIMA {count}/30회 완료. 실행 PID: {[p["pid"] for p in processes]}');last=state
  if not processes:
   # Account for the small race between completion publication and process exit.
   time.sleep(2)
   if completion.exists():continue
   raise RuntimeError('SARIMA 완료 기록 없이 실행 프로세스가 종료됐습니다. 재실행하지 않고 감시를 중단합니다.')
  time.sleep(interval)

def verify_sarima():
 command=[sys.executable,str(ROOT/'scripts/verify_atm_feedback2.py'),'--random-only','--random-models','sarima_auto_weekly',
          '--random',str(SARIMA),'--output',str(VERIFY_SARIMA)]
 log('저장된 SARIMA 예측·30배치·보정행렬을 독립 검산합니다(학습 없음).')
 subprocess.run(command,cwd=ROOT,check=True)
 report=json.loads((VERIFY_SARIMA/'verification.json').read_text())
 if report['status'] not in ['passed','passed_with_findings'] or report.get('failures') or report.get('execution_error'):
  raise RuntimeError('SARIMA 독립 검산 실패')

def publish():
 files={};checks=[]
 def track(p,role):
  p=Path(p).resolve()
  if not p.is_file():raise FileNotFoundError(p)
  files[str(p)]=dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,role=role)
  return p
 def readjson(p,role='protocol'):return json.loads(track(p,role).read_text())
 def readcsv(p,role='analysis_data'):return pd.read_csv(track(p,role))
 reports=[]
 for p in VERIFY_OLD+[VERIFY_SARIMA/'verification.json']:
  report=readjson(p,'independent_verification')
  if report['status'] not in ['passed','passed_with_findings'] or report.get('failures') or report.get('execution_error'):
   raise RuntimeError(f'검산 실패/미완료: {p}')
  for name,digest in report['source_sha256'].items():
   source=track(Path(name),'verified_source')
   if files[str(source)]['sha256']!=digest:raise RuntimeError(f'검산 후 입력 변경: {name}')
  reports.append(dict(path=str(p.resolve()),status=report['status'],checks=report.get('checks'),findings=report.get('findings',[]),scope=report.get('scope')))
  for companion in ['verification.md','checks.csv']:
   if (p.parent/companion).exists():track(p.parent/companion,'verification_detail')
 stages=[]
 for root,names in [(POST,['inventory','postprocess','cases','inference']),(DENSE,['sensitivity'])]+[(r,['random']) for r in RUNS]:
  for stage in names:
   j=readjson(root/stage/'completion.json','completion')
   if j['status']!='complete':raise RuntimeError(f'미완료: {root}/{stage}')
   for category in ['source_sha256','artifact_sha256']:
    for name,digest in j.get(category,{}).items():
     p=track(Path(name),'completed_stage_input_or_artifact')
     if files[str(p)]['sha256']!=digest:raise RuntimeError(f'완료 후 파일 변경: {p}')
   stages.append(dict(output=str(root),stage=stage,status=j['status'],signature=j['signature'],elapsed_seconds=j.get('elapsed_seconds')))
 for root in [POST/'postprocess',POST/'cases',POST/'inference',DENSE/'sensitivity',NEGATIVE]:
  for p in root.glob('*'):
   if p.is_file() and p.suffix in ['.csv','.json','.md']:track(p,'existing_followup_analysis')
 # Match all 30 airport assignments across the three independent runs.
 mapping_digests=[]
 for repeat in range(30):
  mapping=[readjson(run/'random'/f'mapping_{repeat:03}.json','random_mapping') for run in RUNS]
  if not (mapping[0]==mapping[1]==mapping[2]):raise RuntimeError(f'무작위 배치 불일치: {repeat}')
  mapping_digests.append(dict(repetition=repeat+1,seed=20261111+repeat,matched=True))
 metric_tables=[]; actual_tables=[]; source_summaries=[]
 for run in RUNS:
  metric_tables.append(readcsv(run/'random/random_metrics.csv','random_replicate_metrics'))
  actual_tables.append(readcsv(run/'random/actual_hierarchy_reference.csv','actual_reference'))
  source_summaries.append(readcsv(run/'random/actual_vs_random.csv','random_summary'))
 df=pd.concat(metric_tables,ignore_index=True); actual=pd.concat(actual_tables,ignore_index=True); summaries=pd.concat(source_summaries,ignore_index=True)
 if set(df.model)!=set(MODELS) or len(df)!=2640:raise RuntimeError('11모형×30배치×4구조×2수준 결과 불완전')
 if df.duplicated(['model','condition','structure','level','lead']).any():raise RuntimeError('결과 중복')
 if not df.groupby(['model','structure','level']).size().eq(30).all():raise RuntimeError('30반복 불완전')
 rows=[]; gains=[]; paired=[]
 for (m,k,l),g in df.groupby(['model','structure','level']):
  v=actual[(actual.model==m)&(actual.structure==STRUCTURES[k])&(actual.level==l)].wape_pct
  if len(v)!=1:raise RuntimeError('actual reference 중복/누락')
  point=float(v.iloc[0]);delta=g.wape_pct.to_numpy()-point
  old=summaries[(summaries.model==m)&(summaries.structure==k)&(summaries.level==l)]
  if len(old)!=1 or not np.allclose([point,g.wape_pct.mean(),g.wape_pct.std(ddof=1)],
                                  old[['actual_wape','random_mean','random_sd']].to_numpy()[0],atol=1e-9):raise RuntimeError('요약 수치 불일치')
  rows.append(dict(model=m,name=NAMES[m],structure=k,level=l,actual_wape_pct=point,
     random_mean_wape_pct=g.wape_pct.mean(),random_sd_pp=g.wape_pct.std(ddof=1),random_min=g.wape_pct.min(),random_max=g.wape_pct.max(),
     actual_advantage_vs_random_mean_pp=delta.mean(),random_better_count=int((delta< -1e-8).sum()),
     actual_better_count=int((delta>1e-8).sum()),tie_count=int((abs(delta)<=1e-8).sum())))
 for m in MODELS:
  for level in ['airport','europe']:
   g=df[(df.model==m)&(df.level==level)].pivot(index='condition',columns='structure',values='wape_pct')
   ref=actual[(actual.model==m)&(actual.level==level)].set_index('structure').wape_pct
   for k in ['3-state','3-region','4']:
    rg=g['2']-g[k]
    gains.append(dict(model=m,name=NAMES[m],level=level,structure=k,actual_gain_2_minus_k_pp=ref[STRUCTURES['2']]-ref[STRUCTURES[k]],
      random_mean_gain_2_minus_k_pp=rg.mean(),random_sd_gain_pp=rg.std(ddof=1),random_min_gain_pp=rg.min(),random_max_gain_pp=rg.max(),
      random_improved_count=int((rg>1e-8).sum()),random_worsened_count=int((rg< -1e-8).sum())))
  for k in ['3-state','3-region','4']:
   g=df[(df.model==m)&(df.structure==k)].pivot(index='condition',columns='level',values='wape_pct')
   ref=actual[(actual.model==m)&(actual.structure==STRUCTURES[k])].set_index('level').wape_pct
   paired.append(dict(model=m,structure=k,random_better_both_count=int(((g.airport<ref.airport-1e-8)&(g.europe<ref.europe-1e-8)).sum())))
 combined=pd.DataFrame(rows);gain=pd.DataFrame(gains);pair=pd.DataFrame(paired)
 for name,frame in [('random_metrics_11models',df),('actual_vs_random_11models',combined),('hierarchy_gains_11models',gain),('paired_levels_11models',pair)]:
  path=HANDOFF/(name+'.csv');temp=path.with_suffix('.csv.tmp');frame.to_csv(temp,index=False);temp.replace(path);track(path,'combined_analysis_data')
 simultaneous=readcsv(POST/'inference/A_simultaneous_intervals.csv')
 dense=readcsv(DENSE/'sensitivity/A_sensitivity.csv')
 negative=readcsv(NEGATIVE/'level_impact.csv')
 # Read rather than regenerate the prior full-scope analyses.
 four=combined[combined.structure=='4'].set_index(['model','level'])
 gain4=gain[gain.structure=='4'].set_index(['model','level'])
 lines=['# ATM 실험 인계','',f'생성: {now()}','',
  '## 1. 목적과 완료 범위','',
  '공항·표본 총계의 계층 확장 효과, 오차 상쇄, 보정 설정 의존성, 실제 지리적 구성의 상대적 가치를 설명하는 후속 분석이다.',
  '새 학습·실험 재개·원본 예측 변경·논문 수정 없이 감시와 저장 결과 검산·통합만 수행했다.',
  '무작위 대조는 11개 모형 × 30개 동일 배치 = 330개 모형·배치 조합이 완료됐다.',
  '', '|작업|실제 수행 범위|상태|','|---|---|---|',
  '|E1 상쇄·편향·공항 분포|11모형×4구조; 원점·시차, 공항별 자료|완료·기존 독립 검산 재사용|',
  '|E2 집중 사례|XGBoost 중심, ETS·LSTM 보조; calibration 상관과 Test 보정량|완료·기존 독립 검산 재사용|',
  '|E3 보정 민감도|ETS·XGBoost·Linear, 주별/일별×h1/구간별|완료·기존 독립 검산 재사용|',
  '|E4 무작위 대조|11모형×30배치×4구조; 실제 계층과 비교|완료·SARIMA 추가 독립 검산|',
  '|E5 다중비교|11개 A의 중심화 비학생화 max-absolute bootstrap 동시 구간|완료·기존 독립 검산 재사용|',
  '|E6 τ|1e-8·0.01·0.05·0.1 pp, 11모형×3확장 구조|완료·기존 독립 검산 재사용|',
  '|E7 음수|실제 계층 11모형·4구조·5방법; clipping/재합산 진단|완료·무작위 전체 음수 확장 분석은 미수행|',
  '|E8 추가 기간·운영 시나리오|자료·이력·설정 선행 확인 필요|조건부 미수행; READY의 필수 완료 범위에서 제외|',
  '', '## 2. 고정 실험 설정과 정의','',
  '- 표본: 날짜가 완전한 71개 공항, 국가(State) 27개·Region 4개·총계. 총계는 선택한 공항의 도착+출발 합이며 유럽 전체나 고유 항공편 수가 아니다.',
  '- State는 원자료 국가, Region은 State 기준 STATFOR traffic region. 2·3-State·3-Region·4구조를 비교한다.',
  '- Test: 166개 주별 예측 원점·각 28시차. 모형 설정 선택은 2021년, 보정은 2022년이며 저장된 Test는 이미 열람한 기간의 후속 분석이다.',
  '- 무작위: seed=20261111+반복번호(0–29); 그룹 수·그룹별 공항 수·국가–지역 중첩 관계 유지. 세 실행의 매핑 30개가 완전히 일치한다.',
  '- Airport·총계 기본예측은 고정하고 새 State·Region 관측과 기본예측만 만들었다. 새 중간 예측은 세 확장 구조에 재사용했다.',
  '- 공통 MinT-S: 2022년 48원점 h=1 오차로 추정, Test 28시차에 고정 적용. 실제–무작위 대조에서도 동일한 추정 규칙이다.',
  '- SARIMA·ETS는 통계모형 단일 예측. seeded 모형은 원래 2021·2022·2023 seed 예측과 ensemble을 구분한다. seed 변동과 배치 변동은 다르다.',
  '- WAPE 단위 %, 차이는 pp. Δ(2−k)=WAPE2−WAPEk: 양수가 개선. C=공항WAPE−총계WAPE; A=Δ총계−Δ공항=C4−C2.',
  '- 실제 구성 우위=무작위 평균 WAPE−실제 WAPE. 이를 Δ(2−k)와 구분한다.',
  '', '## 3. 무작위 대조: 4계층 핵심 결과','',
  '|모형|공항 실제|공항 무작위 평균|실제 우위(pp)|총계 실제|총계 무작위 평균|실제 우위(pp)|','|---|---:|---:|---:|---:|---:|---:|']
 for m in MODELS:
  a=four.loc[(m,'airport')];t=four.loc[(m,'europe')]
  lines.append(f'|{NAMES[m]}|{a.actual_wape_pct:.6f}|{a.random_mean_wape_pct:.6f}|{a.actual_advantage_vs_random_mean_pp:+.6f}|{t.actual_wape_pct:.6f}|{t.random_mean_wape_pct:.6f}|{t.actual_advantage_vs_random_mean_pp:+.6f}|')
 lines+=['','### 2→4 개선량','','|모형|공항 실제 Δ|공항 무작위 평균 Δ|총계 실제 Δ|총계 무작위 평균 Δ|','|---|---:|---:|---:|---:|']
 for m in MODELS:
  a=gain4.loc[(m,'airport')];t=gain4.loc[(m,'europe')]
  lines.append(f'|{NAMES[m]}|{a.actual_gain_2_minus_k_pp:+.6f}|{a.random_mean_gain_2_minus_k_pp:+.6f}|{t.actual_gain_2_minus_k_pp:+.6f}|{t.random_mean_gain_2_minus_k_pp:+.6f}|')
 lines+=['','### 수준별 요약','']
 for level in ['airport','europe']:
  q=combined[(combined.structure=='4')&(combined.level==level)];r=gain[(gain.structure=='4')&(gain.level==level)]
  lines.append(f'- {level}: 실제 4계층이 무작위 평균보다 좋은 모형 {int((q.actual_advantage_vs_random_mean_pp>1e-8).sum())}/11개. 실제 2→4가 개선된 모형 {int((r.actual_gain_2_minus_k_pp>1e-8).sum())}/11개.')
 lines+=['','## 4. 다른 후속 분석과 연결','',
  '- 상쇄 항등식은 총계와 공항의 개선 차이를 분해하지만, 왜 특정 중간 예측이 오차 관계를 바꿨는지에 대한 독립적인 인과 설명은 아니다.',
  '- 실제 구성의 상대적 우위와 계층 추가 자체의 절대 개선을 분리한다. OLinear·NLinear 등에서 이 구분이 중요하다.',
  '- State·Region의 효과는 모형별로 다르므로 중간계층 수만으로 결과를 설명하지 않는다. 구조 수·노드 수가 고정된 무작위 대조와 연결한다.',
  '', '### 보정 민감도(전체 28시차 평가)','', '```csv',
  dense[dense.lead.isin(['common-h1','all'])].to_csv(index=False).strip(),'```',
  '주별/일별 원점은 48/330개, 구간별 오차 행은 336/2310개다. 행 수를 독립 원점 수로 해석하지 않는다.',
  'h1은 추정 시차이며 h1 조건의 Test 평가가 하루만이라는 뜻은 아니다. 구간별 조건은 해당 구간 행렬을 적용하고 28일을 합산한다.',
  'Linear의 공통 원점 추가 calibration 예측은 기존 대비 최대 0.0012340785 movements 차이: 엄밀히 원점 수만의 차이라고 단정하지 않는다.',
  '', '### 11개 A 동시 구간(주 블록 8)','', '```csv',simultaneous[simultaneous.block_origins==8].to_csv(index=False).strip(),'```',
  '블록 8·4000회·seed 20261111. 블록 4·13은 별도 민감도다. 세 길이 전체 동시 보장은 아니다. Holm p값이나 max-t 구간으로 쓰지 않는다.',
  '', '### 음수 영향','',
  'MinT-S 공항 전체 WAPE의 0 처리 개선은 최대 0.00202716 pp지만 OLinear·3-Region·LGSA에는 음수가 집중된다(6.562%, 개별 WAPE 영향 0.587009 pp).',
  '정합성을 유지한 공항 0 처리·재합산에서 실제 계층 11모형의 2→4 공항·총계 개선과 A의 부호는 유지됐다. A 최대 변화 0.00012245 pp.',
  'OLS의 영향은 더 클 수 있다(XGBoost·3-State 공항 WAPE 0.09475062 pp). 실제 예측을 clipping한 새 주 결과로 바꾸지 않았다.',
  '', '## 5. 검산 상태·제약','']
 for r in reports:lines.append(f'- {r["path"]}: {r["status"]}, 검사 {r["checks"]}건, 수치 불일치 없음.')
 lines+=['- 2계층은 재배치와 무관한 동일 기준이다. 기계 정밀도 동률에서 생기는 원본 순위 비율 0/1은 해석하지 않는다. 통합 순위는 동률 허용치 1e-8 pp로 기술한다.',
  '- 30회 순위·우세 건수는 기술적 비교이며 유의확률이 아니다. 평균 우위와 모든 배치에 대한 우위를 구분한다.',
  '- 무작위 재배치는 집계량·패턴·새 중간 예측도 바꾼다. 지리적 의미의 순수 인과효과를 식별하지 않는다.',
  '- 독립 검산은 저장 예측과 보정 계산 재생이며 삭제된 학습 가중치 재현이나 통계 구간 coverage의 입증은 아니다.',
  '- 실패한 SARIMA 후보를 다른 모형으로 대체하거나 새 학습을 실행하지 않았다.',
  '', '## 6. 활성 원고와 다음 단계','',
  f'- 활성 영문 원고: {ROOT}/docs/paper_ATM_eng/elsarticle-template-harv.tex. 계획서와 현재 영문 main의 근거이며 다음 단계에서 재확인한다.',
  f'- 한국어 대응 원고: {ROOT}/docs/paper_ATM/elsarticle-template-harv.tex. 두 원고를 혼동하지 않는다.',
  '- 다음 채팅은 먼저 experiment_manifest.json 해시와 READY 연결을 확인한다.',
  '- 최종 표·그림은 다음 산출물 채팅 담당이다. 이 단계의 CSV는 검증된 통합 분석 자료이며 최종 TeX 표·출판용 그림을 생성하지 않았다.',
  '- 기존 10개 결과와 5개 기준 그림·문서는 부분 결과다. 무작위 분석 관련 모형 수와 데이터 출처를 11개로 갱신한다.',
  '- 기존 산출물은 재사용하되 검산된 단위·부호·모형 순서를 유지한다. Seasonal naive는 예측 기준점 비교에만 포함한다.',
  '- Results에는 수준별 Δ, 상쇄·공항 분포, 보정 민감도, 실제–무작위 대조를 연결한다. Discussion은 모형·구성 의존성과 한계를 설명한다.',
  '- Methods는 수행한 추정·재표집 절차만 정확히 기록한다. 서론·기여·결론에서 지리적 구성의 보편적 우위나 실제 ATFM 운영 효과를 주장하지 않는다.',
  '- 최종 원고 변경은 논문 채팅에서 수행하고 Overleaf 변경 파일 목록을 별도로 만든다. 전체 컴파일·외부 업로드는 하지 않는다.',
  '', '## 7. 핵심 경로','']
 for p in [BASE,ANALYSIS,POST,DENSE,*RUNS,NEGATIVE,ROOT/'outputs/atm_random_10models_analysis_20261112']:
  lines.append('- '+str(p))
 # Documentation/code are provenance inputs; do not bind mutable manuscript text to READY.
 for name in ['docs/paper_ATM/feedback2_original_work_plan_20261111.md','docs/paper_ATM/run_feedback2_experiments_20261111.md',
              'scripts/run_atm_feedback2.py','scripts/verify_atm_feedback2.py','scripts/watch_atm_experiment_handoff.py']:
  track(ROOT/name,'protocol_or_code')
 document=HANDOFF/'experiment_handoff.md';atomic_text(document,'\n'.join(lines)+'\n');track(document,'handoff_document')
 validation=HANDOFF/'integration_verification.json'
 atomic_json(validation,dict(status='passed',models=MODELS,repetitions=30,model_repeat_combinations=330,
  mapping_matches=mapping_digests,random_rows=len(df),duplicate_rows=0,source_unchanged=True,
  scopes={'existing_reports_reused':3,'sarima_new_independent_audit':True},
  training_performed=False,manuscript_modified=False,final_artifacts_created=False))
 track(validation,'integration_verification')
 for path,meta in files.items():
  if sha(Path(path))!=meta['sha256']:raise RuntimeError(f'입력 변경: {path}')
 manifest=HANDOFF/'experiment_manifest.json'
 atomic_json(manifest,dict(status='verified',created_kst=now(),project_root=str(ROOT),
  models=MODELS,random_repetitions=30,random_seed_base=20261111,stages=stages,
  verification_reports=reports,excluded_conditional=['E8 additional-period evaluation','E8 operational scenario'],
  notes=['No random-hierarchy-wide negative constraint experiment','No new model fitting or manuscript edits'],
  files=list(files.values())))
 ready=HANDOFF/'EXPERIMENT_READY.json'
 if ready.exists():raise RuntimeError('EXPERIMENT_READY already exists; refusing overwrite')
 atomic_json(ready,dict(status='ready',created_kst=now(),project_root=str(ROOT),
  experiment_handoff=dict(path=str(document),sha256=sha(document)),
  experiment_manifest=dict(path=str(manifest),sha256=sha(manifest)),
  integration_verification=dict(path=str(validation),sha256=sha(validation)),
  models=MODELS,random_repetitions=30,model_repeat_combinations=330))
 atomic_json(HANDOFF/'monitor_status.json',dict(status='ready',updated_kst=now(),ready_path=str(ready)))
 log('검산·11모형 통합·인계 문서 작성 완료. EXPERIMENT_READY.json을 생성했습니다.')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--interval',type=int,default=30);a=p.parse_args()
 if not 1<=a.interval<=60:raise ValueError('Monitor interval must be 1–60 seconds')
 HANDOFF.mkdir(exist_ok=True)
 with (HANDOFF/'.monitor.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (HANDOFF/'EXPERIMENT_READY.json').exists():raise RuntimeError('Already published; inspect existing READY rather than regenerate')
  try:monitor(a.interval);verify_sarima();publish()
  except Exception as exc:
   atomic_json(HANDOFF/'monitor_status.json',dict(status='blocked_or_failed',updated_kst=now(),error=repr(exc),
      ready_created=False,experiment_restarted=False))
   log('진행 중단: '+repr(exc));raise
if __name__=='__main__':main()
