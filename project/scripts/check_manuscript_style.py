#!/usr/bin/env python3
"""Record prose/checklist review and verify numerical preservation. Not an authorship detector."""
from pathlib import Path
import re,json,hashlib,collections
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/paper_economic_comparison_2026-11-02';A=D/'archive_before_style_review'

def main():
 legacy=(A/'checklist.md').read_text();items=[];heading=''
 adapted={35,40,47,63,71,85,89,113,120,122,127,158,164,165,166,167}
 applicable={5,6,10,11,12,16,20,21,22,31,41,42,43,48,49,53,54,58,59,64,65,69,70,74,75,83,84,90,92,97,98,99,100,101,106,107,108,109,114,115,123,129,130,134,135,139,140,141,142,146,155,157,168,169,170,174,180,182,183,185,186,187}
 for number,line in enumerate(legacy.splitlines(),1):
  if line.startswith('## '):heading=line[3:]
  if not re.match(r'^- \[[ x]\]',line):continue
  if number==57:status='확인 제한';reason='기존 계층과 원본 해시는 유지했다. 과거 수동 국가 재배정 여부를 이번 문체 점검에서 새로 추적하지 않았다.'
  elif number in adapted:status='현 설계에 맞춰 대체';reason='Calibration 기반 구원고 규칙 대신 사용자 지정 time split·Test 사후 reconciliation·후속 경제정보 비교에 적용. DLinear는 재구성 Validation 순위로 기술.'
  elif number in applicable:status='적용·확인';reason='현재 자료·방법·결과·해석과 수치/구조 검증을 대조했다. 구원고의 모형 수·연도·명칭을 현 원고에 전용하지 않았다.'
  else:status='이번 원고 범위 밖';reason='구원고의 Calibration/Oracle·안정성 규칙·특정 예비 모형·그림·LaTeX 항목으로, 현 원고에서 해당 결과를 주장하지 않는다.'
  items.append({'id':f'L{number:03d}','source_line':number,'section':heading,'item':line[6:],'status':status,'reason':reason})
 assert len(items)==107
 results={}
 banned=['delve into','foster a','leverage the','it is worth noting','genuinely','The contributions are therefore bounded','Contribution-oriented integrated research draft','본 개정본','이에 따라 기여를 다음과 같이 설정한다','저자·소속·연구비·이해상충은 임의로 생성하지 않았다']
 for lang in ('ko','en'):
  text=(D/f'manuscript_{lang}.md').read_text();before=(A/f'manuscript_{lang}.md').read_text();main=text.split('## References')[0];old_main=before.split('## References')[0]
  for phrase in banned:assert phrase not in main,phrase
  assert not re.search(r'WAPE\s+gains?\b',main,re.I)
  assert 'ΔWAPE(Z|H)' in main
  assert 'FLT_TOT_1' in main and 'FLT_DEP_1' in main and 'FLT_ARR_1' in main
  if lang=='ko':assert '재구성한 Validation 비교' in main and '원래 Validation 선정 모형' not in main
  else:assert 'reconstructed validation comparison' in main and "original benchmark's validation-selected" not in main
  for key in ('BEFORE_AFTER','HEAD_INFERENCE','OVERLAY_ALL','VALIDATION_TRANSFER','POOLED','RETROSPECTIVE'):
   pat=r'<!-- TABLE_'+key+r'_START -->.*?<!-- TABLE_'+key+r'_END -->'
   assert re.search(pat,text,re.S).group()==re.search(pat,before,re.S).group()
  paras=[p.strip() for p in main.split('\n\n') if len(p.strip())>80 and not p.lstrip().startswith(('|','<!--'))]
  duplicates=[p for p,n in collections.Counter(paras).items() if n>1];assert not duplicates
  assert re.findall(r'^## (\d+)\.',text,re.M)==[str(i) for i in range(1,9)]
  terms=['rather than','We do not','not a','본 개정본','기여는','보존']
  results[lang]={'main_chars_before':len(old_main),'main_chars_after':len(main),'exact_duplicate_long_paragraphs':0,'numerical_tables_preserved':6,'flagged_phrases_absent':True,'phrasing_counts_before_after':{w:[old_main.count(w),main.count(w)] for w in terms},'sha256':hashlib.sha256((D/f'manuscript_{lang}.md').read_bytes()).hexdigest()}
 counts=dict(collections.Counter(x['status'] for x in items));data=json.loads((D/'style_data_verification.json').read_text());assert data['status']=='passed'
 report={'status':'passed_with_disclosed_limits','review_kind':'manual academic-prose review plus deterministic checks; not AI authorship detection','legacy_checklist_items':107,'legacy_status_counts':counts,'legacy_item_audit':items,'documents':results,'raw_data_audit':data,'not_reverified':['과거 국가 수동 재배정 이력','참고문헌 전체 원문의 독립 재현·저자 이니셜/권호·쪽수의 일괄 재수집'],'author_metadata':'저자·소속·지원·이해상충은 연구자 확인 필요; 본문 작성 지시문은 README로 이동','numerical_results_changed':False}
 (D/'style_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 def esc(s):return s.replace('|','/').replace('\n',' ')
 table='| ID | 구원고 항목 | 판정 | 적용 근거 |\n| --- | --- | --- | --- |\n'+'\n'.join('| '+esc(r['id'])+' | '+esc(r['item'])+' | '+r['status']+' | '+esc(r['reason'])+' |' for r in items)
 text='''# 문체·체크리스트 점검 결과

점검일: 2026-11-02. 대상은 최신 국문·영문 경제정보 논문 초안이다. 기존 checklist.md의 107항목을 모두 분류하고 현재 원고에 적용되는 해석·표기·문체를 점검했다. AI 생성 여부를 판정하는 탐지 검사가 아니라 반복 수사·메타 문장·번역체·용어·과장·정량 근거의 편집 점검이다.

## 수정한 내용

- 작성 과정 설명과 저자에게 하는 지시를 본문에서 제거하고 README·점검 기록으로 이동했다.
- 반복되는 “새 알고리즘이 아니다”, “주장하지 않는다”, “기여의 경계” 문장을 줄이고 해석상 필요한 조건은 방법·한계 절에 남겼다.
- RQ를 문답식 질문 대신 연구 질문을 설명하는 문장으로 바꾸고, 국문의 원형/head 등 표현을 기준모형/잔차모형으로 정리했다.
- DLinear를 “당시 선정 기록이 확인된 모형”처럼 서술하지 않고 재구성한 Validation 비교의 최저 WAPE 모형으로 수정했다.
- fZ−fH라는 예측값 차이를 ΔWAPE로 오해하지 않도록 ΔWAPE(Z/H)=WAPE(fZ)−WAPE(fH)로 정의했다. 보정 전·후 WAPE와 대조군 비교를 구분했다.
- GDP·ESI·ECB·RTD·WAPE 및 재현 지표의 약어를 초록과 본문에서 각각 첫 등장에 정의했다.
- 3개 seed는 예측을 먼저 평균한 뒤 WAPE를 계산한다고 명시했다. 가중치는 고정되고 입력 창만 갱신되는 설정을 유지했다.
- FLT_TOT_1=FLT_DEP_1+FLT_ARR_1과 회/일 단위를 명시했다. 11개 원본 CSV의 선택 코호트 265,753개 관측에서 합계 일치, 71공항×3,743일 완비, 중복·결측 0을 확인했다.
- 부록의 공분산 시차 그룹과 개별 시차 선정, 동률 허용오차 1e-8%p, 후보 순서와 Base 제외를 구현과 대조해 기재했다.

## 현재 설계에 대한 적용

Calibration이 없는 Train/Validation/Test 설계와 Test 통계량·Test WAPE reconciliation은 사용자의 현행 요구다. 구원고의 “Calibration에서 미리 결정” 항목을 현재 설계로 되돌리지 않았다. 대신 해당 결과를 Test 사후 비교로 표시했다. 같은 Test 확인 후의 후속 연구, in-sample Train 잔차, head와 전체 공동 재학습의 차이, 개별 CI와 Holm 가족, 국가 GDP 개정 자료의 범위를 유지했다.

'''
 text+='원래 107항목 판정: '+', '.join(f'{k} {v}개' for k,v in counts.items())+'.\n\n'
 text+='''## 검증

국문·영문의 수치 표 6개는 문체 수정 전과 동일하다. 8장 구성과 C1–C3 대응, 주 WAPE의 NPZ 대조, 구간 부호, 인용 번호, 원본 해시, PDF 생성은 기존 검증 스크립트로 다시 확인했다. 문체 표현의 단순 빈도는 저자 판별 점수가 아니며 의미상 필요한 부정문은 유지했다.

## 확인 범위의 한계

과거 국가 수동 재배정 이력은 이번에 새로 추적하지 않았다. 기존 계층은 유지했다. 참고문헌은 기존 문헌 검토와 인용 연결을 대조했으며 논문 전체 원문의 독립 재현이나 저자 이니셜·권호·쪽수의 일괄 재수집은 수행하지 않았다. 투고 시 저자·소속·연구비·이해상충과 저널 서지 형식을 연구자가 확인해야 한다. 자동 검사를 통과했다는 이유로 이 항목들을 완료 처리하지 않는다.

## 구원고 107항목 적용표

'''+table+'\n'
 (D/'style_review.md').write_text(text);print(json.dumps({'status':report['status'],'legacy_counts':counts,'documents':results},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
