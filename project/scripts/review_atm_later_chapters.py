#!/usr/bin/env python3
"""Align Chapters 3 onward with completed, frozen experiment artifacts."""
from pathlib import Path
import importlib.util
import json
import re

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/paper_ATM'
BUILDER=ROOT/'scripts/build_atm_manuscript.py'


def main():
    spec=importlib.util.spec_from_file_location('atm_chapter_review',BUILDER)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    if 'tab:bias-negative' in m.FILES['sections/03_method/32_reconciliation.tex']:
        print(json.dumps({'status':'already_applied'}))
        return
    replacements={
    'sections/03_method/32_reconciliation.tex':[
      ('공분산은 평균을 제거한 오차의 변동성을 추정한다. 평균 편향과 WAPE에 대한 영향은 별도로 평가한다.',
       '공분산은 평균을 제거한 오차의 변동성을 추정한다. 원형 Base와 MinT-S의 부호 있는 평균 오차와 음수 예측 비율을 Table~\\ref{tab:bias-negative}에서 별도로 비교한다.'),
      ('2023년 이후 정답으로 행렬을 갱신하지 않는다.',
       '표본 공분산은 48개 오차 벡터의 평균을 제거한 뒤 외적 합을 표본 수 48로 나누어 계산한다. 축소 강도는 이 오차의 표준화 상관 구조에서 해석적 추정식으로 구하며, Test 정확도로 탐색하지 않는다. 2023년 이후 정답으로 행렬을 갱신하지 않는다.')],
    'sections/03_method/33_condition_analysis.tex':[
      ('국가 내 표본 공항이 하나뿐인 경우는 정의하지 않는다.',
       '국가 내 표본 공항이 하나뿐인 경우는 정의하지 않는다. 실제 표본에서는 16개 공항이 이에 해당해 동조성 분석의 유효 공항은 55개다.'),
      ('실제 수용량 제약으로 해석하지 않는다. 마지막으로',
       '실제 수용량 제약으로 해석하지 않는다. 절대오차 P95는 같은 조건의 원점·시차·공항 예측을 풀링한 분위수이며 규모에 영향을 받는다. 따라서 참조 평균으로 정규화한 P95도 동봉 자료에 보존한다. 마지막으로')],
    'sections/04_experiment/41_data_and_temporal_design.tex':[
      ('정해진 epoch 수로 해당 마감일까지 다시 적합한다.',
       '신경망의 최종 학습에서는 2021년 10월 2일까지를 내부 학습에, 이후 12월 31일까지를 내부 검증에 사용해 epoch 수를 정한다. 이후 해당 epoch 수로 2021년 말까지의 자료에 다시 적합한다. 표준화 평균·표준편차와 OLinear의 직교 기저도 각 적합 단계의 과거 자료에서 추정한다.')],
    'sections/04_experiment/42_models_and_comparisons.tex':[
      ('기본 학습률은 $10^{-4}$, 최대 100 epoch, patience 10, batch 32이며 최종 학습의 epoch는 과거 내부 검증에서 정한다.',
       '신경망은 표준화 운항량의 MSE 손실과 Adam을 사용하며 gradient norm은 1로 제한한다. 기본 학습률은 $10^{-4}$, 내부 검증의 최대 학습 길이는 100 epoch, patience는 10, batch는 32다. 최종 epoch 수는 과거 내부 검증에서 정한다. 네 계층과 세 seed의 12개 최종 적합 기록에서 선택된 epoch 범위는 DLinear 12--99, OLinear 2--24, ResNet-18 4--24였다.')],
    'sections/04_experiment/43_evaluation.tex':[
      ('불확실성은 고정된 예측 쌍의 원점 단위 circular moving block 재표집 4,000회로 확인한다.',
       '불확실성 분석은 네 모형의 MinT-S 대 Base 차이에 한정한다. 전체·고운항량·나머지 조건 각각에서 고정된 예측 쌍을 원점 단위 circular moving block으로 4,000회 재표집한다. OLS·WLS 등 다른 보정 방법의 차이에 대한 신뢰구간은 계산하지 않았다.')],
    'sections/05_results/51_level_and_airport_accuracy.tex':[
      ('최종 절대오차 수준은 DLinear보다 높다.', '최종 공항 WAPE는 DLinear보다 높다.'),
      ('이 결과는 현재 4계층에서의 보정 비교이며, 중간 계층을 제거한 결과와의 비교는 아니다.',
       'ResNet-18은 공항 WAPE가 낮아져도 Europe에서는 12.716\\%에서 16.448\\%로 높아졌다. 동일 보정에서 공항과 상위 수준의 성과가 함께 개선된다고 가정할 수 없다. 이 결과는 현재 4계층에서의 보정 비교이며, 중간 계층을 제거한 결과와의 비교는 아니다.'),
      ('\\input{tables/03_airport_effects}',
       '\\input{tables/03_airport_effects}\n\nTable~\\ref{tab:bias-negative}는 부호 있는 오차와 음수 예측을 보여준다. DLinear의 운항량 대비 평균 편향은 $-2.6244$\\%에서 $-0.2540$\\%로 변했고, MinT-S 이후 공항 예측의 0.0191\\%가 음수였다. OLinear의 음수 비율은 0.0358\\%에서 0.1024\\%로 높아졌다. 이 값은 부호 있는 평균 오차와 비음수성에 관한 결과이며 절대오차 감소를 직접 뜻하지 않는다.\n\\input{tables/12_bias_negative}')],
    'sections/05_results/53_operating_conditions.tex':[
      ('\\subsection{High-volume Conditions and Planning-oriented Errors}',
       '\\subsection{Forecast Horizons and Operating Conditions}\nTable~\\ref{tab:daily-leads}는 각 시차 구간의 일별 정확도를 비교한다. DLinear는 전체 기간 평균이 개선됐지만 1--7일에서는 6.028\\%에서 6.250\\%로 약 0.221\\%p 악화했다. 22--28일에서는 8.510\\%에서 7.812\\%로 약 0.698\\%p 개선했다. OLinear는 네 구간 모두 소폭 악화했고 ResNet-18은 모두 개선했다. 따라서 전체 평균의 방향을 모든 시차에 적용할 수 없다. 이 표는 일별 오차를 합산한 결과로, 뒤의 주간 총량 결과와 다른 평가다.\n\\input{tables/11_daily_leads}\n')],
    'sections/06_discussion.tex':[
      ('평균 개선과 공항별 악화, 과소예측 감소와 과대예측 증가가 동시에 나타날 수 있다.',
       '평균 개선과 공항별 악화, 과소예측 감소와 과대예측 증가가 동시에 나타날 수 있다. DLinear의 1--7일 악화와 전체 평균 개선처럼 시차에 따라 방향도 달라졌다. 또한 음수 예측이 관찰됐지만 비음수 제약 보정의 추가 실험은 수행하지 않았다.')],
    'sections/appendix/_2_corrected_results.tex':[
      ('\\input{tables/a_covariance}',
       '\\input{tables/a_covariance}\n공분산 구현은 $C=R^{-1}\\sum_{r=1}^{R}(e_r-\\bar e)(e_r-\\bar e)^{\\top}$, $R=48$을 사용한다. 대각 분산의 하한은 $\\tau=\\max(10^{-10}\\max_i C_{ii},10^{-10})$로 정하고, 축소 후 최소 고유값이 하한보다 작으면 대각 jitter를 더한다. 이번 원형 Base의 네 모형에서는 분산 하한 적용 노드와 추가 jitter가 모두 0이었다. 이 수치 처리는 음수 예측을 제거하는 제약이 아니다.')],
    'sections/appendix/_4_provenance.tex':[
      ('모든 표는 동봉된 CSV를 읽어 생성하며 수기 전사하지 않았다.',
       '성능·조건별 분석표는 동봉된 CSV를 읽어 생성했다. 운영계획과 선행연구 비교표는 공식 자료와 논문을 근거로 작성했으며 실험 성능표와 구분한다.'),
      ('별도 경제정보 확장의 600개 공동 검정에 대한 p값 해상도 문제를 이번 개별 CI 분석이 해결했다고 주장하지 않는다.',
       '본문 신뢰구간은 원형 Base 대비 MinT-S의 세 운항량 조건에 대한 개별 구간으로 한정한다. 다른 보정 방법이나 하위그룹의 통계적 유의성으로 확장하지 않는다.')]
    }
    code=BUILDER.read_text();changed=[]
    for name,edits in replacements.items():
        text=m.FILES[name]
        for old,new in edits:
            assert text.count(old)==1,(name,old)
            text=text.replace(old,new,1)
        pattern=re.compile(re.escape(repr(name)+":r'''")+r".*?'''(?=,|\n})",re.S)
        code,n=pattern.subn(lambda _:repr(name)+":r'''"+text+"'''",code)
        assert n==1,name
        (P/name).write_text(text.replace('Appendix~\\ref','\\ref').strip()+'\n')
        changed.append(name)
    BUILDER.write_text(code)
    # Generate the two newly documented tables only; preserve the earlier ones.
    spec=importlib.util.spec_from_file_location('atm_chapter_review_updated',BUILDER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.tables()
    print(json.dumps({'changed_files':changed,'new_result_tables':2},ensure_ascii=False))


if __name__=='__main__':main()
