#!/usr/bin/env python3
"""Separate editorial checks from scientific prose; preserve numeric tables."""
from pathlib import Path
import ast
import difflib
import importlib.util
import json
import re

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/paper_ATM'
B=ROOT/'scripts/build_atm_manuscript.py'

CAPTIONS={
 '01_airport_accuracy':r'공항 수준 WAPE(\%)',
 '02_level_accuracy':r'계층 수준별 WAPE(\%)',
 '03_airport_effects':'공항별 MinT-S 효과',
 '04_size':'규모별 MinT-S 효과',
 '05_annual_seasonality':'연간 계절성별 MinT-S 효과',
 '06_irregularity':'불규칙성별 MinT-S 효과',
 '07_conditions':r'운항량 조건별 WAPE(\%)',
 '08_tail':'고운항량일의 오차 분포',
 '09_weekly':r'예측 주차별 총량 WAPE(\%)',
 '10_intervals':r'블록 길이별 정확도 차이와 95\% 구간',
 '11_daily_leads':r'예측 시차별 WAPE(\%)',
 '12_bias_negative':'공항 수준 편향과 음수 예측',
 'a_corrected':r'전체 계층 수준별 WAPE(\%)',
 'a_covariance':'공분산 추정 결과',
 'a_historical_core':r'사후 실험의 공항 WAPE(\%)',
 'a_historical_other':r'사후 실험의 보정 방법별 WAPE(\%)',
 'a_historical_state':r'사후 실험의 State WAPE(\%)',
 'a_historical_region':r'사후 실험의 Region WAPE(\%)',
 'a_historical_europe':r'사후 실험의 Europe WAPE(\%)',
 'literature_scope':'실증 연구의 예측 대상과 시간척도'}


def main():
    if (P/'editorial_cleanup.json').exists():
        print(json.dumps({'status':'already_applied'}));return
    original={str(f.relative_to(P)):f.read_text() for f in P.rglob('*.tex')}
    spec=importlib.util.spec_from_file_location('atm_prose',B)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    values=dict(m.FILES)
    def change(name,old,new=''):
        assert values[name].count(old)==1,(name,old)
        values[name]=values[name].replace(old,new,1)
    change('elsarticle-template-harv.tex',
        '결과는 이미 관찰한 평가 기간의 재분석이며, 시간 블록과 학습 불확실성에 대한 한계를 갖는다. 실제 지연이나 수용량 개선을 검증한 결과로 해석하지 않는다.',
        '이 결과는 다계층 운항량 전망의 정확도를 공항별 효과와 운영 조건에 따라 평가할 필요성을 보여준다.')
    i='sections/01_introduction.tex'
    change(i,'이는 공식 운영계획의 활용 구조에서 도출하는 예측 정보의 요구조건이며, 불일치로 인한 실제 지연이나 비용을 정량화한 결과는 아니다.')
    change(i,'그러나 이들 결과를 일별 공항 운항량의 다계층 보정에 그대로 적용할 수는 없다. 예측 대상과 시간 단위가 다르고, 전체 평균 개선이 개별 공항이나 운항량이 많은 날의 개선을 뜻하지 않기 때문이다.',
        '이들 연구는 서로 다른 예측 대상과 시간 단위를 다룬다. 일별 운항량의 다계층 전망에서는 전체 평균과 함께 공항별·운항량 조건별 효과를 살펴볼 필요가 있다.')
    change(i,'평가 대상은 이전에 관찰한 기간에 대한 재분석이며, 기존 18개 모형의 Test 적합 기반 비교는 부록에 별도로 제시한다.')
    old=values[i][values[i].index('분석 범위는 공항에서 표본 전체까지'):]
    change(i,old,'본 연구는 표본 공항의 출발·도착 횟수를 지리적으로 집계한 4계층에서 계획을 위한 운항량 전망을 평가한다.')
    a='sections/02_literature_review/21_multilevel_planning.tex'
    change(a,'이 사례는 광역 교통 전망과 개별 운영 주체의 계획이 실제로 함께 다뤄진다는 근거다. 여기서 55개 공항은 해당 NOP의 참여 규모이며 본 연구의 71개 표본 공항 수와 구분한다.')
    change(a,'교통 전망은 각 주체의 처리 능력과 대조되는 계획 정보이며, 이 규정의 계획 연계 요구 자체를 통계적 합계 정합성의 의무로 해석하지 않는다.',
        '교통 전망은 각 주체의 처리 능력과 대조되는 계획 정보다.')
    change(a,'실제 운영 연계는 시간·경로·수용량 제약까지 포함하므로 운항량 합계만으로 완성되지는 않는다.',
        '운영계획의 연계는 교통량과 함께 시간·경로·수용량을 조정하는 과정이다.')
    a='sections/02_literature_review/22_forecasting_models.tex'
    change(a,'다만 특정 공항의 시간별 처리량 예측과 여러 공항의 일별 집계 보정은 서로 다른 과업이다. 해당 연구의 기상 입력과 궤적 정보를 본 실험이 사용한 것처럼 해석하지 않는다.')
    change(a,'공항을 국가·지역으로 합산하는 계층과는 구조가 다르며, 공항 간 의존성을 학습한다는 사실만으로 상·하위 예측의 합계가 일치하는 것은 아니다.',
        '그래프 기반 예측은 공항 간 관계를 모형화하고, 계층 보정은 상·하위 예측의 집계 관계를 조정한다.')
    start=values[a].index('따라서 선행연구에서 보고한 정확도를')
    change(a,values[a][start:], '이들 연구는 도착 과정, 기상에 따른 실현 처리량, 공항 네트워크의 도착량을 분석한다. 본 연구의 대상은 일별 출발·도착 횟수와 그 지리적 집계다.')
    a='sections/02_literature_review/23_forecast_reconciliation.tex'
    change(a,'본 연구의 일별 공항 운항 횟수, 28일 예측, 공항 수준의 악화 분포와 운영 부담 조건에 관한 결론으로 그대로 옮길 수 없다. 본 연구는 항공 분야에 계층 보정을 처음 적용한다고 주장하기보다, 일별 운항량에서 정합적인 전망을 구성할 때 발생하는 정확도 변화와 그 조건을 검토한다.',
        '본 연구는 일별 공항 운항 횟수의 28일 예측을 대상으로 보정 효과의 공항별 분포와 운항량 조건에 따른 차이를 검토한다.')
    a='sections/02_literature_review/24_empirical_position.tex'
    change(a,'2계층과 4계층의 비교나 실제 지연 감소를 검증한 문제로 확대하지 않는다.')
    change(a,'실증 범위는 누출 수정 재실험이 완료된','주 분석은')
    change(a,'그래프 기반 모형과의 직접 비교를 수행한 것은 아니다.')
    change(a,'이미 관찰한 평가 기간의 재분석이라는 한계와 기존 18개 모형의 Test 적합 기반 결과는 주 비교와 구분한다.')
    a='sections/03_method/31_hierarchical_forecasts.tex'
    change(a,'원형 Base는 잔차 head나 외부 경제정보를 추가하지 않은 예측이다.', '기본모형의 출력을 Base로 표기한다.')
    a='sections/03_method/33_condition_analysis.tex'
    change(a,'코로나 시기의 수준 변화를 정규 계절성과 혼합하지 않기 위한 참조 기간이며, 이 선택의 민감도는 별도로 검증하지 않았다.',
        '참조 기간은 코로나 이전인 2018--2019년으로 설정했다.')
    change(a,'같은 공항을 합계에 포함해 발생하는 자기 상관을 피한다.')
    change(a,'국가 내 비중은 소속 국가의 표본 운항량 중 해당 공항의 비중이며 실제 국가 전체 점유율이 아니다.',
        '국가 내 비중은 소속 국가의 표본 운항량 중 해당 공항의 비중이다.')
    change(a,'이는 과거 기준 고운항량일이며 실제 혼잡이나 미충족 수요를 뜻하지 않는다.')
    change(a,'로 정의하며, 실제 수용량 제약으로 해석하지 않는다.', '로 정의한다.')
    change(a,'마지막으로 각 발행 원점의',
        '부호 있는 평균 편향은 $100\\sum(\\hat y-y)/\\sum y=O-U$로 계산한다. 음수 비율은 전체 공항 예측 중 음수인 값의 비중이다. 마지막으로 각 발행 원점의')
    a='sections/04_experiment/41_data_and_temporal_design.tex'
    change(a,'완비 표본의 선정은 이미 정해진 분석 자료의 특성이며 미관측 공항 전체로의 일반화와 구분한다.')
    change(a,'Europe은 모든 유럽 공항이나 고유 항공편의 총량이 아니다.', 'Europe은 표본 71개 공항의 출발·도착 횟수 합계다.')
    change(a,'기존 확장 파이프라인은 2018--2020년 OOF와 2021년 설정 검증도 생성했으나, 본 원형 Base 분석에는 OOF 잔차 head를 추가하지 않는다. 모형별 기본 후보는 1개였으며 광범위한 하이퍼파라미터 최적화 결과가 아니다.',
        '모형별 기본 설정은 한 가지씩 사용했다.')
    change(a,'이 Test는 이전 분석에서 이미 관찰했으므로 누출을 수정한 재분석이지 새로운 미사용 holdout은 아니다.')
    a='sections/04_experiment/42_models_and_comparisons.tex'
    change(a,'이 네 모형은 이전 결과와 구현 범위를 고려한 대표 사례이므로 미관측 자료에서 최적 모형을 선정한 실험으로 해석하지 않는다.')
    change(a,'사전 고정 방법의 성능을 평가하며 Test에서 방법을 다시 고르지 않는다.', '네 보정 방법을 고정해 평가한다.')
    start=values[a].index('기존 18개 모형 실험에는')
    change(a,values[a][start:],'기존 18개 모형의 사후 비교 결과는 \\ref{app:historical}에 제시한다.')
    a='sections/04_experiment/43_evaluation.tex'
    change(a,'노드별 WAPE의 단순 평균과 구분하고, 같은 운항량을 여러 수준에서 반복 반영하는 전체 계층 합산 지표를 주 순위로 사용하지 않는다.',
        '공항·국가·지역·표본 전체의 WAPE를 수준별로 계산한다.')
    change(a,'과거 P90을 적용했으므로 Test의 상위 10\\%와 같지 않다.',
        '표의 low/middle/high는 특성별 3분위, all/historic\\_high/other는 전체·고운항량·나머지 조건이다. 공항별 $\\Delta$WAPE의 절댓값이 $10^{-8}$\\%p 이내이면 동일로 분류한다.')
    start=values[a].index('불확실성 분석은 네 모형의')
    change(a,values[a][start:],
        'MinT-S와 Base의 차이에 대해 전체·고운항량·나머지 조건별 95\\% 신뢰구간을 산출한다. 고정된 예측 쌍을 원점 단위 circular moving block으로 4,000회 재표집하며, 한 원점의 28개 시차와 모든 공항을 함께 유지한다. 블록 길이는 4·8·13개 주간 원점이다. 각 모형·조건의 개별 구간을 계산한다.')
    a='sections/05_results/51_level_and_airport_accuracy.tex'
    change(a,'수정 재실험의 원형 Base 결과다.', '공항 수준 예측 정확도를 보여준다.')
    change(a,'동일 보정에서 공항과 상위 수준의 성과가 함께 개선된다고 가정할 수 없다. 이 결과는 현재 4계층에서의 보정 비교이며, 중간 계층을 제거한 결과와의 비교는 아니다.',
        '보정 효과는 집계 수준에 따라 방향이 달랐다.')
    change(a,'전체 pooled 오차가 낮아져도 공항별 일률적 개선을 뜻하지 않는다.',
        '개선과 악화가 같은 모형의 공항들에서 함께 나타났다.')
    change(a,'이 값은 부호 있는 평균 오차와 비음수성에 관한 결과이며 절대오차 감소를 직접 뜻하지 않는다.')
    change(a,'ResNet-18의 구간은 모두 음수였으나 개별 조건부 구간이며 인과적 효과나 다중비교 유의성을 뜻하지 않는다.',
        'ResNet-18의 구간은 세 블록 길이에서 모두 음수였다.')
    change(a,'\\caption{71개 공항의 MinT-S 대비 Base WAPE 차이. 음수가 개선이며 각 공항을 동일한 한 사례로 표시했다.}',
        '\\caption{공항별 보정 전후 WAPE 차이}')
    a='sections/05_results/52_airport_characteristics.tex'
    change(a,'그룹 pooled 효과와 그룹 내 악화 공항 수를 함께 해석해야 한다.')
    change(a,'따라서 강한 계절성을 보편적인 보정 이득의 조건으로 해석할 수 없다.',
        '높은 계절성 그룹에서 DLinear와 OLinear의 효과는 반대 방향이었다.')
    change(a,'이 표들은 탐색적 기술통계이며 특성 간 상관이나 국가별 군집을 통제한 효과 추정은 아니다.')
    change(a,'상관의 방향이 모형마다 다르므로 공항 유형만으로 보정 효과를 일반화하지 않는다.',
        '국가 동조성과 보정 효과의 관계는 모형별로 방향이 달랐다.')
    change(a,'주간 계절성·국가 비중을 포함한 전체 수치는 동봉 자료에 보존했다.')
    a='sections/05_results/53_operating_conditions.tex'
    change(a,'따라서 전체 평균의 방향을 모든 시차에 적용할 수 없다. 이 표는 일별 오차를 합산한 결과로, 뒤의 주간 총량 결과와 다른 평가다.',
        'DLinear의 개선은 중장기 시차에서 더 컸다.')
    change(a,'두 조건의 점추정 차이를 직접적인 통계적 상호작용으로 해석하지 않는다.')
    change(a,'\\caption{과거 고운항량 기준 초과일과 나머지 날의 pooled WAPE 변화. 각 조건은 실제 대상일 운항량으로 사후 구분했다.}',
        '\\caption{운항량 조건별 WAPE 변화}')
    change(a,'부족·과잉의 실제 비용을 측정하지 않았으므로 어느 방향의 변화가 운영상 더 유리한지는 단정하지 않는다.')
    change(a,'절대오차 분위수는 공항 규모에 영향을 받으며 정규화 지표도 동봉 CSV에 제시한다.')
    change(a,'주간 총량은 일별 오차가 상쇄되는 성질이 있으며, 일별 정확도나 시간대별 피크 처리 성능을 대신하지 않는다.',
        '주간 총량에서는 일별 오차가 상쇄되면서 DLinear의 개선 폭이 커졌다.')
    values['sections/06_discussion.tex']=r'''\section{Discussion}
\label{sec:discussion}
계층 보정의 효과는 기본모형, 집계 수준, 공항 및 예측 시차에 따라 달랐다. DLinear와 ResNet-18은 전체 공항 WAPE가 낮아졌지만 일부 공항에서는 악화했고, ResNet-18은 Europe 수준에서 오차가 커졌다. DLinear의 개선은 중장기 시차에 집중됐다. 이러한 결과는 정합성을 확보하는 과정에서 각 수준과 공항의 정확도를 함께 평가해야 함을 보여준다.

운영계획에 활용할 전망에서는 오차의 방향과 발생 조건도 중요하다. DLinear는 고운항량일의 과소예측을 줄였고, OLinear는 과소예측 감소와 과대예측 증가가 함께 나타났다. 공항별 처리 규모를 전망하는 목적에 따라 이 차이의 의미가 달라진다. 정합성은 총량과 공항별 구성을 연결하고, 조건별 정확도는 그 전망의 오차가 어디에서 발생하는지 보여준다.

본 분석은 네 대표 모형과 이미 검토한 평가 기간을 대상으로 한 탐색적 재분석이다. 2022년 공분산 추정에는 48개 오차 벡터를 사용했고, 고정 예측의 재표집 구간은 학습·추정 불확실성을 포함하지 않는다. 공항 특성과 큰 오차 기준의 민감도, 미사용 기간의 검증은 후속 과제다. 또한 지리적 운항량 집계에서 얻은 결과를 실제 공역·수용량 계획에 연결하려면 시간대별 수요와 운영 제약을 함께 평가해야 한다.'''
    values['sections/07_conclusion.tex']=r'''\section{Conclusion}
본 연구는 다계층 공항 운항량 전망에서 계층 보정의 정확도 효과를 수준별·공항별·운항량 조건별로 평가했다. 과거 구간에서 보정행렬을 추정한 네 대표 모형에서 MinT-S는 DLinear와 ResNet-18의 전체 공항 WAPE를 낮췄고 OLinear에서는 높였다. 개선된 모형에서도 일부 공항은 악화했으며 공항 특성과 예측 시차에 따라 효과가 달랐다.

다계층 운항량 전망의 평가는 집계 정합성, 수준별 정확도, 공항별 효과 분포 및 오차 방향을 함께 다뤄야 한다. 이러한 평가를 통해 총량과 공항별 전망의 일관성을 확보하면서 운영 조건에 따른 예측 오차를 파악할 수 있다.'''
    a='sections/03_method/30_method.tex'
    change(a,'\\caption{기본 예측, 과거 오차 기반 보정 및 조건별 평가의 구성. 모든 Test 예측은 확정된 모형과 보정행렬을 사용한다.}', '\\caption{연구 절차}')
    a='sections/appendix/_1_notation.tex'
    change(a,'월과 요일 계수는 운항량의 정규 변동을 기술하기 위한 것으로 인과적 효과가 아니다.')
    a='sections/appendix/_2_corrected_results.tex'
    change(a,'이 수치 처리는 음수 예측을 제거하는 제약이 아니다.')
    a='sections/appendix/_3_historical_results.tex'
    change(a,'선택기법이나 Test-best 결과는 포함하지 않는다.')
    start=values[a].index('기존 실험은 Test 적합 문제와')
    end=values[a].index('\\input{tables/a_historical_core}',start)
    change(a,values[a][start:end],
        '이 사후 실험은 평가 구간의 오차로 보정 통계량을 추정했다. 평가 정답 범위는 2023-01-01--2026-03-28이다. 기본 학습과 공분산의 시차 규칙도 본문 실험과 다르다.\n')
    values['sections/appendix/_4_provenance.tex']=r'''\section{Data and Code Availability}
\label{app:provenance}
EUROCONTROL의 공항 교통량 자료를 사용했다 \citep{eurocontrolTraffic}. 성능표와 조건별 분석의 원자료는 동봉한 \texttt{data/}의 CSV에 제공한다. \texttt{source\_manifest.json}에는 파일 출처와 해시를 기록했다. 재현 절차와 실행 설정은 프로젝트의 README에 정리했다.'''
    # Remove explanatory footers from tables. Definitions are in Methods/Evaluation.
    table_files=list((P/'tables').glob('*.tex'))
    footers=[]
    footer_re=re.compile(r'\s*\\par\\smallskip\\begin\{minipage\}\{\\textwidth\}\\footnotesize\s*(.*?)\\end\{minipage\}',re.S)
    for f in table_files:
        text=f.read_text()
        footers.extend((str(f.relative_to(P)),x) for x in footer_re.findall(text))
        text=footer_re.sub('',text)
        text=re.sub(r'\\caption\{[^\n]*\}',lambda _:r'\caption{'+CAPTIONS[f.stem]+'}',text,count=1)
        if f.name=='literature_scope.tex':values['tables/literature_scope.tex']=text.strip()
        else:f.write_text(text)
    # Retain units in table headings without explanatory paragraphs below them.
    header_code="    caption=TABLE_CAPTIONS.get(filename,caption)\n    headers=[h.replace('$\\\\Delta$WAPE','$\\\\Delta$WAPE(\\\\%p)') if h=='$\\\\Delta$WAPE' else h for h in headers]\n"
    code=B.read_text()
    node=next(n for n in ast.parse(code).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FILES' for t in n.targets))
    lines=code.splitlines(keepends=True)
    block='FILES={\n'+''.join(repr(k)+":r'''"+v.strip()+"''',\n" for k,v in values.items())+'}\n'
    code=''.join(lines[:node.lineno-1])+block+''.join(lines[node.end_lineno:])
    code=code.replace('def tex_table(filename,caption,label,frame,headers,note=\'\',digits=3):\n',
        'TABLE_CAPTIONS = '+repr(CAPTIONS)+'\n\n\ndef tex_table(filename,caption,label,frame,headers,note=\'\',digits=3):\n'+header_code,1)
    old=".replace('NOTE',r'\\par\\smallskip\\begin{minipage}{\\textwidth}\\footnotesize '+note+r'\\end{minipage}' if note else '')"
    assert old in code
    code=code.replace(old,".replace('NOTE','')",1)
    compile(code,str(B),'exec');B.write_text(code)
    for name,text in values.items():(P/name).write_text(text.replace('Appendix~\\ref','\\ref').strip()+'\n')
    spec=importlib.util.spec_from_file_location('atm_prose_final',B)
    new=importlib.util.module_from_spec(spec);spec.loader.exec_module(new);new.tables()
    # Capture removed/replaced prose verbatim outside the manuscript.
    changed=[]
    notes=[]
    for name,old in original.items():
        after=(P/name).read_text()
        if old==after:continue
        changed.append(name)
        if name.startswith('tables/'):
            extract=lambda s:s.split(r'\midrule',1)[1].split(r'\bottomrule',1)[0]
            assert extract(old)==extract(after),(name,'numeric rows changed')
            continue
        removed=[]
        for tag,i1,i2,j1,j2 in difflib.SequenceMatcher(a=old.splitlines(),b=after.splitlines()).get_opcodes():
            if tag in ['delete','replace']:removed.extend(old.splitlines()[i1:i2])
        if removed:notes.append('### '+name+'\n\n```tex\n'+'\n'.join(removed)+'\n```\n')
    checklist='''# 원고 문체·캡션 분리 체크리스트

작성일: 2026-11-06

## 적용 완료

- [x] 초록·서론·결과·결론의 반복적인 해석 금지 문구를 삭제하거나 관찰 결과 중심으로 수정.
- [x] “이번에 실행하지 않았다”, “완료된 범위”, “원고 작성에서 검증했다” 등의 작업 기록을 원고 밖으로 이동.
- [x] 표·그림 캡션은 대상·비교·단위 위주의 짧은 제목으로 통일.
- [x] 표 아래의 반복 주석을 제거하고 지표·그룹·동일 판정 기준을 방법·평가 절에 모음.
- [x] 데이터 정의, 시간 분리, 효과의 부호, 개별 신뢰구간 등 해석에 필요한 사실은 원고에 유지.
- [x] 이미 검토한 Test, 네 대표 모형, 적은 공분산 표본과 조건부 Bootstrap의 한계는 Discussion 한 문단에 통합.
- [x] 기존 18개 사후 실험이 Test 오차로 보정 통계량을 추정했다는 사실은 부록 도입에 유지.
- [x] 공항별 악화·시차별 악화·음수 예측·0을 포함하는 구간 등 불리한 결과를 유지.
- [x] 기여점 itemize 3개, 수치 데이터, 인용 및 교차참조 유지.
- [x] 생성 스크립트를 수정해 재생성 시 삭제 문구와 긴 주석이 다시 들어오지 않도록 반영.

## 제출 전 연구 범위 확인

- [ ] 전체 18개 모형의 과거 오차 기반 재실험으로 확대할 경우 본문 범위 갱신.
- [ ] 2/3/4계층 비교를 실행하기 전 중간 계층의 추가 가치를 입증했다고 쓰지 않기.
- [ ] 지연·수용량·비용 자료를 평가하기 전 실제 운영 성과 개선을 주장하지 않기.
- [ ] 비음수 제약을 적용할 경우 정합성과 성능을 다시 확인.
- [ ] 하위그룹·조건 차이의 유의성을 주장하려면 해당 검정과 다중비교 범위를 먼저 정하기.
- [ ] 미사용 기간 검증, 참조 기간·큰 오차 임계값 민감도를 후속 연구에서 점검.

## 문장 점검 기준

- [ ] 각 문단은 배경·방법·결과·해석 중 하나를 중심으로 쓰기.
- [ ] “해석하지 않는다”, “주장하지 않는다”, “보장하지 않는다”가 반복되면 연구 범위 또는 구체적인 결과로 바꾸기.
- [ ] 결과 문단의 마지막을 자동적인 경고·유보 문장으로 마무리하지 않기.
- [ ] 이미 정의한 단위와 그룹을 표마다 다시 설명하지 않기.
- [ ] 캡션에 결과 해석·검증 이력·미실행 목록을 넣지 않기.
- [ ] 실험 조건의 차이와 중요한 한계는 삭제해 숨기지 않고 적절한 한 곳에 명시하기.

## 원고에서 분리한 검토 문구

아래 문구는 삭제·축약한 위치를 확인하기 위한 원문 기록이다. 문단을 재작성한 경우 같은 문단의 유지된 내용도 함께 들어 있을 수 있다. 과학적 정의와 주요 한계의 최종 위치는 위 적용 완료 항목을 따른다.

'''
    checklist+='\n'.join(notes)
    checklist+='\n## 표 하단에서 이동한 주석\n\n'
    for name,text in footers:checklist+='### '+name+'\n\n```tex\n'+text.strip()+'\n```\n\n'
    (P/'editorial_checklist.md').write_text(checklist)
    result={'status':'applied','changed_tex_files':changed,'table_footers_removed':len(footers),
        'numeric_table_rows_unchanged':True,'checklist':'editorial_checklist.md','new_experiments':False}
    (P/'editorial_cleanup.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({'changed_files':len(changed),'removed_table_footers':len(footers),'numeric_rows_unchanged':True}))


if __name__=='__main__':main()
