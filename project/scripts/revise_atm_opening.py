#!/usr/bin/env python3
"""Revise Chapters 1--2 from checked operational and empirical sources."""
from pathlib import Path
import importlib.util
import json
import re

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/paper_ATM'
BUILDER=ROOT/'scripts/build_atm_manuscript.py'

OPENING=r'''\section{Introduction}
\label{sec:introduction}
실제 항공운영에서 교통량 전망은 앞으로 필요한 수용량을 판단하고 공항과 공역의 운영 준비를 조정하는 데 사용된다. 항공교통관리(Air Traffic Management; ATM)의 과제는 이러한 판단을 개별 공항과 네트워크 수준에서 연결하는 것이다. EUROCONTROL의 네트워크 운영계획(Network Operations Plan; NOP)은 공항과 지역관제센터(Area Control Centre; ACC)의 예상 교통 수요와 가용 수용량을 함께 검토한다. 매주 갱신되는 NOP Rolling Seasonal Plan은 향후 8주의 일별 예상 수요에 대응하도록 공항과 공역의 수용량을 조율하는 계획이다 \citep{eurocontrolNOP}. 교통량 예측은 이 과정에서 어디에 어느 정도의 운영 부담이 예상되는지 판단하는 기초 정보가 된다.

이러한 계획은 공항과 네트워크에서 각각 완결되지 않는다. SESAR의 공항 운영계획(Airport Operations Plan; AOP)은 항공사, 지상조업, 관제, 기상 및 공항운영 주체의 정보를 종합하며, NOP와의 연계는 공항의 자원 관리와 교통 수요·목표 시간의 조정을 네트워크 계획으로 연결한다 \citep{sesarAOP}. 유럽연합의 2019/123 시행규정도 NOP의 구성에 네트워크·ACC·주요 공항의 교통량 전망과 수용량 요구를 포함하고, 공항 및 항행서비스 제공자의 계획을 NOP와 연계하도록 기술한다 \citep{eu2019network}. 따라서 여러 수준의 전망이 같은 운영 상황을 설명할 수 있는지는 공항과 네트워크의 계획을 함께 해석하는 데 중요한 문제다.

수요와 수용량을 조정하는 관점에서 전망의 불일치는 계획의 전제를 다르게 만든다. 같은 대상과 기간에 대해 광역 전망은 운항 증가를 예상하지만 공항별 전망의 합에는 그 증가가 반영되지 않는다면, 두 수준에서 판단하는 예상 운영 부담이 달라진다. 공항별 준비 수준을 상위 총량과 대조하거나 광역 교통 증가가 어느 공항에 집중되는지 검토하기 위해서는 총량과 공항별 구성이 연결돼야 한다. 동시에 서로 일치하는 전망이라도 실제 운항량을 크게 벗어나면 필요한 운영 규모를 판단하는 정보로서 가치가 제한된다. 즉, 다계층 계획에 사용할 교통량 전망에는 정합성과 예측 정확도가 함께 요구된다. 이는 공식 운영계획의 활용 구조에서 도출하는 예측 정보의 요구조건이며, 불일치로 인한 실제 지연이나 비용을 정량화한 결과는 아니다.

계층적 정합성(hierarchical coherence)은 집계 관계를 갖는 전망에서 이 요구를 구체화한다. 동일한 공항 집합·기간·운항량 정의에 대해 공항별 예측의 합과 상위 예측이 일치하면, 광역 총량과 공항별 구성을 같은 수치 기준으로 해석할 수 있다 \citep{hyndman2021fpp,athanasopoulos2024review}. 계층 보정(forecast reconciliation)은 독립적으로 생성한 여러 수준의 예측을 이러한 집계 관계에 맞게 결합한다. 다만 공항 예측을 합산하는 Bottom-Up과 상위 예측까지 사용하는 보정은 모두 정합성을 확보하면서도 서로 다른 정확도를 보일 수 있다. MinT(minimum trace)의 오차 분산 최소화 성질도 모든 개별 공항의 정확도 개선을 보장하지 않는다 \citep{wickramasuriya2019mint}. 따라서 운영계획에 필요한 일관된 전망을 구성할 때 어떤 수준과 공항에서 정확도가 개선되거나 악화하는지 별도 검증이 필요하다.

이 문제는 실제 공항 자료에서 검토해야 한다. 유럽 공항의 도착 과정 예측과 시간별 공항 처리량 연구는 운항 스케줄과 기상 등 운영 조건을 다루며, 브라질의 월별 여객 계층 예측은 기본모형에 따라 보정 방법의 성능이 달라질 수 있음을 보여준다 \citep{lancia2020,feng2024,calixto2026}. 그러나 이들 결과를 일별 공항 운항량의 다계층 보정에 그대로 적용할 수는 없다. 예측 대상과 시간 단위가 다르고, 전체 평균 개선이 개별 공항이나 운항량이 많은 날의 개선을 뜻하지 않기 때문이다. 본 연구는 일별 운항량에서 보정 효과의 수준별 차이와 공항 특성·운항량 조건에 따른 차이를 검토한다.

'''

CHAPTER2={
'sections/02_literature_review/20_literature_review.tex':r'''\section{Literature Review}
\label{sec:literature}
본 장은 실제 운영계획에서 교통 전망을 사용하는 방식, 공항 교통량의 실증 예측 연구, 계층 보정의 원리와 항공 분야 적용을 검토한다. 예측 대상과 시간척도를 구분해 본 연구의 일별 운항량 실험이 다루는 범위를 정리한다.
\input{sections/02_literature_review/21_multilevel_planning}
\input{sections/02_literature_review/22_forecasting_models}
\input{sections/02_literature_review/23_forecast_reconciliation}
\input{sections/02_literature_review/24_empirical_position}''',
'sections/02_literature_review/21_multilevel_planning.tex':r'''\subsection{Traffic Forecasts in Operational Planning}
EUROCONTROL이 2026년 10월 30일 공개한 NOP Rolling Seasonal Plan은 350개 항공사, 68개 ACC, 55개 공항 및 43개 국가의 정보를 통합하고 향후 8주를 대상으로 매주 갱신된다. 계획의 역할은 일별 예상 교통 수요에 대응할 수 있도록 공항과 공역의 수용량을 관계자들과 조정하는 것이다 \citep{eurocontrolNOP}. 이 사례는 광역 교통 전망과 개별 운영 주체의 계획이 실제로 함께 다뤄진다는 근거다. 여기서 55개 공항은 해당 NOP의 참여 규모이며 본 연구의 71개 표본 공항 수와 구분한다.

이러한 연계의 제도적 구성은 2019/123 시행규정의 제9조와 부속서 VI에 제시돼 있다. 부속서 VI의 NOP 양식은 네트워크, 항행서비스 제공자와 ACC, 주요 공항의 교통 전망 및 수용량 요구를 함께 다룬다. ACC에 대해서는 교통 변화 시나리오별 필요 수용량과 관제 구역의 운영 구성 정보를, 공항에 대해서는 교통 전망과 활주로 구성별 수용량, 현재·예상 출발 및 도착 정보를 포함한다 \citep{eu2019network}. 교통 전망은 각 주체의 처리 능력과 대조되는 계획 정보이며, 이 규정의 계획 연계 요구 자체를 통계적 합계 정합성의 의무로 해석하지 않는다.

AOP는 개별 공항의 공동 운영계획으로 여러 운영 주체의 정보를 종합한다. 계획 진행과 실제 운영의 차이를 모니터링하고 정보를 갱신하며, NOP와의 통합은 자원 관리와 교통 수요·목표 시간 조정을 더 넓은 네트워크와 연계한다 \citep{sesarAOP}. 이 구조에서 전망의 정합성과 정확도는 관계자들이 예상 운영 부담을 함께 해석하기 위한 정보 요건으로 볼 수 있다. 실제 운영 연계는 시간·경로·수용량 제약까지 포함하므로 운항량 합계만으로 완성되지는 않는다.''',
'sections/02_literature_review/22_forecasting_models.tex':r'''\subsection{Empirical Airport Traffic Forecasting}
공항 예측 문헌은 같은 항공 교통을 다루더라도 목표 변수와 시간척도가 다르다. \citet{lancia2020}는 유럽 주요 8개 공항의 도착 자료를 이용해 비동질 Poisson 과정과 사전 스케줄을 반영한 확률 도착 과정을 비교했다. 이 연구는 도착 흐름의 통계적 성질을 재현하는 데 스케줄 기반 접근이 유용함을 보여준다. 분석 대상은 도착 과정이며 본 연구의 일별 출발·도착 합계와 구분된다.

\citet{feng2024}는 애틀랜타 공항의 시간별 운영 처리량을 대상으로 항공기 궤적과 대류성 기상 정보를 결합한 다중 분기 합성곱 모형을 평가했다. 이 실증은 실제 처리량을 과거 운항 패턴만이 아니라 기상과 교통 흐름의 조건에 연결해 분석한다는 점에서 중요하다. 다만 특정 공항의 시간별 처리량 예측과 여러 공항의 일별 집계 보정은 서로 다른 과업이다. 해당 연구의 기상 입력과 궤적 정보를 본 실험이 사용한 것처럼 해석하지 않는다.

공항 간 관계를 모형 내부에서 학습하는 접근도 있다. \citet{huang2025}는 중국 35개 공항의 2016년 시간별 자료를 이용해 향후 4시간의 도착량을 예측했다. 비행 스케줄과 소요시간에 기반한 그래프 및 동적 관계를 결합하고 실제 ATFM 자료에서 예측 성능을 평가했다. 이 접근에서 그래프는 공항 간 상호작용을 표현한다. 공항을 국가·지역으로 합산하는 계층과는 구조가 다르며, 공항 간 의존성을 학습한다는 사실만으로 상·하위 예측의 합계가 일치하는 것은 아니다.

따라서 선행연구에서 보고한 정확도를 동일한 항공 예측 성능처럼 직접 비교하지 않는다. 도착 과정, 시간별 실현 처리량, 네트워크 도착량 및 일별 출발·도착 합계의 차이를 먼저 구분해야 한다. 본 연구는 관측된 일별 운항량과 그 지리적 집계를 대상으로 하며, 실제 공역 흐름이나 제한이 없을 때의 잠재 수요를 예측한 것으로 표현하지 않는다.''',
'sections/02_literature_review/23_forecast_reconciliation.tex':r'''\subsection{Coherent Forecasts and Aviation Applications}
집계 관계를 갖는 여러 시계열에서 계층 예측은 각 수준의 전망을 동시에 제공하는 문제다. \citet{athanasopoulos2024review}는 정합성을 집계 제약의 충족으로 정의하고 계층 보정의 방법과 응용을 정리한다. Bottom-Up은 최하위 예측을 합산하고, 전체 수준을 사용하는 보정은 독립적으로 생성한 전망을 공통 제약 아래 결합한다. 이 구분은 총량과 공항별 전망을 함께 사용할 때 어떤 예측 정보를 유지하거나 수정하는지 판단하는 데 중요하다.

\citet{wickramasuriya2019mint}는 예측 오차 공분산을 이용하는 MinT를 제안하고 모의실험과 호주 관광 자료에서 평가했다. 오차의 불편성 등을 전제한 전체 공분산 trace 최소화는 개별 공항의 정확도가 반드시 개선된다는 명제와 다르다. 따라서 정합성 달성은 구조적 확인으로, 수준별·공항별 정확도는 별도의 실증 결과로 제시해야 한다.

항공 분야의 직접 적용으로 \citet{calixto2026}는 브라질의 월별 유상여객 자료에 두 가지 3계층 구조를 구성하고 ETS와 SARIMA 기본 예측에 여러 보정을 적용했다. 주요 분석은 2000--2019년 자료를 사용하며 국가·지역·주 또는 국내·국제 구분과 출발 지역을 집계한다. 기본모형에 따라 유리한 보정 방법이 달라지는 결과는 항공 자료에서도 방법의 효과를 일률적으로 가정할 수 없음을 보여준다. 이 논문은 온라인 공개된 연구로 2027년 1월 권호에 배정돼 있다.

이 선행연구의 대상은 월별 여객 수요다. 본 연구의 일별 공항 운항 횟수, 28일 예측, 공항 수준의 악화 분포와 운영 부담 조건에 관한 결론으로 그대로 옮길 수 없다. 본 연구는 항공 분야에 계층 보정을 처음 적용한다고 주장하기보다, 일별 운항량에서 정합적인 전망을 구성할 때 발생하는 정확도 변화와 그 조건을 검토한다.''',
'sections/02_literature_review/24_empirical_position.tex':r'''\subsection{Position of the Present Empirical Study}
Table~\ref{tab:literature-scope}는 주요 실증 연구와 본 연구의 대상을 구분한다. 공항 간 관계를 활용한 기본 예측과 집계 제약을 적용하는 사후 보정, 여객 수요와 운항 횟수, 시간별·월별·일별 과업의 차이를 기준으로 정리했다.
\input{tables/literature_scope}

이 비교에서 본 연구가 다루는 문제는 세 가지로 좁혀진다. 첫째, 같은 일별 운항량을 공항·국가·지역·표본 전체에서 전망할 때 정합성 확보에 따른 수준별 정확도 변화를 평가한다. 둘째, 동일한 4계층에서 공항 예측을 보존하는 Bottom-Up과 전체 계층 정보를 사용하는 보정을 비교해 평균 효과와 개별 공항의 개선·악화를 구분한다. 셋째, 과거 자료로 정의한 공항 특성과 운항량 조건에서 효과가 달라지는지 검토한다. 2계층과 4계층의 비교나 실제 지연 감소를 검증한 문제로 확대하지 않는다.

실증 범위는 누출 수정 재실험이 완료된 Seasonal-364, DLinear, OLinear, ResNet-18의 네 기본모형이다. 네 모형은 계절 참조, 분해 기반 선형 예측, 직교 변환 기반 예측, 1차원 합성곱 잔차 신경망의 대표 사례이며 그 방법적 원출처는 각각 \citet{hyndman2021fpp,zeng2023,yue2025olinear,he2016resnet}에 둔다. 그래프 기반 모형과의 직접 비교를 수행한 것은 아니다. 보정 통계량은 평가 이전 오차에서 추정하고 이후 예측에 고정 적용한다. 이미 관찰한 평가 기간의 재분석이라는 한계와 기존 18개 모형의 Test 적합 기반 결과는 주 비교와 구분한다.''',
'tables/literature_scope.tex':r'''\begin{table}[htbp]
\centering
\caption{주요 실증 연구의 대상과 본 연구의 비교 범위}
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
\par\smallskip\begin{minipage}{\textwidth}\footnotesize
이 표는 예측 과업의 범위를 비교하며 서로 다른 자료에서 보고한 정확도를 순위화하지 않는다. 선행연구에 사용된 기상·스케줄·궤적 자료를 본 실험의 입력으로 간주하지 않는다.
\end{minipage}
\end{table}'''
}

CUSTOM_REFS=r'''@misc{eu2019network,
author={{European Commission}}, year={2019},
title={Commission Implementing Regulation (EU) 2019/123: ATM Network Functions},
url={https://eur-lex.europa.eu/eli/reg_impl/2019/123/oj/eng},
note={Article 9 and Annex VI, including ACC and airport appendices; adopted 24 January 2019; accessed 5 November 2026}}

@article{athanasopoulos2024review,
author={Athanasopoulos, George and Hyndman, Rob J. and Kourentzes, Nikolaos and Panagiotelis, Anastasios},
title={Forecast reconciliation: A review}, journal={International Journal of Forecasting},
year={2024}, volume={40}, number={2}, pages={430--456},
doi={10.1016/j.ijforecast.2023.10.010}, url={https://doi.org/10.1016/j.ijforecast.2023.10.010}}
'''


def entry(text,key):
    return next(x.strip() for x in re.split(r'(?=@\w+\{)',text) if re.match(r'@\w+\{'+key+r',',x))


def main():
    text=BUILDER.read_text()
    spec=importlib.util.spec_from_file_location('atm_builder_revision',BUILDER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if 'sections/02_literature_review/24_empirical_position.tex' in module.FILES:
        print(json.dumps({'status':'already_applied','note':'Edit the manuscript generator for further revisions.'}))
        return
    old=module.FILES['sections/01_introduction.tex']
    tail=old[old.index('본 연구는 세 가지 연구 질문을 검토한다.'):]
    tail=tail.replace('셋째(RQ3), 이러한 효과는 공항 특성과 운항량 조건에 따라 어떻게 달라지며 과소·과대예측과 주간 총량에는 어떤 변화를 주는가?',
                      '셋째(RQ3), 이러한 효과는 공항 특성, 예측 시차 및 운항량 조건에 따라 어떻게 달라지는가?')
    revised={'sections/01_introduction.tex':OPENING+tail,**CHAPTER2}
    for name,value in revised.items():
        pattern=re.compile(re.escape(repr(name)+":r'''")+r".*?'''(?=,)",re.S)
        replacement=repr(name)+":r'''"+value+"'''"
        if name in module.FILES:
            text,n=pattern.subn(lambda _:replacement,text);assert n==1,name
        else:
            anchor="'sections/03_method/30_method.tex':r'''"
            assert anchor in text
            text=text.replace(anchor,replacement+',\n'+anchor,1)
        p=P/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value.strip()+'\n')
    # Keep additional references embedded in the generator as well as cas-refs.bib.
    source=(ROOT/'docs/paper_economic_latex_2026-11-02/cas-refs.bib').read_text()
    extra=[entry(source,k) for k in ['lancia2020','feng2024','huang2025']]
    extra.append(entry((ROOT/'docs/paper/cas-refs.bib').read_text(),'calixto2026'))
    extra.append(CUSTOM_REFS.strip())
    addition='\n\n'.join(extra)
    marker="    write('cas-refs.bib','\\n\\n'.join(selected))"
    assert marker in text
    text=text.replace(marker,"    selected.append("+repr(addition)+")\n"+marker,1)
    BUILDER.write_text(text)
    bib=P/'cas-refs.bib';bib.write_text(bib.read_text().rstrip()+'\n\n'+addition+'\n')
    print(json.dumps({'revised_files':list(revised),'new_reference_keys':6},ensure_ascii=False))


if __name__=='__main__':main()
