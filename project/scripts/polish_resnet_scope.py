#!/usr/bin/env python3
"""Keep abstract, methods and conclusions consistent with the completed 18/6 scope."""
from pathlib import Path
import re
D=Path(__file__).resolve().parents[1]/'docs/paper_economic_latex_2026-11-02'
for lang in ['ko','en']:
 p=D/f'manuscript_{lang}.md';s=p.read_text()
 if lang=='ko':
  s=s.replace('기존 16개 모형의 MinT-S 적용 후 WAPE는 14개에서 감소하고 계절 기준선 2개에서는 같았다. 경제정보를 추가한 기존 네 기준 예측은 모두 기준 WAPE보다 높았다.','전체 18개 모형에서 MinT-S는 15개에서 WAPE를 낮췄고 두 계절 기준선에서는 같았으며 ResNet-18에서는 높였다. 경제정보 추가는 여섯 기준 예측 중 네 경우에서 오차를 높였고 ResNet-18에서는 낮췄으며 ResNet-50에서는 같았다.')
  s=s.replace('경제정보 및 결합 분석은 일별 DLinear·OLinear·7일 계절 기준선과 월별 전년 동월 기준선의 네 경우에 ResNet-18·ResNet-50을 추가한 여섯 경우를 평가하고, history와 timing 대조군을 함께 비교한다.','경제정보 및 결합 분석은 일별 DLinear·OLinear·ResNet-18·ResNet-50·7일 계절 기준선과 월별 전년 동월 기준선의 여섯 경우를 평가하고, history와 timing 대조군을 함께 비교한다.')
  s=s.replace('계층 보정 비교는 기존 일별 16개 예측모형에 적용한다. 경제정보 추가와 결합 분석의 일별 기준모형은 DLinear·OLinear와 최근 7일 반복 예측이다.','계층 보정 비교는 일별 18개 예측모형에 적용한다. 경제정보 추가와 결합 분석의 일별 기준모형은 DLinear·OLinear·ResNet-18·ResNet-50과 최근 7일 반복 예측이다.')
  s=s.replace('일별 기준모형 3개와 월별 기준선 1개에 대해 총 28개 조건을 평가한다.','일별 기준모형 5개와 월별 기준선 1개에 대해 총 42개 조건을 평가한다.')
  conclusion='''## 7. 결론

본 연구는 같은 공항 표본에서 일별 18개 예측모형의 계층 보정과 여섯 기준 예측의 경제정보·결합 적용을 비교했다. MinT-S는 15개 모형의 WAPE를 낮췄고 두 계절 기준선에서는 같았으며 ResNet-18에서는 높였다. 경제정보 추가는 네 기준 예측에서 악화, ResNet-18에서 개선, ResNet-50에서 동일한 결과였다.

DLinear·OLinear에서는 계층 보정만 적용한 WAPE가 각각 5.5222%, 4.7407%로 세 경로 중 가장 낮았다. 경제정보 추가만은 6.9785%, 6.3513%, 결합 적용은 6.6705%, 6.0488%였다. 경제정보 추가 후 계층 보정은 WAPE를 0.3080%p와 0.3024%p 줄였으나 기준 예측 대비 오차 증가는 남았다. 두 모형의 MAE·RMSE·평균 상대오차에서도 같은 방향이 관찰됐다.

ResNet-18의 경제정보 추가 개선과 보정만 적용한 경우의 악화는 처리 결과가 기준모형에 따라 달라짐을 보여준다. 결합 모형의 최종 성능은 입력정보 추가 후의 변화와 이후 보정 단계의 변화를 각각 계산해 평가해야 한다. 같은 평가일·기준 예측·정보 가용성 조건을 유지한 비교가 이 구분을 가능하게 한다.

'''
 else:
  s=s.replace('Across the 16 daily forecasters, MinT-S reduces WAPE for 14 and leaves two seasonal baselines unchanged. All four economically augmented references have higher WAPE than their bases.','Across all 18 daily forecasters, MinT-S reduces WAPE for 15, leaves two seasonal baselines unchanged, and raises error for ResNet-18. Economic augmentation worsens four of the six references, improves ResNet-18, and leaves ResNet-50 unchanged.')
  s=s.replace('Economic and combined comparisons cover daily DLinear, OLinear, and seven-day persistence, plus monthly previous-year persistence, with history and indicator-age controls; adding ResNet-18 and ResNet-50 yields six economic reference forecasts.','Economic and combined comparisons cover daily DLinear, OLinear, ResNet-18, ResNet-50, and seven-day persistence, plus monthly previous-year persistence, with history and indicator-age controls.')
  s=s.replace('Reconciliation is evaluated on 16 existing daily forecasters. Economic and combined daily baselines are DLinear, OLinear, and seven-day seasonal persistence.','Reconciliation is evaluated on 18 daily forecasters. Economic and combined daily baselines are DLinear, OLinear, ResNet-18, ResNet-50, and seven-day seasonal persistence.')
  s=s.replace('Three daily and one monthly baseline yield 28 forecast conditions.','Five daily and one monthly baseline yield 42 forecast conditions.')
  conclusion='''## 7. Conclusion

This study compares reconciliation across 18 daily forecasters and economic/combined augmentation on six reference forecasts. MinT-S reduces WAPE for 15 models, leaves two seasonal references unchanged, and raises error for ResNet-18. Economic augmentation worsens four references, improves ResNet-18, and leaves ResNet-50 unchanged.

For DLinear and OLinear, reconciliation alone gives the lowest WAPE among the three paths: 5.5222% and 4.7407%. Economic augmentation alone gives 6.9785% and 6.3513%, while the combined path gives 6.6705% and 6.0488%. Reconciliation of their economic forecasts reduces WAPE by 0.3080 and 0.3024 points, but errors remain above the raw bases. MAE, RMSE, and average-relative errors have the same direction for both models.

The improvement under economic augmentation and deterioration under reconciliation for ResNet-18 show that processing outcomes depend on the baseline model. Evaluating a combined forecast requires measuring the change after information augmentation and the subsequent change after reconciliation separately. Common evaluation dates, baseline predictions, and availability conditions support this comparison.

'''
 s=re.sub(r'## 7\..*?(?=## References)',lambda m:conclusion,s,flags=re.S)
 p.write_text(s)
print('Abstract, methods, contributions and conclusion aligned to 18 models / six economic references')
