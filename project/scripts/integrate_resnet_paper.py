#!/usr/bin/env python3
"""Integrate completed CUDA results; never create placeholder scores."""
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd
from src.reexperiment import markdown_table
D=ROOT/'docs/paper_economic_latex_2026-11-02';E=ROOT/'outputs/resnet_extension_cuda_2026-11-02';M=ROOT/'outputs/full_metrics_2026-11-02'

def replace_table(s,name,table):return re.sub(r'<!-- TABLE_'+name+r'_START -->.*?<!-- TABLE_'+name+r'_END -->','<!-- TABLE_'+name+'_START -->\n'+table+'\n<!-- TABLE_'+name+'_END -->',s,flags=re.S)

def main():
 assert json.loads((E/'economic/completion.json').read_text())['status']=='complete'
 a=pd.read_csv(M/'three_path_all_metrics.csv');a=a[a.model.isin(['resnet18','resnet50'])];assert len(a)==8
 paths=['Baseline','Baseline+Recon','Economic','Economic+Recon'];scores={m:{p:float(a[(a.model==m)&(a.path==p)].iloc[0].WAPE_pct) for p in paths} for m in ['resnet18','resnet50']}
 comparison=pd.read_csv(D/'three_path_comparison.csv');assert len(comparison)==6
 names={'SEASONAL_NAIVE_7':'Seasonal-7','SEASONAL_NAIVE_12':'Seasonal-12','RESNET18':'ResNet-18','RESNET50':'ResNet-50'};comparison['Model']=comparison.Model.replace(names)
 info=pd.read_csv(E/'economic/accuracy.csv');info=info[info.horizon.eq('pooled')].pivot(index='family',columns='information',values='wape_pct').reset_index();info=info[['family','base','bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d']]
 info.columns=['Model','Base','Bias','History','Timing','GDP','GDP+ESI','GDP+ESI 30d']
 manifest=json.loads((E/'manifest.json').read_text());assert len(manifest['completed_models'])==18
 for lang in ['ko','en']:
  p=D/f'manuscript_{lang}.md';s=p.read_text();s=replace_table(s,'THREE_PATHS',markdown_table(comparison))
  if lang=='ko':
   method='### 4.5 시계열 ResNet\n\n일별 예측모형 18개 중 ResNet-18과 ResNet-50은 잔차 연결 합성곱 모형이다. ResNet[16]의 시간축 1차원 합성곱 변형을 사용했다. ResNet-18은 BasicBlock [2,2,2,2], ResNet-50은 Bottleneck [3,4,6,3]으로 구성하며 단계별 폭은 64/128/256/512다. 초기 7칸 합성곱과 max pooling, 단계별 잔차 연결, 전역 평균 pooling 뒤에 28일 다변량 직접 예측 head를 사용한다. 학습 구간에서 표준화한 364일 과거 운항량을 입력하고, 사전학습 가중치를 사용하지 않는다. 계층 수준별로 독립 학습하며 Adam 학습률 0.0001, MSE 손실, batch 32, 최대 100 epoch와 Validation WAPE 기준 patience 10을 적용했다. 시드 2021·2022·2023의 예측을 평균했다. 학습은 NVIDIA GeForce RTX 3070에서 CUDA로 수행했다. 두 모형에도 같은 Train 잔차모형·Validation 정보 조건 선택과 Test 계층 보정을 적용하여 경제정보 기준 예측은 기존 네 경우와 합쳐 여섯 경우다.\n\n'
   results='### 5.6 시계열 ResNet 결과\n\n'
   for m,n in [('resnet18','ResNet-18'),('resnet50','ResNet-50')]:
    v=scores[m];results+=f'{n}의 기준 WAPE는 {v[paths[0]]:.4f}%, 보정만은 {v[paths[1]]:.4f}%, 경제정보 추가만은 {v[paths[2]]:.4f}%, 결합 적용은 {v[paths[3]]:.4f}%였다. 보정만의 기준 대비 변화는 {v[paths[1]]-v[paths[0]]:+.4f}%p, 경제정보 추가만의 변화는 {v[paths[2]]-v[paths[0]]:+.4f}%p다. '
   results+='ResNet-18의 GDP+ESI는 기준 대비 WAPE를 2.7501%p, history 대비 1.8729%p 낮췄다. 두 비교의 개별 95% 구간은 각각 1.9438–3.6029%p와 0.9654–2.6323%p였으며, ResNet 두 모형과 기준/history의 네 비교로 구성한 별도 Holm 보정 p값은 약 0.002였다. ResNet-50은 경제정보 잔차모형의 강도가 0으로 선택되어 기준과 경제정보 추가 예측이 같았다. '
   results+='정보 조건별 WAPE는 부록 E, 절대·상대 오차 지표는 부록 D에 제시한다.\n\n'
   s=s.replace('일별 16개 모형의 계층 보정과 네 기준 예측의 경제정보 추가를 비교한다.','기존 16개와 ResNet 2개를 포함한 일별 18개 모형의 계층 보정과 여섯 기준 예측의 경제정보 추가를 비교한다.')
   s=s.replace('각 조건의 WAPE 차이를 산출한다.','각 조건의 WAPE 차이와 절대·상대오차를 산출한다.')
   s=s.replace('계층 보정은 기존 일별 16개 예측모형을 비교한다.','계층 보정은 기존 일별 16개와 ResNet 2개를 합쳐 18개 예측모형을 비교한다.').replace('네 경우를 평가하고, history와 timing 대조군을 함께 비교한다.','네 경우에 ResNet-18·ResNet-50을 추가한 여섯 경우를 평가하고, history와 timing 대조군을 함께 비교한다.')
   s=s.replace('경제정보를 추가한 네 기준 예측은 모두','경제정보를 추가한 기존 네 기준 예측은 모두').replace('경제정보 추가의 네 경우에서는 모두','기존 경제정보 추가의 네 경우에서는 모두')
   title='## 부록 E. ResNet 정보 조건별 결과';ref='[16] He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of CVPR*, 770–778. https://doi.org/10.1109/CVPR.2016.90'
   conclusion='ResNet-18·ResNet-50에도 동일한 세 처리 경로를 적용하여 총 18개 일별 모형과 여섯 경제정보 기준 예측을 비교했다. 전체 18개 중 MinT-S는 15개에서 WAPE를 낮췄고, 2개에서 같았으며 ResNet-18에서는 높였다. 경제정보 추가는 여섯 기준 예측 중 네 경우에서 악화, ResNet-18에서 개선, ResNet-50에서 동일한 결과였다.\n\n'
   discussion='### 6.4 모형별 처리 효과의 차이\n\nResNet 결과는 계층 보정과 경제정보 추가의 효과가 기준모형에 따라 달라짐을 보여준다. ResNet-18은 MinT-S 적용 후 WAPE가 높아졌지만 GDP+ESI 추가 후에는 낮아졌고, ResNet-50은 계층 보정 후 오차가 감소했으며 경제정보 추가 강도는 0이었다. ResNet-18의 공항 평균제곱오차는 보정 전 13119.6250에서 보정 후 43545.8628로 증가했다. 이를 노드별 평균오차 제곱과 중심화 오차 분산으로 나누면 전자는 6014.2161에서 38429.2340으로 증가하고 후자는 7105.4089에서 5116.6288로 감소했다. 집계 정합성을 만족하는 보정에서도 평균오차 증가가 전체 제곱오차를 키울 수 있음을 관측한 결과다. DLinear·OLinear에서의 경제정보 추가 악화와 ResNet-18에서의 개선을 함께 고려하면, 정보의 추가 예측력은 기준모형과 대조군을 명시해 평가해야 한다.\n\n'
  else:
   method='### 4.5 Temporal ResNet extension\n\nThe 18 daily forecasters include ResNet-18 and ResNet-50 as residual convolutional models. We adapt ResNet[16] to one-dimensional temporal convolutions. ResNet-18 uses BasicBlock stages [2,2,2,2] and ResNet-50 uses Bottleneck stages [3,4,6,3], with widths 64/128/256/512. A seven-position convolution and max pooling precede the residual stages; global average pooling feeds a direct 28-day multivariate forecasting head. Inputs contain 364 days of movement histories standardized on Train. No pretrained weights are used. Independent networks are fitted at each hierarchy level with Adam at 0.0001, MSE loss, batches of 32, at most 100 epochs, and Validation-WAPE early stopping with patience 10. Predictions average seeds 2021, 2022, and 2023. Training uses CUDA on an NVIDIA GeForce RTX 3070. The same Train residual heads, Validation information-condition selection, and Test reconciliation are applied to both networks, extending the four original economic references to six.\n\n'
   results='### 5.6 Temporal ResNet results\n\n'
   for m,n in [('resnet18','ResNet-18'),('resnet50','ResNet-50')]:
    v=scores[m];results+=f'{n} gives {v[paths[0]]:.4f}% WAPE at baseline, {v[paths[1]]:.4f}% with reconciliation alone, {v[paths[2]]:.4f}% with economic augmentation alone, and {v[paths[3]]:.4f}% in the combined path. Changes relative to baseline are {v[paths[1]]-v[paths[0]]:+.4f} percentage points for reconciliation and {v[paths[2]]-v[paths[0]]:+.4f} points for economic augmentation. '
   results+='For ResNet-18, GDP plus ESI reduces WAPE by 2.7501 points against the raw base and 1.8729 points against history, with individual 95% intervals of 1.9438–3.6029 and 0.9654–2.6323 points. Holm-adjusted p-values are approximately 0.002 in a separate four-comparison family covering the two ResNets and their raw/history controls. ResNet-50 selects zero augmentation strength, giving identical raw and economic forecasts. '
   results+='Appendix E reports information-condition WAPE; Appendix D provides absolute and average-relative errors.\n\n'
   s=s.replace('We evaluate the incremental predictive value of economic information for airport aircraft movements.','We evaluate the incremental predictive value of economic information for airport aircraft movements across 18 daily forecasters and six economic reference forecasts.')
   s=s.replace('availability-conditioned WAPE comparisons.','availability-conditioned WAPE comparisons and absolute and average-relative error checks.')
   s=s.replace('Reconciliation covers 16 existing daily forecasters.','Reconciliation covers 16 existing daily forecasters plus two ResNets, for 18 models.').replace('with history and indicator-age controls.','with history and indicator-age controls; adding ResNet-18 and ResNet-50 yields six economic reference forecasts.',1)
   s=s.replace('All four economic-augmentation cases have higher','The original four economic-augmentation cases have higher').replace('Economic augmentation raises WAPE for all four references.','Economic augmentation raises WAPE for all four original references.')
   title='## Appendix E. Temporal ResNet information conditions';ref='[16] He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of CVPR*, 770–778. https://doi.org/10.1109/CVPR.2016.90'
   conclusion='ResNet-18 and ResNet-50 receive the same processing paths, yielding 18 daily forecasters and six economic reference forecasts. MinT-S lowers WAPE for 15 of the 18 models, leaves two unchanged, and raises it for ResNet-18. Economic augmentation worsens four references, improves ResNet-18, and leaves ResNet-50 unchanged.\n\n'
   discussion='### 6.4 Model-dependent processing effects\n\nThe ResNet results show that reconciliation and economic augmentation have model-dependent effects. ResNet-18 deteriorates under MinT-S but improves with GDP plus ESI; ResNet-50 improves under reconciliation and selects zero economic-augmentation strength. ResNet-18 airport MSE rises from 13119.6250 to 43545.8628 after reconciliation. Decomposition into mean squared node bias and centered error variance gives a bias component rising from 6014.2161 to 38429.2340 and variance falling from 7105.4089 to 5116.6288. Thus the observed bias increase outweighs the centered-variance reduction even when aggregation constraints hold. The deterioration for DLinear/OLinear and improvement for ResNet-18 support evaluating additional economic information relative to an explicit baseline model and control set.\n\n'
  s=re.sub(r'### 4\.5 .*?(?=## 5\.)','',s,flags=re.S);pos=s.index('## 5.');s=s[:pos]+method+s[pos:]
  s=re.sub(r'### 5\.6 .*?(?=## 6\.)','',s,flags=re.S);pos=s.index('## 6.');s=s[:pos]+results+s[pos:]
  s=re.sub(r'### 6\.4 .*?(?=## 7\.)','',s,flags=re.S);pos=s.index('## 7.');s=s[:pos]+discussion+s[pos:]
  heading='## 7. 결론\n\n' if lang=='ko' else '## 7. Conclusion\n\n'
  if conclusion not in s:s=s.replace(heading,heading+conclusion)
  if '[16] He,' not in s:
   pos=s.index('## 부록 A.' if lang=='ko' else '## Appendix A.');s=s[:pos].rstrip()+'\n\n'+ref+'\n\n'+s[pos:]
  s=re.sub(r'## (?:부록|Appendix) E\..*','',s,flags=re.S).rstrip()+'\n\n'+title+'\n\n<!-- TABLE_RESNET_INFO_START -->\n'+markdown_table(info)+'\n<!-- TABLE_RESNET_INFO_END -->\n'
  p.write_text(s)
 print(json.dumps(scores,indent=2));(D/'resnet_path_scores.json').write_text(json.dumps(scores,indent=2))
if __name__=='__main__':main()
