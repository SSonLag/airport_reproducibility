from pathlib import Path
import os,json
os.environ['MPLCONFIGDIR']='/tmp/atm_nonlinear_heatmap_mpl'
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm,Normalize,FuncNorm
O=Path(__file__).resolve().parents[1]
d=pd.read_csv(O/'data/monthly_profiles.csv');z=d.pivot(index='year',columns='month',values='normalized_mean_daily_movements').reindex(index=range(2016,2026),columns=range(1,13)).to_numpy()
assert z.shape==(10,12) and np.isfinite(z).all()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
span=float(np.max(np.abs(z-1)));linthresh=.1;tau=.15
# Rank is computed from the original 120 observed cells, not from interpolated data.
ranks=pd.Series(z.ravel()).rank(method='average').to_numpy().reshape(z.shape)
pct=(ranks-.5)/z.size
sym=SymLogNorm(linthresh=linthresh,linscale=1,base=10,vmin=-span,vmax=span)
tanh=FuncNorm((lambda v: np.tanh(v/tau),lambda u: tau*np.arctanh(np.clip(u,-1+1e-12,1-1e-12))),vmin=-span,vmax=span)
configs=[('A_symlog','A. SymLog around ratio 1',z-1,sym,f'SymLog of ratio − 1; linear threshold = {linthresh:g}'),('B_quantile','B. Empirical quantile rank',pct,Normalize(0,1),'Percentile rank among 120 monthly ratios (%)'),('C_tanh','C. Tanh compression around ratio 1',z-1,tanh,f'Tanh((ratio − 1) / {tau:g}); ticks show original ratio')]
def draw(ax,cfg):
 name,title,values,norm,label=cfg
 im=ax.imshow(values,cmap='RdBu_r',norm=norm,aspect='auto',interpolation='nearest')
 ax.set(xticks=range(12),xticklabels=months,yticks=range(10),yticklabels=range(2016,2026),xlabel='Month',ylabel='Year',title=title)
 ax.set_xticks(np.arange(-.5,12,1),minor=True);ax.set_yticks(np.arange(-.5,10,1),minor=True);ax.grid(which='minor',color='white',lw=.6);ax.tick_params(which='minor',length=0)
 cb=ax.figure.colorbar(im,ax=ax,pad=.025,fraction=.045)
 if name=='B_quantile':
  cb.set_ticks(np.linspace(0,1,6));cb.set_ticklabels(['0','20','40','60','80','100'])
 else:
  ratios=np.array([0,.2,.5,.8,.9,1,1.1,1.2,1.5,2,2.1]);ratios=ratios[(ratios>=1-span)&(ratios<=1+span)]
  if name=='C_tanh':ratios=np.array([.2,.8,.9,1,1.1,1.2,2]) # sparse tail ticks avoid overlap under saturation
  ticks=ratios-1;cb.set_ticks(ticks);cb.set_ticklabels([f'{q:g}' for q in ratios]);cb.ax.tick_params(labelsize=8)
 cb.set_label(label,fontsize=9)
 return im
for cfg in configs:
 fig,ax=plt.subplots(figsize=(11,6),layout='constrained');draw(ax,cfg)
 if cfg[0]=='B_quantile':note='Color encodes rank, not numerical distance; white marks the median rank, not necessarily ratio 1.'
 else:note='Monthly mean daily movements / annual mean; white = ratio 1. Color mapping is nonlinear.'
 fig.get_layout_engine().set(rect=(0,.065,1,1));fig.text(.08,.025,note,fontsize=9)
 for ext in ['png','pdf']:fig.savefig(O/ext/f'heatmap_{cfg[0]}.{ext}',bbox_inches='tight',**({'dpi':200} if ext=='png' else {}))
 plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(19,5),layout='constrained')
for ax,cfg in zip(axs,configs):draw(ax,cfg)
fig.suptitle('Monthly traffic seasonality, 2016–2025: alternative color normalizations',fontsize=15)
for ext in ['png','pdf']:fig.savefig(O/ext/f'heatmap_nonlinear_comparison.{ext}',bbox_inches='tight',**({'dpi':180} if ext=='png' else {}))
plt.close(fig)
d['empirical_percentile_rank_pct']=pct.ravel()*100;d['centered_ratio']=z.ravel()-1;d.to_csv(O/'data/heatmap_nonlinear_normalizations.csv',index=False)
(O/'heatmap_nonlinear_notes.md').write_text('''# 비선형 heatmap 비교

기존 monthly_profiles.csv의 연도×월 120개 비율을 그대로 사용. 2016–2025 모두 포함. 월별 일평균/해당 연도 일평균이 기준 값이다. 격자 보간이나 값 절단 없음.

- A: Z−1에 SymLogNorm 적용. linthresh=0.1, base=10, linscale=1. 기준 1 주변 ±0.1은 선형이고 그 밖은 로그 압축. 양·음 공통 대칭 범위를 사용하여 흰색은 정확히 1. Colorbar는 원래 비율 표시.
- B: 120개 값의 평균 순위로 (rank−0.5)/120 계산. 흰색은 중앙 순위이고 비율 1과 일치할 필요 없음. Colorbar는 백분위 순위를 표시. 값의 차이 대신 상대 순위를 비교.
- C: tanh((Z−1)/0.15) 색상 변환. 흰색은 1. Colorbar 위치는 변환하되 라벨은 원래 비율 표시. 꼬리에서 색상 차이가 강하게 압축됨.

세 버전 모두 원자료 값은 유지. 변환은 비교용 시각화 설정이며 모형·원고를 수정하지 않았다. PNG/PDF 개별 파일과 비교판 저장.
''')
print('Created A, B, C and comparison PNG/PDF')
