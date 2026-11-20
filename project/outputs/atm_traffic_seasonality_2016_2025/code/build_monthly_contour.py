from pathlib import Path
import os,json
os.environ['MPLCONFIGDIR']='/tmp/atm_contour_mpl'
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
O=Path(__file__).resolve().parents[1]
d=pd.read_csv(O/'data/monthly_profiles.csv');z=d.pivot(index='year',columns='month',values='normalized_mean_daily_movements').reindex(index=range(2016,2026),columns=range(1,13))
assert z.shape==(10,12) and not z.isna().any().any()
x=np.linspace(1,12,221);y=np.linspace(2016,2025,181)
a=np.array([np.interp(x,np.arange(1,13),row) for row in z.to_numpy()]);fine=np.array([np.interp(y,np.arange(2016,2026),a[:,j]) for j in range(len(x))]).T
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(11,6.5),layout='constrained');lo=np.floor(z.to_numpy().min()*10)/10;hi=np.ceil(z.to_numpy().max()*10)/10
cf=ax.contourf(x,y,fine,levels=np.linspace(lo,hi,65),cmap='RdBu_r',norm=TwoSlopeNorm(vmin=lo,vcenter=1,vmax=hi))
cs=ax.contour(x,y,fine,levels=np.arange(.2,hi+.01,.2),colors='#424242',linewidths=.55,alpha=.65);ax.clabel(cs,fmt='%.1f',fontsize=8,inline=True)
ax.contour(x,y,fine,levels=[1],colors='black',linewidths=1)
ax.set(xticks=range(1,13),xticklabels=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],yticks=range(2016,2026),xlabel='Month',ylabel='Year',title='Monthly traffic seasonality, 2016–2025')
ax.invert_yaxis();c=fig.colorbar(cf,ax=ax,pad=.025);c.set_label('Mean daily movements / annual mean');c.set_ticks(np.arange(lo,hi+.01,.2))
fig.get_layout_engine().set(rect=(0,.06,1,1));fig.text(.08,.025,'Contours between monthly and annual observations use linear interpolation; black contour = annual mean.',fontsize=9)
for ext in ['png','pdf']:fig.savefig(O/ext/('monthly_contour_plot.'+ext),bbox_inches='tight',**({'dpi':220} if ext=='png' else {}))
plt.close(fig)
(O/'monthly_contour_notes.md').write_text('''# Monthly contour plot

入力は既存 monthly_profiles.csv。2016–2025年、月別日平均/各年日平均の120観測。月・年の間を線形補間し、塗り分けと等高線を表示。黒線は1。補間領域は追加観測や統計推論ではない。年別正規化なので年をまたぐ絶対運航量は比較できない。原稿未変更。
'''.replace('入力は既存 monthly_profiles.csv。2016–2025年、月別日平均/各年日平均の120観測。月・年の間を線形補間し、塗り分けと等高線を表示。黒線は1。補間領域は追加観測や統計推論ではない。年別正規化なので年をまたぐ絶対運航量は比較できない。原稿未変更。','기존 data/monthly_profiles.csv의 2016–2025년 120개 관측 사용. 월별 일평균/연도 일평균을 월·연도 사이에서 선형 보간하여 표현한다. 검은 등고선은 1이다. 보간 영역은 추가 관측이나 통계 추론을 뜻하지 않는다. 연도별 정규화이므로 연도 간 절대 운항량 비교는 불가능하다. 원고는 변경하지 않았다.'))
print(O/'png/monthly_contour_plot.png')
