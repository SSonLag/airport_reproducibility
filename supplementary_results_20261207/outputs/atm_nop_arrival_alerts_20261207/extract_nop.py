from PIL import Image
import numpy as np, csv, json, datetime as dt, hashlib
from itertools import groupby
from pathlib import Path
# ICAO order, first date, and page read directly from the figures.
spec=[
(220,65,'2025-08-04',306,57,1185,513,'LCLK LCPH LFMN LGAV LGSA LGKR LGIR LGKF LGKO LGMK LGPZ LGRP LGSM LGZA LLBG EPKK LPPT LPPR LROP LYBE LEIB LEMG LEPA LTAI LTFJ EGKK EGLL'),
(221,65,'2025-08-11',365,63,1410,682,'LCLK LCPH LFLP LFMN EDDL EDJA LGAV LGSA LGKR LGIR LGKF LGKO LGMK LGPZ LGRP LGSM LGZA LLBG LICJ LPPT LPPR LROP LEIB LEMG LEPA LSGG LTAI LTBA LTFJ EGKK EGLL EGGW'),
(222,64,'2025-09-01',304,46,1137,357,'LCPH LFMN LGAV LGSA LGKR LGIR LGKF LGKO LGPZ LGRP LGSM LGZA EIDW LLBG LPPT LPPR LEMG LEPA LSGG LTAI LTFJ EGKK EGLL'),
(226,63,'2025-09-29',367,58,1329,237,'LFMN LGAV LGSA LGIR LGKO LGZA LPPT LEMG LEPA LTAI EGLL'),
(258,66,'2026-06-15',300,71,1099,329,'LQSA LGAV LGSA LGKR LGIR LGKF LGKO LGMK LGPZ LGRP LGSK LGZA LICC LPPT LEBL LEPA LTFJ EGKK EGLL'),
(259,64,'2026-06-22',298,71,1098,329,'LQSA LGAV LGSA LGKR LGIR LGKF LGKO LGMK LGPZ LGRP LGSK LGZA LPPT LEAL LEPA LTFM LTFJ EGKK EGLL'),
(260,64,'2026-06-29',298,72,1098,266,'LGAV LGSA LGKR LGIR LGKF LGKO LGMK LGPZ LGRP LGZA LPPT LEPA LTFJ EGKK EGLL')]
def gp(ii): return [int(np.median([q for j,q in g])) for _,g in groupby(enumerate(ii),lambda z:z[1]-z[0])]
summary={}
sources={int(e):(d,'https://www.eurocontrol.int/sites/default/files/'+p) for e,d,p in (s.split() for s in Path('sources').read_text().splitlines())}
rows=[]
for e,p,start,x,y,xlast,ylast,cc in spec:
 f=Path(f'{e}_{p}.png'); a=np.array(Image.open(f).convert('RGB')).astype(int)
 g=(a.max(2)-a.min(2)<=5)&(a[:,:,0]>=205)&(a[:,:,0]<=250)
 m=g[18:y-4].mean(0); xx=gp(np.flatnonzero((m>.55)&(np.arange(len(m))>=x)))
 if e==220: xx.remove(636)
 s=g[:,x-60:x-5].mean(1); yy=gp(np.flatnonzero((s>.70)&(np.arange(len(s))>=y-2)))
 if e==226: yy=[58]+yy
 xx+=[xlast]; yy+=[ylast]
 assert len(xx)==(28 if e==226 else 29) and 24<=min(np.diff(xx)) and max(np.diff(xx))<=43,(e,xx)
 assert len(yy)==len(cc.split())+1 and min(np.diff(yy))>=11,(e,yy)
 seq=[]
 for code,(y0,y1) in zip(cc.split(),zip(yy,yy[1:])):
  flags=''
  for j,(x0,x1) in enumerate(zip(xx,xx[1:])):
   inside=a[y0+(y1-y0)//4:y1-(y1-y0)//4,x0+5:x1-5]
   red=(inside[:,:,0]>220)&(inside[:,:,1]<110)&(inside[:,:,2]<110)
   ora=(inside[:,:,0]>220)&(inside[:,:,1]>=110)&(inside[:,:,1]<208)&(inside[:,:,2]<120)
   shares=np.array([1-red.mean()-ora.mean(),ora.mean(),red.mean()])
   assert shares.max()>.96,(e,code,j,shares)
   k=int(np.argmax(shares))
   flags+=str(k)
   d=dt.date.fromisoformat(start)+dt.timedelta(days=j)
   rows.append((e,sources[e][0],p,sources[e][1],str(d),code,k))
  assert set(flags)!={'0'},(e,code)
  seq.append(code+':'+flags)
 summary[e]=[sources[e][0],start,p,sources[e][1],hashlib.sha256(Path(f'{e}.pdf').read_bytes()).hexdigest(),seq]
with open('nop_alerts.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('edition released pdf_page source target airport severity'.split());w.writerows(rows)
Path('nop_input.json').write_text(json.dumps(summary,separators=(',',':')))
print([(e,len(a[-1]),sum(len(j.split(':')[1]) for j in a[-1])) for e,a in summary.items()])
