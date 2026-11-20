#!/usr/bin/env python3
"""Generate and verify bilingual before/after manuscripts, tables, figures and readable PDFs."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
from pathlib import Path
import re,json,hashlib,textwrap
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties,findfont
from matplotlib.textpath import TextToPath
from matplotlib.ft2font import FT2Font
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'docs/paper_economic_comparison_2026-11-02';S=ROOT/'outputs/strong_economic_overlay_2026-11-02';P=ROOT/'outputs/economic_information_2026-11-02'

def table(d):
 def fmt(v):return f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None))

def replace_table(text,name,frame):
 start=f'<!-- TABLE_{name}_START -->';end=f'<!-- TABLE_{name}_END -->';block=start+'\n'+table(frame)+'\n'+end
 if '{{TABLE_'+name+'}}' in text:return text.replace('{{TABLE_'+name+'}}',block)
 assert start in text,f'Missing table {name}'
 return re.sub(re.escape(start)+r'.*?'+re.escape(end),lambda m:block,text,flags=re.S)

def pdf_render(path,language):
 font='/mnt/c/Windows/Fonts/malgun.ttf' if language=='ko' else findfont('DejaVu Sans')
 bold='/mnt/c/Windows/Fonts/malgunbd.ttf' if language=='ko' else findfont(FontProperties(family='DejaVu Sans',weight='bold'))
 if not Path(bold).exists():bold=font
 assert Path(font).exists()
 fallback=findfont('DejaVu Sans');fallback_bold=findfont(FontProperties(family='DejaVu Sans',weight='bold'))
 font_faces={p:FT2Font(p) for p in {font,bold,fallback,fallback_bold}}
 def character_font(c,isbold=False):
  primary=bold if isbold else font
  return primary if font_faces[primary].get_char_index(ord(c)) else (fallback_bold if isbold else fallback)
 ttp=TextToPath();max_width=.84*8.27*72
 @lru_cache(maxsize=2048)
 def charwidth(c,sz,isbold):
  return ttp.get_text_width_height_descent(c,FontProperties(fname=character_font(c,isbold),size=sz),False)[0]
 def wrap(s,size,isbold=False):
  result=[];line='';width=0.
  for token in re.findall(r'\S+\s*',s):
   tw=sum(charwidth(c,size,isbold) for c in token)
   if line and width+tw>max_width*.97:result.append(line.rstrip());line='';width=0.
   if tw>max_width*.97:
    for c in token:
     cw=charwidth(c,size,isbold)
     if width+cw>max_width*.97:result.append(line.rstrip());line='';width=0.
     line+=c;width+=cw
   else:line+=token;width+=tw
  if line.strip():result.append(line.rstrip())
  return result or ['']
 pages=0;fig=None;y=.92;layout=[];table_count=0;figure_count=0
 with PdfPages(path.with_suffix('.pdf')) as pdf:
  pdf.infodict()['Title']=path.read_text().splitlines()[0].lstrip('# ')
  pdf.infodict()['Subject']='Integrated research draft — economic augmentation before/after, 2 November 2026'
  def newpage():
   nonlocal fig,y,pages
   if fig is not None:
    pdf.savefig(fig)
    if pages==1:fig.savefig(D/f'preview_{language}.png',dpi=100)
    if table_count>0 and not (D/f'comparison_preview_{language}.png').exists():fig.savefig(D/f'comparison_preview_{language}.png',dpi=110)
    plt.close(fig)
   pages+=1;fig=plt.figure(figsize=(8.27,11.69));fig.text(.08,.963,'AIRCRAFT MOVEMENTS · ECONOMIC AUGMENTATION · REVISED DRAFT',fontsize=7,color='#4d6073');fig.text(.90,.035,str(pages),fontsize=8);y=.925
  def textline(segment,size,bold_=False):
   nonlocal y
   # Render rare missing Turkish/math glyphs with DejaVu while preserving Korean font.
   runs=[]
   for c in segment:
    selected_font=character_font(c,bold_)
    if runs and runs[-1][0]==selected_font:runs[-1][1]+=c
    else:runs.append([selected_font,c])
   x=.08
   for selected_font,run in runs:
    fig.text(x,y,run,fontproperties=FontProperties(fname=selected_font,size=size),va='top')
    x+=sum(charwidth(c,size,bold_) for c in run)/(8.27*72)
   layout.append({'page':pages,'y':y,'width_points':sum(charwidth(c,size,bold_) for c in segment)})
   y-=size*1.52/(11.69*72)
  newpage();lines=path.read_text().splitlines();i=0
  while i<len(lines):
   line=lines[i];i+=1
   if line.startswith('<!--'):continue
   if not line.strip():y-=.009;continue
   if line.startswith('|'):
    raw=[line]
    while i<len(lines) and lines[i].startswith('|'):raw.append(lines[i]);i+=1
    cells=[[c.strip() for c in x.strip('|').split('|')] for x in raw if not re.match(r'^\|[\s|:-]+$',x)]
    labels=['\n'.join(textwrap.wrap(c,12)) for c in cells[0]];body=cells[1:]
    height=.035*(len(body)+1)+.012
    if y-height<.075:newpage()
    ax=fig.add_axes([.07,y-height,.86,height]);ax.axis('off');tab=ax.table(cellText=body,colLabels=labels,loc='center',cellLoc='center',bbox=[0,0,1,1]);tab.auto_set_font_size(False);tab.set_fontsize(7.6 if len(labels)>7 else 8.3)
    for (row,col),cell in tab.get_celld().items():
     cell.set_edgecolor('#d0d9df');cell.set_linewidth(.5);cell.PAD=.035
     cell.get_text().set_fontproperties(FontProperties(fname=font,size=7.6 if len(labels)>7 else 8.3))
     if row==0:cell.set_facecolor('#e7eef4')
    table_count+=1;y-=height+.016;continue
   if line.startswith('!['):
    match=re.search(r'\]\((.*?)\)',line);img=(D/match.group(1)).resolve();assert img.exists()
    height=.30
    if y-height<.075:newpage()
    ax=fig.add_axes([.07,y-height,.86,height]);ax.imshow(plt.imread(img));ax.axis('off');y-=height+.015;figure_count+=1;continue
   heading=line.startswith('#');level=len(line)-len(line.lstrip('#')) if heading else 0
   raw=line.lstrip('# ') if heading else line
   raw=raw.replace('**','').replace('`','')
   raw=re.sub(r'\[([^]]+)\]\(([^)]+)\)',r'\1 (\2)',raw)
   size=(16 if level==1 else 12 if level==2 else 10.5) if heading else (9.7 if language=='ko' else 9.1)
   wrapped=wrap(raw,size,heading);needed=len(wrapped)*size*1.52/(11.69*72)
   if heading:needed+=.045
   if y-needed<.075:newpage()
   for segment in wrapped:
    if y-size*1.52/(11.69*72)<.065:newpage()
    textline(segment,size,heading)
   if heading:y-=.007
  pdf.savefig(fig);plt.close(fig)
  if pages==1:fig.savefig(D/f'preview_{language}.png',dpi=100)
 assert max(x['width_points'] for x in layout)<=max_width
 assert min(x['y'] for x in layout)>=.06
 return {'pages':pages,'tables':table_count,'figures':figure_count,'max_line_width_points':max(x['width_points'] for x in layout),'font':font}

def main():
 for folder in (P,S):assert json.loads((folder/'verification.json').read_text())['status']=='passed'
 (D/'tables').mkdir(exist_ok=True);(D/'figures').mkdir(exist_ok=True)
 pooled=pd.read_csv(S/'pooled_summary.csv');primary=pd.read_csv(S/'primary_four.csv');rows=[];transfers=[]
 for family in ('dlinear','olinear'):
  z=pooled[pooled.family.eq(family)].iloc[0];r=primary[(primary.family==family)&(primary.control=='base')].iloc[0]
  before,after=float(z['base']),float(z['gdp_esi'])
  # Directly check the headline means against saved actual/prediction arrays.
  for info,expected in [('base',before),('gdp_esi',after)]:
   with np.load(S/'forecasts/daily'/family/info/'test.npz') as arr:
    observed=100*np.abs(arr['actual'][:,:,32:]-arr['prediction'][:,:,32:]).sum()/np.abs(arr['actual'][:,:,32:]).sum();assert abs(observed-expected)<1e-10
  delta=after-before;assert abs(delta+r.improvement_pp)<1e-10
  rows.append({'Model':family.upper(),'Before':before,'After':after,'Delta pp':delta,'Relative %':100*delta/before,'CI low':-r.ci95_high,'CI high':-r.ci95_low,'Holm p':r.holm_p_primary_four})
  meta=json.loads((S/'forecasts/daily'/family/'gdp_esi/complete.json').read_text());beforeval=meta['grid'][0]['validation_wape_pct']
  assert meta['validation_wape_pct']==min(x['validation_wape_pct'] for x in meta['grid'])
  transfers.append({'Model':family.upper(),'Val before':beforeval,'Val after':meta['validation_wape_pct'],'Test before':before,'Test after':after,'Strength':meta['selected_strength'],'Alpha':meta['selected_alpha']})
 inference=primary[['family','control','improvement_pp','ci95_low','ci95_high','holm_p_primary_four']].copy()
 inference=inference.assign(improvement_pp=-inference.improvement_pp,ci95_low=-primary.ci95_high,ci95_high=-primary.ci95_low)
 inference.columns=['Model','Control','Delta pp','CI low','CI high','Holm p'];inference.Model=inference.Model.str.upper()
 overlay=pooled[['frequency','family','base','bias','history','timing_only','gdp','gdp_esi','gdp_esi_30d']].copy();overlay['family']=overlay.family.replace({'seasonal_naive_7':'Seasonal-7','seasonal_naive_12':'Seasonal-12','dlinear':'DLinear','olinear':'OLinear'});overlay.columns=['Freq','Model','Base','Bias','History','Timing','GDP','GDP+ESI','30d']
 first=pd.read_csv(P/'main_pooled.csv')[['frequency','family','history','gdp','gdp_esi','macro_market','country_revised','gdp_esi_30d']];first.family=first.family.str.replace('pooled_','');first.columns=['Freq','Model','History','GDP','GDP+ESI','Market','Country','30d']
 rec=pd.read_csv(S/'reconciliation_accuracy.csv');rec_rows=[]
 for family in ('dlinear','olinear'):
  for method,label in [('Base','Unadjusted'),('Test-best fixed','Test-fixed'),('Test-best horizon','Test-lead')]:
   sub=rec[(rec.family==family)&(rec.method==method)]
   before=float(sub[sub.information=='base'].iloc[0].wape_pct);after=float(sub[sub.information=='gdp_esi'].iloc[0].wape_pct)
   rec_rows.append({'Model':family.upper(),'Adjustment':label,'Before':before,'After':after,'Delta pp':after-before})
 frames={'BEFORE_AFTER':pd.DataFrame(rows),'HEAD_INFERENCE':inference,'VALIDATION_TRANSFER':pd.DataFrame(transfers),'OVERLAY_ALL':overlay,'POOLED':first,'RETROSPECTIVE':pd.DataFrame(rec_rows)}
 for name,frame in frames.items():frame.to_csv(D/'tables'/f'{name.lower()}.csv',index=False)
 # A positive delta consistently means deterioration in both manuscripts and figures.
 fig,ax=plt.subplots(figsize=(9,4.1));delta=inference['Delta pp'];ys=np.arange(4)
 ax.errorbar(delta,ys,xerr=[delta-inference['CI low'],inference['CI high']-delta],fmt='o',capsize=4,color='#a34f39');ax.set_yticks(ys,[f'{r.Model} vs {r.Control}' for r in inference.itertuples()]);ax.invert_yaxis();ax.axvline(0,color='gray',ls='--');ax.set_xlabel('WAPE(augmented) − WAPE(control), percentage points\nPositive values indicate deterioration; pointwise 95% block-bootstrap intervals');fig.tight_layout()
 for ext in ('png','pdf'):fig.savefig(D/f'figures/strong_deterioration.{ext}',dpi=180)
 plt.close(fig)
 old=(ROOT/'docs/paper_economic_information_2026-11-02/manuscript.md').read_text();refs=old.split('## References\n',1)[1].split('## Supplementary artifact index',1)[0].strip()
 docs={};layouts={}
 for language in ('en','ko'):
  path=D/f'manuscript_{language}.md';text=path.read_text()
  if '{{REFERENCES}}' in text:text=text.replace('{{REFERENCES}}',refs)
  if '<!-- TABLE_RETROSPECTIVE_START -->' not in text and '{{TABLE_RETROSPECTIVE}}' not in text:
   text+= ('\n## Appendix A. Retrospective reconciliation before and after augmentation\n\nThese adjustments estimate statistics and select methods separately on the same Test. They are descriptive and do not isolate an economic forecast gain.\n\n{{TABLE_RETROSPECTIVE}}\n' if language=='en' else '\n## 부록 A. Test 사후 reconciliation의 경제정보 적용 전후\n\n각 조건의 통계량과 방법을 같은 Test에서 별도로 추정·선정한 사후 수치다. 경제정보의 독립적인 추가 예측력으로 해석하지 않는다.\n\n{{TABLE_RETROSPECTIVE}}\n')
  for name,frame in frames.items():text=replace_table(text,name,frame)
  assert not re.search(r'\{\{[A-Z_]+\}\}',text)
  body,reference_text=text.split('## References',1);refids={int(x) for x in re.findall(r'^\[(\d+)\]',reference_text,re.M)};used=set()
  for group in re.findall(r'\[([\d,]+)\]',body):used.update(map(int,group.split(',')))
  assert used<=refids and refids==set(range(1,15))
  # Verify every generated table is present exactly once and its rendered numbers match the generated frame.
  for name,frame in frames.items():
   assert text.count(f'<!-- TABLE_{name}_START -->')==1
   assert table(frame) in text
  path.write_text(text);layouts[language]=pdf_render(path,language);docs[language]={'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'words':len(text.split()),'characters':len(text),'references':len(refids),'tables':len(frames),'pdf':layouts[language]}
 sources=[P/'accuracy.csv',P/'economic_gains.csv',P/'main_pooled.csv',P/'verification.json',S/'pooled_summary.csv',S/'primary_four.csv',S/'reconciliation_accuracy.csv',S/'verification.json']
 verification={'status':'passed','headline_test_wape_recomputed_from_npz':True,'delta_sign':'after minus control; positive is deterioration','confidence_interval_signs_reversed_correctly':True,'head_selection_checked_against_validation_grid':True,'generated_tables':len(frames),'citation_ids_checked':True,'pdf_line_width_and_bottom_margin_checked':True,'documents':docs,'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
 (D/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2));print(json.dumps(verification['documents'],ensure_ascii=False,indent=2))
if __name__=='__main__':main()
