#!/usr/bin/env python3
"""Insert checked tables and generate a readable manuscript PDF from Markdown."""
import os
os.environ['MPLCONFIGDIR']='/tmp/airport-matplotlib'
import re,json,textwrap,hashlib
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'outputs/economic_information_2026-11-02';D=ROOT/'docs/paper_economic_information_2026-11-02'

def table(d):
 def fmt(v):return f'{v:.4f}' if isinstance(v,float) else str(v)
 return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in d.itertuples(index=False,name=None))

def main():
 a=pd.read_csv(P/'main_pooled.csv').rename(columns={'frequency':'Frequency','family':'Learner','history':'History','gdp':'GDP','gdp_esi':'GDP+ESI','macro_market':'Market','country_revised':'Country revised','gdp_esi_30d':'GDP+ESI 30d'})
 a['Learner']=a.Learner.str.replace('pooled_','')
 a=a[['Frequency','Learner','History','GDP','GDP+ESI','Market','Country revised','GDP+ESI 30d']]
 g=pd.read_csv(P/'primary_inference.csv')[['frequency','family','improvement_pp','ci95_low','ci95_high','holm_p_primary_family']]
 g.columns=['Frequency','Learner','Gain (pp)','CI low','CI high','Holm p'];g.Learner=g.Learner.str.replace('pooled_','')
 r=pd.read_csv(P/'seasonal_residual_pooled.csv')[['frequency','family','history','gdp_esi','timing_only']]
 r.columns=['Frequency','Learner','History','GDP+ESI','Timing only'];r.Learner=r.Learner.str.replace('pooled_','')
 path=D/'manuscript.md';text=path.read_text()
 # Idempotent replacement: preserve authored prose while replacing each generated table.
 for token,df in [('MAIN',a),('PRIMARY',g),('RESIDUAL',r)]:
  start=f'<!-- TABLE_{token}_START -->';end=f'<!-- TABLE_{token}_END -->';replacement=start+'\n'+table(df)+'\n'+end
  if '{{TABLE_'+token+'}}' in text:text=text.replace('{{TABLE_'+token+'}}',replacement)
  else:text=re.sub(re.escape(start)+r'.*?'+re.escape(end),lambda m:replacement,text,flags=re.S)
 assert '{{TABLE_' not in text
 body,refs=text.split('## References',1);citations={int(x) for x in re.findall(r'\[(\d+)\]',body)};refids={int(x) for x in re.findall(r'^\[(\d+)\]',refs,re.M)}
 # Multi-item numeric citation lists such as [13,14] are also checked.
 for group in re.findall(r'\[([\d,]+)\]',body):citations.update(map(int,group.split(',')))
 assert citations<=refids and refids==set(range(1,15))
 path.write_text(text)
 # Portable paginated PDF. Tables retain fixed-width columns; the figure gets its own page.
 pages=0
 with PdfPages(D/'manuscript.pdf') as pdf:
  metadata=pdf.infodict();metadata['Title']='Macroeconomic Context in Airport Aircraft-Movement Forecasting';metadata['Subject']='Working research manuscript, 2 November 2026'
  fig=None;y=0
  def newpage():
   nonlocal fig,y,pages
   if fig is not None:
    pdf.savefig(fig)
    if pages==1:
     fig.savefig(D/'manuscript_preview.png',dpi=110)
     (D/'pdf_layout_audit.json').write_text(json.dumps([{'y':t.get_position()[1],'text':t.get_text()} for t in fig.texts],indent=2))
    plt.close(fig)
   pages+=1;fig=plt.figure(figsize=(8.27,11.69));fig.text(.08,.963,'AIRCRAFT MOVEMENTS · WORKING MANUSCRIPT · 2 NOV 2026',fontsize=7,color='#526273');fig.text(.9,.035,str(pages),fontsize=8);y=.925
  newpage()
  for line in text.splitlines():
   if line.startswith('<!--'):continue
   if line.startswith('!['):
    imagepath=ROOT/'outputs/economic_information_2026-11-02/figures/primary_gains.png'
    newpage();ax=fig.add_axes([.08,.30,.86,.40]);ax.imshow(plt.imread(imagepath));ax.axis('off');fig.text(.08,.22,'Figure 1. Primary economic-information gains. Positive values favor augmentation.',fontsize=9);newpage();continue
   if not line.strip():y-=.009;continue
   heading=line.startswith('#');level=len(line)-len(line.lstrip('#')) if heading else 0
   raw=line.lstrip('# ').replace('**','').replace('`','') if heading else line.replace('**','').replace('`','')
   if raw.startswith('|'):
    # Convert Markdown table lines to aligned short monospaced columns.
    if re.match(r'^\|[\s|:-]+$',raw):continue
    cells=[c.strip() for c in raw.strip('|').split('|')]
    raw=' | '.join(cells);fontsize=7.1;family='DejaVu Sans Mono';width=112;step=.014
   else:fontsize=15 if level==1 else (12 if level==2 else (10 if heading else 9.1));family='DejaVu Sans';width=48 if level==1 else (80 if heading else 100);step=.021 if heading else .017
   lines=textwrap.wrap(raw,width=width,break_long_words=True,break_on_hyphens=False) or ['']
   if y-len(lines)*step<.07:newpage()
   for segment in lines:
    if y<.07:newpage()
    fig.text(.08,y,segment,fontsize=fontsize,fontfamily=family,fontweight='bold' if heading else 'normal',va='top');y-=step
   if heading:y-=.008
  pdf.savefig(fig);plt.close(fig)
 (D/'draft_verification.json').write_text(json.dumps({'status':'passed','reference_count':len(refids),'citation_ids_valid':True,'tables_generated_from_verified_csv':True,'pdf_pages':pages,'words':len(text.split()),'manuscript_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'experiment_verification':'outputs/economic_information_2026-11-02/verification.json'},indent=2))
 print((D/'draft_verification.json').read_text())
if __name__=='__main__':main()
