#!/usr/bin/env python3
"""Build the bilingual economic-information paper in the prior elsarticle Harvard format."""
from pathlib import Path
import re,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'docs/paper_economic_latex_2026-11-02';OLD=ROOT/'docs/paper'
KEYS={1:'alharbi2026',2:'kas2026',3:'masekoameng2026',4:'huang2025',5:'wiryaningrum2024',6:'feng2024',7:'yan2023',8:'lancia2020',9:'gelhausen2018',10:'raheja2017',11:'ecbRTD2026',12:'eurostatGDP2026',13:'ecbEXR2026',14:'eiaBrent2026'}
KEYS[15]='wickramasuriya2019'
KEYS[16]='he2016resnet'
KEYS.update({17:'hyndman2021fpp',18:'hoerl1970ridge',19:'tibshirani1996lasso',20:'chen2016xgboost',21:'ke2017lightgbm',22:'zeng2023',23:'yue2025olinear',24:'hochreiter1997lstm',25:'wu2021autoformer',26:'wang2024timemixer'})
KEYS.update({27:'kolassa2007madmean',28:'davydenko2013accuracy',29:'murphy1988skill'})
KEYS.update({30:'wang2025reconciliation',31:'moller2024uncertainty'})
DOIS=['10.3390/electronics15132923','10.3390/modelling7020077','10.7771/2159-6670.1356','10.3390/aerospace12050395','10.24843/MTK.2024.v13.i04.p465','10.3390/aerospace11010078','10.1016/j.inffus.2023.101924','10.1016/j.ejor.2019.06.056','10.1016/j.jairtraman.2018.04.001','10.20469/ijbas.3.10002-3']
AUTHOR=['Alharbi, Ahmed','Kaş and Şen and Hatipoğlu and Konar','Masekoameng','Huang and Yang and Yan','Wiryaningrum and Sumarjaya and Sari','Feng and Zhang','Yan and Yang and Guo and Lin','Lancia, Carlo and Lulli, Guglielmo','Gelhausen and Berster and Wilken','Raheja and Guo and Phyoe and Lee and Zhong']
YEAR=[2026,2026,2026,2025,2024,2024,2023,2020,2018,2017]
JOURNAL=['Electronics','Modelling','Journal of Aviation Technology and Engineering','Aerospace','E-Jurnal Matematika','Aerospace','Information Fusion','European Journal of Operational Research','Journal of Air Transport Management','International Journal of Business and Administrative Studies']
VOLUME=['15','7','15','12','13','11','100','280','','3'];NUMBER=['13','2','1','5','4','1','','1','','3'];PAGES=['2923','77','Article 5','395','218--223','78','101924','179--190','','92--99']

def bib_entries(s):
 result=[]
 for match in re.finditer(r'@\w+\s*\{',s):
  start=match.start();depth=1;i=match.end()
  while i<len(s) and depth:
   if s[i]=='{' and (i==0 or s[i-1]!='\\'):depth+=1
   if s[i]=='}' and (i==0 or s[i-1]!='\\'):depth-=1
   i+=1
  result.append(s[start:i])
 return result

def bibliography():
 source=(D/'manuscript_en.md').read_text();refs=source.split('## References\n',1)[1].split('## Appendix A.',1)[0]
 lines=dict((int(n),line) for n,line in re.findall(r'^\[(\d+)\] (.*)$',refs,re.M));original=bib_entries((OLD/'cas-refs.bib').read_text());entries=[];reuse=[]
 for n in range(1,11):
  doi=DOIS[n-1];existing=next((b for b in original if doi.lower() in b.lower()),None)
  if existing:
   existing=re.sub(r'^(@\w+\s*\{)[^,]+,',lambda m:m.group(1)+KEYS[n]+',',existing);entries.append(existing);reuse.append(n);continue
  line=lines[n];title=re.search(r'\)\. (.*?)\. \*',line).group(1)
  fields={'author':AUTHOR[n-1],'title':'{'+title.replace('_',r'\_')+'}','journal':JOURNAL[n-1],'year':str(YEAR[n-1]),'volume':VOLUME[n-1],'number':NUMBER[n-1],'pages':PAGES[n-1],'doi':doi,'url':'https://doi.org/'+doi}
  entries.append('@article{'+KEYS[n]+',\n'+',\n'.join('  '+k+' = {'+v+'}' for k,v in fields.items() if v)+'\n}')
 data={11:('European Central Bank','Real-time database (RTD): GDP and economic sentiment histories','https://data.ecb.europa.eu/data/datasets/RTD/data-information'),12:('Eurostat','GDP and main components: quarterly national accounts, namq_10_gdp','https://ec.europa.eu/eurostat/databrowser/product/view/namq_10_gdp'),13:('European Central Bank','Exchange rates (EXR): USD per EUR history','https://data.ecb.europa.eu/data/datasets/EXR'),14:('U.S. Energy Information Administration','Europe Brent spot price historical workbook','https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls')}
 for n,(author,title,url) in data.items():entries.append('@misc{'+KEYS[n]+',\n  author = {{'+author+'}},\n  title = {{'+title.replace('_',r'\_')+'}},\n  year = {2026},\n  url = {'+url+'},\n  note = {Accessed 2 November 2026}\n}')
 entries.append(next(entry for entry in original if '10.1080/01621459.2018.1448825' in entry));reuse.append(15)
 if '[16]' in source:
  entries.append('@inproceedings{he2016resnet,\n  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},\n  title={{Deep Residual Learning for Image Recognition}},\n  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},\n  year={2016},\n  pages={770--778},\n  doi={10.1109/CVPR.2016.90},\n  url={https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html}\n}')
 for key in ['hyndman2021fpp','hoerl1970ridge','chen2016xgboost','ke2017lightgbm','zeng2023','yue2025olinear','wang2024timemixer']:
  if key in KEYS.values() and '[17]' in source:entries.append(next(entry for entry in original if re.match(r'@\w+\{'+key+r',',entry)))
 if '[17]' in source:entries.append((D/'model_references_extra.bib').read_text())
 if '[27]' in source:entries.append((D/'metric_references_extra.bib').read_text())
 if '[30]' in source:entries.append((D/'reconciliation_references_extra.bib').read_text())
 entries=[re.sub(r'(url\s*=\s*\{)([^}]+)',lambda m:m.group(1)+m.group(2).replace(r'\_', '_'),entry,flags=re.I) for entry in entries]
 (D/'cas-refs.bib').write_text('% Bibliography for the economic-information manuscript.\n\n'+'\n\n'.join(entries)+'\n')
 return reuse

SPECIAL={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','Δ':r'\(\Delta\)','λ':r'\(\lambda\)','σ':r'\(\sigma\)','Σ':r'\(\sum\)','×':r'\(\times\)','−':r'\(-\)','→':r'\allowbreak\(\rightarrow\)\allowbreak','–':'--','·':r'\textperiodcentered{}'}
def esc(s):
 s=''.join(SPECIAL.get(c,c) for c in s)
 s=re.sub(r'(?<![A-Za-z0-9])(f0|fH|fA|fZ|fE)(?![A-Za-z0-9])',lambda m:r'\('+{'f0':'f_0','fH':'f_H','fA':'f_A','fZ':'f_E','fE':'f_E'}[m.group(1)]+r'\)',s)
 for word,replacement in [('sigma\\_n',r'\(\sigma_n\)'),('H\\_o',r'\(\mathbf H_o\)'),('Z\\_o',r'\(\mathbf E_o\)'),('g\\_n,h',r'\(g_{n,h}\)')]:s=s.replace(word,replacement)
 return s

def inline(s):
 # Narrative author labels become natbib narrative citations.
 patterns={1:r'Alharbi',2:r'Kaş(?: 외| and colleagues)?',3:r'Masekoameng',4:r'Huang(?: 외| and colleagues)?',5:r'Wiryaningrum(?: 외| and colleagues)?',6:r'Feng(?:·| and )Zhang',7:r'Yan(?: 외| and colleagues)?',8:r'Lancia(?:·| and )Lulli',9:r'Gelhausen(?: 외| and colleagues)?',10:r'Raheja(?: 외| and colleagues)?'}
 tokens={};index=0
 def token(tex):
  nonlocal index
  key=f'ZZCITATIONTOKEN{index}ZZ';index+=1;tokens[key]=tex;return key
 s=re.sub(r'\$([^$\n]+)\$',lambda m:token(r'\('+m.group(1)+r'\)'),s)
 for n,pattern in patterns.items():s=re.sub(pattern+r'\['+str(n)+r'\]',lambda m:token(r'\citet{'+KEYS[n]+'}'),s)
 s=re.sub(r'\[([\d,]+)\]',lambda m:token(' '+r'\citep{'+','.join(KEYS[int(x)] for x in m.group(1).split(','))+'}'),s)
 s=s.replace('ΔWAPE(Z|H)=WAPE(fZ)−WAPE(fH)',token(r'\(\Delta\mathrm{WAPE}_{E\mid H}=\mathrm{WAPE}(f_E)-\mathrm{WAPE}(f_H)\)'))
 s=esc(s)
 for key,value in tokens.items():s=s.replace(key,value)
 return s

TABLE_META={
 "FAMILY_ABSOLUTE":("tab:family-absolute","계열 대표 모형의 절대오차","Absolute errors of model-family representatives"),
 "FAMILY_RELATIVE":("tab:family-relative","계열 대표 모형의 상대오차","Relative errors of model-family representatives"),
 "COMPLETE_RECON1":("tab:complete-recon1","전체 예측모형과 보정 후보 (1)","All forecasters and reconciliation candidates (1)"),
 "COMPLETE_RECON2":("tab:complete-recon2","전체 예측모형과 보정 후보 (2)","All forecasters and reconciliation candidates (2)"),
 "COMPLETE_ECON":("tab:complete-econ","전체 모형의 정보 조건","Information conditions for all models"),
 'RESNET_INFO':('tab:resnet-info','ResNet 정보 조건별 Test WAPE','Temporal ResNet Test WAPE by information condition'),
 **{k:(label,ko,en) for k,label,ko,en in [("PATH_ABSOLUTE","tab:path-absolute","세 적용 경로의 공항 절대오차 지표","Airport absolute errors across processing paths"),("PATH_RELATIVE","tab:path-relative","세 적용 경로의 공항 상대오차 및 정합성","Airport relative errors and coherence across processing paths"),("ALL_ABSOLUTE","tab:all-absolute","전체 일별 모형의 공항 절대오차 지표","Airport absolute errors for all daily forecasters"),("ALL_RELATIVE","tab:all-relative","전체 일별 모형의 공항 상대오차 및 정합성","Airport relative errors and coherence for all daily forecasters")]},'ALL16_RECON':('tab:all16','전체 일별 예측모형의 MinT-S 보정 전후 WAPE','Raw and MinT-S WAPE for all daily forecasters'),'THREE_PATHS':('tab:three-paths','계층 보정만, 경제정보 추가만, 결합 적용의 Test WAPE','Test WAPE for reconciliation-only, economic-only, and combined paths'),'BEFORE_AFTER':('tab:before-after','기준 예측과 GDP+ESI 보정 후 Test WAPE','Baseline and GDP-plus-ESI Test WAPE'),'HEAD_INFERENCE':('tab:controls','계열 대표 모형의 처리별 WAPE 변화','Processing-related WAPE changes across model families'),'OVERLAY_ALL':('tab:information','정보 조건별 Test WAPE','Test WAPE by information condition'),'POOLED':('tab:pooled','Pooled 정보 조건별 Test WAPE','Pooled Test WAPE by information set'),'RETROSPECTIVE':('tab:reconciliation','경제정보 적용 전후의 계층 보정 Test WAPE','Hierarchical Test WAPE before and after economic augmentation')}

def table_tex(lines,name,lang):
 rows=[[c.strip() for c in line.strip('|').split('|')] for line in lines if not re.match(r'^\|[\s|:-]+$',line)]
 header=rows[0];data=rows[1:];label,ko,en=TABLE_META[name];caption=ko if lang=='ko' else en
 short={
  'THREE_PATHS':('History 대비 경제정보의 추가효과','Economic increments relative to History'),
  'HEAD_INFERENCE':('경제정보 추가효과와 보정 후 변화','Economic increments and their change after reconciliation'),
  'OVERLAY_ALL':('정보 조건별 WAPE','WAPE by information condition'),
  'FAMILY_ABSOLUTE':('정보 조건과 보정에 따른 절대오차','Absolute errors by information and reconciliation condition'),
  'FAMILY_RELATIVE':('보정된 예측의 Base 대비 상대오차','Relative errors of reconciled forecasts against Base')}
 if name in short:caption=short[name][0 if lang=='ko' else 1]
 caption=caption.replace('Δ',r'\(\Delta\)').replace('−',r'\(-\)')
 def header_cell(x):
  if x=='ΔWAPE_Before':return r'\(\Delta\mathrm{WAPE}_{\mathrm{Before}}\)'
  if x=='ΔWAPE_After':return r'\(\Delta\mathrm{WAPE}_{\mathrm{After}}\)'
  if x in ['ΔWAPE (pp)','ΔWAPE (%p)']:return r'\(\Delta\mathrm{WAPE}\) (\%p)'
  if x in ['ΔWAPE / D (pp)','ΔWAPE / D (%p)']:return r'\(\Delta\mathrm{WAPE}\) / D (\%p)'
  return esc(x)
 caption=caption.replace('daily ','').replace('일별 ','')
 path=D/'tables'/lang/(name.lower()+'.tex');path.parent.mkdir(parents=True,exist_ok=True)
 if len(data)>42:
  align='ll'+'r'*(len(header)-2);head=' & '.join(header_cell(x) for x in header)+r' \\'+'\n'
  tex=r'\begingroup\scriptsize\setlength{\tabcolsep}{2pt}'+'\n'+r'\begin{longtable}{'+align+'}\n'+r'\caption{'+caption+'}'+r'\label{'+label+r'}\\'+'\n'+r'\toprule'+'\n'+head+r'\midrule\endfirsthead'+'\n'+r'\toprule'+'\n'+head+r'\midrule\endhead'+'\n'+r'\midrule\endfoot\bottomrule\endlastfoot'+'\n'
  tex+='\n'.join(' & '.join(header_cell(x) for x in row)+r' \\' for row in data)+'\n'+r'\end{longtable}\endgroup'+'\n'
  if name=='HEAD_INFERENCE':tex=r'\clearpage'+'\n'+tex
  path.write_text(tex);return r'\input{'+str(path.relative_to(D)).replace('.tex','')+'}'
 tex=r'\begin{table}[H]'+'\n'+r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\centering'+'\n'+(r'\scriptsize' if len(header)>=8 else r'\footnotesize')+'\n'+r'\setlength{\tabcolsep}{3pt}'+'\n'+r'\fitbox{\begin{tabular}{'+('l'+'r'*(len(header)-1) if name=='ALL16_RECON' else 'll'+'r'*(len(header)-2))+'}\n'+r'\toprule'+'\n'+' & '.join(header_cell(x) for x in header)+r' \\'+'\n'+r'\midrule'+'\n'
 tex+='\n'.join(' & '.join(header_cell(x) for x in row)+r' \\' for row in data)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}}'+'\n'+r'\end{table}'+'\n'
 path.write_text(tex);return r'\input{'+str(path.relative_to(D)).replace('.tex','')+'}'

EQ_MODEL=r'''\begin{equation}
\widehat y^{E}_{o,h,n}=\widehat y^{0}_{o,h,n}+\lambda\sigma_n g_{n,h}(\mathbf H_o,\mathbf E_o).
\label{eq:correction}
\end{equation}'''
EQ_WAPE=r'''\begin{equation}
\operatorname{WAPE}=100\frac{\sum_{(o,h,n)\in\mathcal E}|y_{o,h,n}-\widehat y_{o,h,n}|}{\sum_{(o,h,n)\in\mathcal E}|y_{o,h,n}|}.
\label{eq:wape}
\end{equation}'''

def body_tex(body,lang):
 lines=body.splitlines();out=[];i=0;current_table=None
 while i<len(lines):
  line=lines[i];i+=1
  if line.startswith('<!--') and not line.startswith('<!-- TABLE_'):continue
  if line.startswith('<!-- TABLE_'):
   m=re.search(r'TABLE_(.*?)_START',line)
   if m:current_table=m.group(1)
   continue
  if not line.strip():out.append('');continue
  if line.strip()=='$$':
   equation=[]
   while i<len(lines) and lines[i].strip()!='$$':equation.append(lines[i]);i+=1
   if i>=len(lines):raise ValueError('Unclosed display equation')
   i+=1;out.append(r'\begin{equation}'+'\n'+'\n'.join(equation)+'\n'+r'\end{equation}');continue
  if line.startswith('|'):
   raw=[line]
   while i<len(lines) and lines[i].startswith('|'):raw.append(lines[i]);i+=1
   out.append(table_tex(raw,current_table,lang));continue
  if line.startswith(('표 ','Table ')) and re.match(r'^(?:표|Table) [123456ABCDEFG][.\d]*\.',line):continue
  if line.startswith('!['):
   match=re.search(r'^!\[(.*?)\]\((.*?)\)$',line);caption=re.sub(r'^(?:그림|Figure) \d+\.\s*','',match.group(1));stem=Path(match.group(2)).stem
   out.append(r'\begin{figure}[H]'+'\n'+r'\centering\includegraphics[width=\linewidth]{figures/'+stem+'.pdf}'+'\n'+r'\caption{'+inline(caption)+'}\n'+r'\label{fig:'+stem.replace('_','-')+'}\n'+r'\end{figure}');continue
  if line.startswith(('증강 예측(o,h,n)','forecast_aug(o,h,n)')):out.append(EQ_MODEL);continue
  if line.startswith('WAPE = 100'):out.append(EQ_WAPE);continue
  if line.startswith('### '):out.append(r'\par\medskip'+r'\subsection{'+inline(re.sub(r'^### \d+\.\d+ ','',line))+'}');continue
  # Numeric table/section references become actual LaTeX cross-references.
  line=line.replace('표 C1','ZZALLMODELREFZZ').replace('Table C1','ZZALLMODELREFZZ')
  line=line.replace('Tables 4 and 5','Table 4 and Table 5')
  line=re.sub(r'(?:표|Table) ([12345])',lambda m:'ZZTABREF'+m.group(1)+'ZZ',line)
  value=inline(line)
  for num,name in [('1','three-paths'),('2','controls'),('3','information'),('4','family-absolute'),('5','family-relative')]:value=value.replace('ZZTABREF'+num+'ZZ',(r'표~\ref{tab:' if lang=='ko' else r'Table~\ref{tab:')+name+'}')
  value=value.replace('ZZALLMODELREFZZ',(r'표~\ref{tab:all16}' if lang=='ko' else r'Table~\ref{tab:all16}'))
  out.append(value)
 return '\n'.join(out)+'\n'

PREAMBLE=r'''\documentclass[preprint,12pt,authoryear]{elsarticle}
\usepackage{amssymb,amsmath}
\usepackage{kotex}
\setmainhangulfont[BoldFont=UnBatangBold.ttf,ItalicFont=UnBatang.ttf,BoldItalicFont=UnBatangBold.ttf]{UnBatang.ttf}
\usepackage{tabularx,booktabs,caption,longtable,float}
\usepackage{natbib}
\newcommand{\url}[1]{\begingroup\rmfamily\normalsize\expandafter\paperurlchars\detokenize{#1}\paperurlend\endgroup}
\def\paperurlchars#1{\ifx#1\paperurlend\let\papernext\relax\else#1\allowbreak\let\papernext\paperurlchars\fi\papernext}
\providecommand{\path}[1]{\url{#1}}
\setlength{\emergencystretch}{3em}
\captionsetup[table]{format=plain,labelfont=bf,labelsep=newline,justification=raggedright,singlelinecheck=false,position=top}
\newsavebox{\papertablebox}
\newcommand{\fitbox}[1]{\sbox{\papertablebox}{#1}\ifdim\wd\papertablebox>\linewidth\resizebox{\linewidth}{!}{\usebox{\papertablebox}}\else\usebox{\papertablebox}\fi}
\begin{document}
\begin{frontmatter}
'''

def main():
 D.mkdir(exist_ok=True);(D/'figures').mkdir(exist_ok=True)
 if (D/'complete_results_coverage.json').exists():
  for lang in ('ko','en'):
   manuscript=(D/f'manuscript_{lang}.md').read_text()
   required_tables=['COMPLETE_RECON1','COMPLETE_RECON2','COMPLETE_ECON']
   if (D/'family_coverage_verification.json').exists():required_tables+=['FAMILY_ABSOLUTE','FAMILY_RELATIVE']
   if (D/'front_family_coverage.json').exists():
    families={row['family'] for row in json.loads((D/'front_family_coverage.json').read_text())['sources']}
    for key in ['THREE_PATHS','HEAD_INFERENCE','OVERLAY_ALL']:
     block=re.search('<!-- TABLE_'+key+'_START -->.*?<!-- TABLE_'+key+'_END -->',manuscript,re.S)
     if not block or not all(family in block.group() for family in families):raise RuntimeError('Front family results missing; run scripts/update_front_family_results.py')
   for required in required_tables:
    if 'TABLE_'+required+'_START' not in manuscript:raise RuntimeError('Complete results would be omitted. Run scripts/restore_complete_results.py before building the manuscript.')
 shutil.copy2(OLD/'elsarticle-harv.bst',D/'elsarticle-harv.bst')
 for name in ['elsarticle.dtx','elsarticle.ins','manifest.txt']:shutil.copy2(OLD/name,D/name)
 reused=bibliography();manifest={}
 for lang in ('ko','en'):
  source=(D/f'manuscript_{lang}.md').read_text();abstract_heading='초록' if lang=='ko' else 'Abstract'
  abstract=re.search(r'^## '+abstract_heading+r'\n(.*?)(?=^## 1\.)',source,re.M|re.S).group(1).strip();abstract=re.sub(r'^(?:주요어|Keywords):.*$','',abstract,flags=re.M).strip()
  main_text=source.split('## 1.',1)[1];main_text='## 1.'+main_text;before_refs,after_refs=main_text.split('## References\n',1)
  appendix_marker='## 부록 A.' if lang=='ko' else '## Appendix A.';appendix=appendix_marker+after_refs.split(appendix_marker,1)[1]
  inputs=[]
  for n,heading,body in re.findall(r'^## (\d+)\. ([^\n]+)\n(.*?)(?=^## \d+\.|\Z)',before_refs,re.M|re.S):
   path=D/'sections'/lang/f'{int(n):02d}.tex';path.parent.mkdir(parents=True,exist_ok=True)
   title=['Introduction','Related research','Economic information and forecast augmentation','Experimental design','Results','Discussion','Conclusion'][int(n)-1]
   rendered=body_tex(body,lang)
   if n=='1':
    items=[para.strip()[2:] for para in body.split('\n\n') if para.strip().startswith('- ')]
    assert len(items)==2
    paragraphs=[para.strip() for para in body.split('\n\n') if para.strip() and not para.strip().startswith('- ')]
    rendered='\n\n'.join(inline(para) for para in paragraphs)+'\n\n'+r'\begin{itemize}'+'\n'+'\n\n'.join(r'\item '+inline(item) for item in items)+'\n'+r'\end{itemize}'+'\n'
   path.write_text(r'\clearpage\section{'+title+'}\n'+r'\label{sec:'+str(n)+'}\n'+rendered);inputs.append(r'\input{'+str(path.relative_to(D)).replace('.tex','')+'}')
  appendix_inputs=[]
  for letter,heading,body in re.findall(r'^## (?:부록|Appendix) ([ABCDEFG])\. ([^\n]+)\n(.*?)(?=^## (?:부록|Appendix) [ABCDEFG]\.|\Z)',appendix,re.M|re.S):
   path=D/'sections'/lang/f'appendix_{letter.lower()}.tex'
   title={'A':'Pooled information comparisons','B':'Hierarchical reconciliation','C':'Reconciliation across all forecasters','D':'Absolute and average-relative errors','E':'Temporal ResNet information conditions','F':'Complete economic information conditions','G':'All forecasters and reconciliation candidates'}[letter]
   if (D/'all_models_paper_summary.json').exists():title={'A':'Pooled information comparisons','B':'Processing paths for all models','C':'MinT-S across all models','D':'Absolute and average-relative errors','E':'Information conditions for all models','F':'All forecasters and reconciliation candidates'}[letter]
   path.write_text(r'\clearpage\section{'+title+'}\n'+r'\label{app:'+letter.lower()+'}\n'+r'\setcounter{table}{0}\renewcommand{\thetable}{\thesection.\arabic{table}}'+'\n'+body_tex(body,lang));appendix_inputs.append(r'\input{'+str(path.relative_to(D)).replace('.tex','')+'}')
  title='The Incremental Predictive Value of Economic Information for Airport Aircraft Movements'
  tex=PREAMBLE+r'\title{'+title+'}\n'+r'\author{}'+'\n'+r'\begin{abstract}'+'\n'+inline(abstract)+'\n'+r'\end{abstract}'+'\n'+r'\begin{keyword}Aircraft movements \sep Economic information \sep Residual correction \sep Information availability\end{keyword}'+'\n'+r'\end{frontmatter}'+'\n'+'\n'.join(inputs)+'\n'+r'\clearpage\appendix'+'\n'+'\n'.join(appendix_inputs)+'\n'+r'\clearpage'+'\n'+r'\bibliographystyle{elsarticle-harv}'+'\n'+r'\bibliography{cas-refs}'+'\n'+r'\end{document}'+'\n'
  filename='elsarticle-template-harv.tex' if lang=='ko' else 'manuscript_en.tex';(D/filename).write_text(tex)
  manifest[lang]={'main':filename,'section_files':len(inputs),'appendix_files':len(appendix_inputs),'markdown_sha256':hashlib.sha256((D/f'manuscript_{lang}.md').read_bytes()).hexdigest()}
 (D/'source_manifest.json').write_text(json.dumps({'template_source':'docs/paper/elsarticle-template-harv.tex','class_options':'preprint,12pt,authoryear','bibliography_style':'elsarticle-harv','reused_original_bib_entries':reused,'documents':manifest},ensure_ascii=False,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
