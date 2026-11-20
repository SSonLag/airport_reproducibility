#!/usr/bin/env python3
"""Verify source provenance, complete result tables and manuscript references."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/paper_ATM'


def rows(filename):
    text=(P/'tables'/filename).read_text()
    text=text.split(r'\midrule',1)[1].split(r'\bottomrule',1)[0]
    return [[c.strip() for c in line.removesuffix(r'\\').split('&')] for line in text.strip().splitlines() if '&' in line]


def main():
    manifest=json.loads((P/'source_manifest.json').read_text())
    for item in manifest['sources']:
        for path in [ROOT/item['source'],P/item['copy']]:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    texts={str(f.relative_to(P)):f.read_text() for f in P.rglob('*.tex')}
    alltext='\n'.join(texts.values())
    for ref in re.findall(r'\\input\{([^}]+)\}',alltext):
        assert (P/(ref+'.tex')).exists(),ref
    labels=re.findall(r'\\label\{([^}]+)\}',alltext)
    assert len(labels)==len(set(labels))
    refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',alltext)
    assert not set(refs)-set(labels)
    keys=set(re.findall(r'@\w+\{([^,]+),',(P/'cas-refs.bib').read_text()))
    cited=set()
    for x in re.findall(r'\\cite[pt]?\{([^}]+)\}',alltext):cited.update(x.split(','))
    assert cited<=keys
    assert not re.search(r'\\(?:title|caption)\{\s*\}',alltext)
    assert all(word not in alltext for word in ['CLES','SAS','Oracle','GDP','ESI'])
    levels=pd.read_csv(P/'data/level_metrics.csv')
    corrected=levels[levels.study.eq('corrected_4')]
    reverse={'Seasonal-364':'seasonal_naive_364','DLinear':'dlinear','OLinear':'olinear','ResNet-18':'resnet18'}
    checked=0
    complete=rows('a_corrected.tex')
    assert len(complete)==16
    for row in complete:
        model=reverse[row[0]];lev=row[1]
        for method,value in zip(['Base','Bottom-Up','OLS','WLS','MinT-S'],row[2:]):
            source=corrected[corrected.model.eq(model)&corrected.level.eq(lev)&corrected.method.eq(method)]
            assert len(source)==1
            assert abs(float(value)-source.iloc[0].wape_pct)<=.0005000001
            checked+=1
    # Verify all 18 historical models and all fixed reconciliation methods.
    old=pd.read_csv(P/'data/historical_overall_metrics.csv')
    model_names={
        'Seasonal-7':'seasonal_naive_7','Seasonal-364':'seasonal_naive_364','ETS':'ets_ana_weekly',
        'SARIMA':'sarima_auto_weekly','ARIMA':'arima','Ridge':'ridge','Lasso':'lasso',
        'XGBoost':'xgboost','LightGBM':'lightgbm','Linear':'linear','NLinear':'nlinear',
        'DLinear':'dlinear','OLinear':'olinear','TimeMixer':'timemixer','LSTM':'lstm',
        'Autoformer':'autoformer','ResNet-18':'resnet18','ResNet-50':'resnet50'}
    for filename,methods in [('a_historical_core.tex',['Base','Bottom-Up','OLS','WLS','MinT-S']),
                             ('a_historical_other.tex',['TDGSA','TDGSF','TDFP','NSeries','LR8','LR16','LR32'])]:
        rr=rows(filename);assert len(rr)==18
        for row in rr:
            for method,value in zip(methods,row[1:]):
                src=old[old.model.eq(model_names[row[0]])&old.method.eq(method)]
                assert len(src)==1 and abs(float(value)-src.iloc[0].test_wape_pct)<=.0005000001
                checked+=1
    log=(P/'elsarticle-template-harv.log').read_text(errors='replace')
    assert not re.search(r'(Citation .* undefined|Reference .* undefined|There were undefined|Missing character)',log)
    assert (P/'elsarticle-template-harv.pdf').stat().st_size>10000
    result={'status':'passed','source_copies_checked':len(manifest['sources']),
        'numeric_table_cells_checked':checked,'tex_files':len(texts),'table_files':len(list((P/'tables').glob('*.tex'))),
        'bibliography_entries':len(keys),'citation_keys_used':len(cited),
        'missing_inputs':0,'duplicate_labels':0,'undefined_references':0,'missing_glyphs':0,
        'scope':'4 corrected models in main text; 18 retrospective models in appendix; no selection or economic extension',
        'overfull_boxes':len(re.findall(r'Overfull \\hbox',log))}
    (P/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
