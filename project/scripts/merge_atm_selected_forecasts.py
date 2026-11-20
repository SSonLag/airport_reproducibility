#!/usr/bin/env python3
"""Create a checked read-only input view of three old plus nine new models.

No fitting or forecast generation. Original results are never modified.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.atm_selected_models import SELECTED_12, REUSED_3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def merge(reuse, new, output):
    reuse,new,output = reuse.resolve(),new.resolve(),output.resolve()
    if len({reuse,new,output})!=3:
        raise ValueError('Source and destination directories must differ')
    roots = {'reused':reuse,'new':new}
    with ExitStack() as stack:
        for root in roots.values():
            if (root/'.run.lock').exists():
                stream = stack.enter_context((root/'.run.lock').open('r'))
                try:
                    fcntl.flock(stream,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(f'Source experiment is still running: {root}') from exc
        protocols = {key:read(root/'protocol.json') for key,root in roots.items()}
        for key,root in roots.items():
            if read(root/'completion.json').get('status')!='complete':
                raise ValueError(f'Incomplete forecast run: {root}')
        if protocols['reused']['data_sha256']!=protocols['new']['data_sha256']:
            raise ValueError('Raw panels differ; cannot combine results')
        for key in ['seeds','epochs','patience','inner_days','batch_size','train_stride','test_end']:
            if protocols['reused'].get('settings',{}).get(key)!=protocols['new'].get('settings',{}).get(key):
                raise ValueError(f'Incompatible forecast settings: {key}')
        with np.load(reuse/'hierarchy.npz') as a,np.load(new/'hierarchy.npz') as b:
            if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                raise ValueError('Hierarchy/date/node alignment differs')
        sources, links, hashes, records = {}, {}, {}, []
        actual, ids, calibration_ids = None,None,None
        for model in SELECTED_12:
            root = reuse if model in REUSED_3 else new
            sources[model] = str(root)
            selected = read(root/'selection'/model/'selection.json')['candidate_index']
            fit = read(root/'reconciliation'/model/'complete.json')
            if (fit['fit_targets']!=['2022-01-01','2022-12-31'] or fit['covariance_lead']!=1
                    or fit['common_projection_for_leads']!=[1,28]):
                raise ValueError(f'Invalid calibration period: {model}')
            for section in ['base','selection','reconciliation','test']:
                source = root/section/model
                if not source.is_dir():
                    raise FileNotFoundError(source)
                links[f'{section}/{model}'] = str(source)
            required = [root/'selection'/model/'selection.json',
                        root/'base'/model/f'candidate_{selected}'/'calibration.npz',
                        root/'base'/model/f'candidate_{selected}'/'calibration.json',
                        root/'reconciliation'/model/'complete.json',
                        root/'reconciliation'/model/'projections.npz',
                        root/'test'/model/'forecasts.npz']
            for path in required:
                if not path.is_file() or path.stat().st_size==0:
                    raise ValueError(f'Missing/empty completed output: {path}')
                hashes[str(path)] = sha(path)
            with np.load(required[1]) as z:
                if calibration_ids is None:
                    calibration_ids = z['ids']
                elif not np.array_equal(calibration_ids,z['ids']):
                    raise ValueError(f'Calibration origins differ: {model}')
            with np.load(root/'test'/model/'forecasts.npz') as z:
                if ids is None:
                    ids,actual = z['ids'],z['actual']
                elif not np.array_equal(ids,z['ids']) or not np.array_equal(actual,z['actual']):
                    raise ValueError(f'Test origins/actuals differ: {model}')
                for method in ['Unreconciled','Bottom-Up','OLS','WLS','MinT-S']:
                    pred = z[f'base__{method}']
                    if pred.shape!=actual.shape or not np.isfinite(pred).all():
                        raise ValueError(f'Invalid base forecast: {model}/{method}')
        for key,root in roots.items():
            for filename in ['protocol.json','hierarchy.npz','completion.json','metrics.csv']:
                hashes[str(root/filename)] = sha(root/filename)
            metrics = pd.read_csv(root/'metrics.csv')
            wanted = [m for m in SELECTED_12 if sources[m]==str(root)]
            part = metrics[metrics.model.isin(wanted)&metrics.information.eq('base')]
            if set(part.model)!=set(wanted):
                raise ValueError(f'Missing base metrics: {key}')
            records.append(part)
        specification = {'models':list(SELECTED_12),'reused_models':list(REUSED_3),
            'model_sources':sources,'links':links,'source_hashes':hashes,
            'data_sha256':protocols['reused']['data_sha256']}
        if output.exists():
            if not (output/'merge_manifest.json').is_file() or read(output/'merge_manifest.json')!=specification:
                raise ValueError('Combined directory differs; choose a new --combined-dir')
            for relative,target in links.items():
                if not (output/relative).is_symlink() or (output/relative).resolve()!=Path(target):
                    raise ValueError(f'Combined reference changed: {relative}')
            print(f'Existing checked combined inputs reused: {output}')
            return
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=output.name+'.tmp-',dir=output.parent))
        try:
            for relative,target in links.items():
                link = temporary/relative
                link.parent.mkdir(parents=True,exist_ok=True)
                link.symlink_to(target,target_is_directory=True)
            (temporary/'hierarchy.npz').symlink_to(reuse/'hierarchy.npz')
            pd.concat(records,ignore_index=True).to_csv(temporary/'metrics.csv',index=False)
            for filename,obj in {
                'merge_manifest.json':specification,
                'protocol.json':{'protocol':'composite_base_forecasts_v1',
                    'data_sha256':specification['data_sha256'],
                    'model_sources':sources,
                    'note':'Read-only composite; original protocols remain at each model source'},
                'completion.json':{'status':'complete','models':list(SELECTED_12),
                    'reused_models':list(REUSED_3),'new_models':[m for m in SELECTED_12 if m not in REUSED_3],
                    'operation':'checked references to completed base predictions; no fitting'}
            }.items():
                (temporary/filename).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
            temporary.rename(output)
        except Exception:
            shutil.rmtree(temporary)
            raise
        print(f'Combined {len(SELECTED_12)} models (3 reused + 9 new): {output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse-source',required=True,type=Path)
    p.add_argument('--new-source',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    a = p.parse_args()
    merge(a.reuse_source,a.new_source,a.output_dir)


if __name__=='__main__':
    main()
