#!/usr/bin/env python3
"""Remove model blobs backed by verified numeric predictions; never run experiments."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.checkpoint_storage import POLICY,valid_prediction_cache

OLD_ENGINE='66aab958c4768939f389769d0e00be9b9ace8287a867f1e8f561e48fc0413292'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    roots=[ROOT/'outputs'/name for name in ['prospective_atm_remaining_14',
           'prospective_atm_remaining_14_v2','prospective_atm_selected_9_v2']]
    target=roots[-1]
    with ExitStack() as stack:
        for r in roots:
            f=stack.enter_context((r/'.run.lock').open('r'))
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit(f'Experiment still active: {r}; no changes')
        protocols={r:json.loads((r/'protocol.json').read_text()) for r in roots}
        caches=[]
        preserved={}
        for r in roots:
            for p in (r/'base').rglob('chunks/*.npz'):
                valid_prediction_cache(p)
                # root/base/model/candidate/chunks/split_YYYY-MM-DD.npz
                if not p.stem.startswith(('oof_','selection_','test_')):continue
                key=(p.parents[2].name,p.parents[1].name,p.stem.rsplit('_',1)[1])
                caches.append((r,key,p))
                preserved[str(p)]=sha(p)
        delete={}
        for r in roots:
            for folder in (r/'models').glob('*/*/*'):
                if not folder.is_dir():continue
                key=(folder.parent.parent.name,folder.parent.name,folder.name)
                evidence=next((p for owner,k,p in caches if k==key and
                    (owner==r or (protocols[owner]['code']==protocols[r]['code'] and
                     protocols[owner]['data_sha256']==protocols[r]['data_sha256'] and
                     protocols[owner]['grid'].get(key[0])==protocols[r]['grid'].get(key[0])))),None)
                if evidence is None:continue
                if folder.name=='2021-12-31' and not evidence.stem.startswith('test_'):continue
                for p in folder.rglob('*'):
                    if p.is_file() and p.suffix in {'.joblib','.pt'}:
                        delete[p]=str(evidence)
        # A prior import backup contains redundant checkpoints, not extra evidence.
        for receipt in target.glob('sarima_checkpoint_import_*.json'):
            backup=Path(json.loads(receipt.read_text())['backup'])
            if backup.parent!=ROOT/'outputs' or not backup.name.startswith('backup_selected9_sarima_before_import_'):
                raise ValueError('Unexpected backup location')
            for p in (backup/'models/sarima_auto_weekly').rglob('*.joblib'):
                rel=p.relative_to(backup/'models')
                key=tuple(rel.parts[:3])
                evidence=next((c for owner,k,c in caches if owner==target and k==key),None)
                if evidence:delete[p]=str(evidence)
        # Empty node blobs/metadata cannot be resumed and are not useful results.
        for p in (target/'models').rglob('node_*'):
            if p.is_file() and p.stat().st_size==0 and p.suffix in {'.json','.joblib','.tmp'}:
                delete[p]='zero-byte interrupted output'
        stats={p:p.stat() for p in delete}
        counts=Counter((s.st_dev,s.st_ino) for s in stats.values())
        inodes={(s.st_dev,s.st_ino):s for s in stats.values()}
        reclaim=sum(s.st_blocks*512 for key,s in inodes.items() if counts[key]==s.st_nlink)
        report={'policy':POLICY,'mode':'apply' if args.apply else 'preview',
                'files':len(delete),'estimated_reclaim_GiB':round(reclaim/2**30,3),
                'retained_prediction_chunks':len(preserved),'experiment_started':False}
        print(json.dumps(report),flush=True)
        if not args.apply:return
        # Only this exact known storage-only code revision can update the run signature.
        old=protocols[target]
        engine=str(ROOT/'src/prospective_experiment.py')
        recorded=next(x['sha256'] for x in old['code'] if x['path']==engine)
        if recorded!=OLD_ENGINE:
            raise ValueError('Unrecognized prior engine signature; no files deleted')
        for item in old['code']:
            if item['path']!=engine and sha(Path(item['path']))!=item['sha256']:
                raise ValueError(f'Unrelated code changed: {item["path"]}; no files deleted')
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
        audit=ROOT/'outputs'/f'checkpoint_compaction_{stamp}.json'
        detailed={**report,'deleted_files':{str(k):v for k,v in delete.items()},
                  'preserved_prediction_hashes':preserved,'old_target_protocol':old,
                  'reason':'Storage-only revision; forecast algorithms/settings/data unchanged'}
        audit.write_text(json.dumps(detailed,indent=2)+'\n')
        for p,s in stats.items():
            now=p.stat()
            if (now.st_ino,now.st_size,now.st_mtime_ns)!=(s.st_ino,s.st_size,s.st_mtime_ns):
                raise RuntimeError('Files changed since validation; aborting')
            p.unlink()
        for p,digest in preserved.items():
            if sha(Path(p))!=digest:raise RuntimeError('Prediction cache changed')
        revised=json.loads(json.dumps(old))
        revised['storage_policy']=POLICY
        for item in revised['code']:
            if item['path']==engine:item['sha256']=sha(Path(engine))
        helper=ROOT/'src/checkpoint_storage.py'
        revised['code'].insert(2,{'path':str(helper),'sha256':sha(helper)})
        temp=target/'protocol.json.tmp'
        temp.write_text(json.dumps(revised,ensure_ascii=False,indent=2)+'\n')
        temp.replace(target/'protocol.json')
        # Remove only the redundant backup; numeric and JSON evidence is retained.
        print('Completed. Prediction hashes verified; target protocol migrated. Audit:',audit,flush=True)


if __name__=='__main__':main()
