"""Keep numeric predictions; retire model blobs only after verified cache writes."""
from pathlib import Path
import json
import numpy as np

POLICY = 'seed_predictions_only_v2'


def valid_prediction_cache(path, expected_ids=None):
    with np.load(path, allow_pickle=False) as z:
        ids, prediction = z['ids'], z['prediction']
        if (ids.ndim!=1 or prediction.ndim!=3 or len(ids)!=len(prediction)
                or prediction.shape[1]!=28 or not np.isfinite(prediction).all()
                or (expected_ids is not None and not np.array_equal(ids,expected_ids))):
            raise ValueError(f'Invalid prediction cache: {path}')
    return len(ids)


def retire_model_blobs(folder, evidence, expected_ids=None, seed_evidence=None, expected_seeds=None):
    """Unlink only model blobs; retain parameters/diagnostics in JSON and predictions."""
    folder, evidence = Path(folder), Path(evidence)
    valid_prediction_cache(evidence,expected_ids)
    if expected_seeds is not None:
        if seed_evidence is None:
            raise ValueError('Seed forecasts must be saved before retiring seeded models')
        from src.seed_results import validate_bundle
        validate_bundle(seed_evidence,expected_ids,expected_seeds)
        with np.load(evidence) as mean,np.load(seed_evidence) as individual:
            if not np.allclose(mean['prediction'],individual['prediction'],atol=1e-10,rtol=1e-10):
                raise ValueError('Seed mean differs from saved ensemble prediction')
    files = [p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.joblib','.pt'}]
    size = sum(p.stat().st_size for p in files)
    for p in files:
        p.unlink()
    if files:
        report = {'storage_policy':POLICY,'prediction_cache':str(evidence.resolve()),
                  'seed_prediction_cache':str(Path(seed_evidence).resolve()) if seed_evidence is not None else None,
                  'retired_model_files':len(files),'logical_bytes_removed':size,
                  'retained':'numeric predictions and JSON diagnostics'}
        (folder/'storage_retirement.json').write_text(json.dumps(report,indent=2)+'\n')
    return len(files),size
