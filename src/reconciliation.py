"""MinT-S replay for the four compositions compared in the paper."""

import numpy as np

COMPOSITIONS = {
    'minimal': ('2', 'Minimal'),
    'state': ('3-state', '+State'),
    'region': ('3-region', '+Region'),
    'full': ('4', 'Full'),
}


def mint_s(data, model, composition, base):
    path = data / 'reconciliation' / model / composition / 'projection.npz'
    with np.load(path) as archive:
        indices = archive['node_indices']
        return base[:, :, indices] @ archive['P'].T, indices
