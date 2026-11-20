import unittest
import numpy as np
from sklearn.linear_model import Ridge
from src.module.economic_overlay import fit_heads,apply_head,augment_features

class OverlayTests(unittest.TestCase):
    def test_batched_node_multioutput_ridge_matches_reference(self):
        rng=np.random.default_rng(45);x=rng.normal(size=(30,3,5));target=rng.normal(size=(30,4,3))
        head=next(fit_heads(x,target,(100.,)))
        p=head.predict(x)
        for node in range(3):
            z=(x[:,node,:]-head.mean[node])/head.scale[node]
            ref=Ridge(alpha=100.,solver='cholesky').fit(z,target[:,:,node])
            np.testing.assert_allclose(p[:,:,node],ref.predict(z),atol=1e-12)
    def test_zero_strength_exactly_preserves_original_base_including_negatives(self):
        base=np.arange(24,dtype=float).reshape(2,4,3)-10
        np.testing.assert_array_equal(apply_head(base,None,None,np.ones(3),0),base)
    def test_timing_control_discards_values_and_retains_ages(self):
        h=np.zeros((2,3,4));g=np.arange(6).reshape(2,3).astype(float);e=g+10
        a=augment_features(h,'timing_only',g,e)
        g[:,:2]+=999;e[:,:2]-=999
        b=augment_features(h,'timing_only',g,e)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a[:,0,-2:],np.column_stack([g[:,2],e[:,2]]))
if __name__=='__main__':unittest.main()
