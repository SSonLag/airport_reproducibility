"""Adapter around the existing official Autoformer implementation."""
from .common import legacy
from .neural import NeuralForecaster


class Forecaster(NeuralForecaster):
    name = "autoformer"

    def build(self, channels):
        factory = legacy("factory")
        params = dict(d_model=64, n_heads=4, e_layers=2, d_layers=1, d_ff=128,
                      moving_avg=25, dropout=.05, factor=1, label_len=182,
                      output_attention=False, embed="timeF", freq="d", embed_type=0)
        return factory.build_model(factory.ModelConfig("autoformer", params=params),
                                   input_size=channels, seq_len=364, pred_len=28)
