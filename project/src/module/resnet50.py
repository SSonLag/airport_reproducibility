"""ResNet-50 temporal forecaster: Bottleneck stages [3,4,6,3]."""
from .neural import NeuralForecaster
from .resnet import TemporalResNet
class Forecaster(NeuralForecaster):
    name='resnet50'
    def build(self,channels):return TemporalResNet(channels,50)
