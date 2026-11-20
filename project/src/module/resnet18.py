"""ResNet-18 temporal forecaster: BasicBlock stages [2,2,2,2]."""
from .neural import NeuralForecaster
from .resnet import TemporalResNet
class Forecaster(NeuralForecaster):
    name='resnet18'
    def build(self,channels):return TemporalResNet(channels,18)
