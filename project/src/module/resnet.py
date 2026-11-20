"""Temporal 1-D adaptation of He et al. ResNet (CVPR 2016).

Canonical widths 64/128/256/512; original block counts and projection shortcuts.
The image classifier is replaced by a direct 28-day multivariate forecast head.
No image conversion, pretrained ImageNet weights, or future covariates are used.
"""
from torch import nn


class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inputs, width, stride=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(inputs,width,3,stride,padding=1,bias=False),nn.BatchNorm1d(width),nn.ReLU(),nn.Conv1d(width,width,3,padding=1,bias=False),nn.BatchNorm1d(width))
        self.shortcut = nn.Identity() if stride==1 and inputs==width else nn.Sequential(nn.Conv1d(inputs,width,1,stride,bias=False),nn.BatchNorm1d(width))
        self.relu=nn.ReLU()
    def forward(self,x):return self.relu(self.body(x)+self.shortcut(x))


class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inputs, width, stride=1):
        super().__init__()
        # Original ResNet-v1 places the spatial stride in the first 1x1 layer.
        self.body=nn.Sequential(nn.Conv1d(inputs,width,1,stride,bias=False),nn.BatchNorm1d(width),nn.ReLU(),nn.Conv1d(width,width,3,padding=1,bias=False),nn.BatchNorm1d(width),nn.ReLU(),nn.Conv1d(width,width*4,1,bias=False),nn.BatchNorm1d(width*4))
        self.shortcut=nn.Identity() if stride==1 and inputs==width*4 else nn.Sequential(nn.Conv1d(inputs,width*4,1,stride,bias=False),nn.BatchNorm1d(width*4))
        self.relu=nn.ReLU()
    def forward(self,x):return self.relu(self.body(x)+self.shortcut(x))


class TemporalResNet(nn.Module):
    forecasting_interface='encoder_only'
    def __init__(self,channels,depth):
        super().__init__()
        block,counts=(BasicBlock,(2,2,2,2)) if depth==18 else (Bottleneck,(3,4,6,3))
        if depth not in (18,50):raise ValueError(depth)
        self.channels=channels
        self.stem=nn.Sequential(nn.Conv1d(channels,64,7,2,3,bias=False),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(3,2,1))
        stages=[];inputs=64
        for stage,(width,count) in enumerate(zip((64,128,256,512),counts)):
            for i in range(count):
                stages.append(block(inputs,width,2 if stage>0 and i==0 else 1));inputs=width*block.expansion
        self.stages=nn.Sequential(*stages);self.pool=nn.AdaptiveAvgPool1d(1);self.head=nn.Linear(inputs,28*channels)
        for m in self.modules():
            if isinstance(m,nn.Conv1d):nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,nn.BatchNorm1d):nn.init.ones_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,x):
        z=self.pool(self.stages(self.stem(x.transpose(1,2)))).squeeze(-1)
        return self.head(z).reshape(len(x),28,self.channels)
