import math

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from spikingjelly.activation_based import neuron

from spikingjelly.activation_based.encoding import *

class Fire(nn.Module):
    def __init__(self,in_channels=3,Times=4):
        super(Fire, self).__init__()
        self.Times = Times
        self.proj_conv = nn.Conv2d(
            in_channels,in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.proj_bn = nn.BatchNorm2d(in_channels)
        self.proj_lif =neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
    def forward(self,x):
        N, C, T, V = x.size()
        x = (x.unsqueeze(0)).repeat(self.Times, 1, 1, 1, 1)
        x = x.flatten(0, 1).contiguous()
        x = self.proj_conv(x)
        x = self.proj_bn(x).reshape(self.Times,N , C, T, V).contiguous()
        x = self.proj_lif(x).flatten(0, 1).contiguous()
        return x

class densenet_Fusion_module(nn.Module):
    def __init__(self, num_classes=10, channel=132, spatial=8, num_branches=2,Times=4):
        super(densenet_Fusion_module, self).__init__()
        self.conv1 = nn.Conv2d(channel * num_branches, channel * num_branches, 
                               kernel_size=3, stride=1, padding=1, 
                               groups=channel * num_branches, bias=False)
        self.bn1 = nn.BatchNorm2d(channel * num_branches)
        self.conv1_1 = nn.Conv2d(channel * num_branches, channel, 
                                 kernel_size=1, groups=1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(channel)
        self.fire = Fire(in_channels=channel,Times=Times)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, fmap):
        # input = torch.cat(fmap, 1)
        input = fmap
        x = self.bn1(self.conv1(input))
        x = self.bn1_1(self.conv1_1(x))
        x = self.fire(x)

        return x