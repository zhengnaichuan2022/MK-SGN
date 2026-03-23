import math

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

class FeatureExtractor(nn.Module):
    def __init__(self, model, target_layers):
        super(FeatureExtractor, self).__init__()
        self.model = model
        self.target_layers = target_layers

    def forward(self, x):
        N, C, T, V, M = x.size()

        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        
        outputs = []

        found_all_target_layers = False

        for name, module in self.model.module._modules.items():
            x = module(x)
            if len(x.shape) == 3:
                x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
            if name in self.target_layers:
                N, C, T, V = x.size()
                x =x.view(-1,M, C, T, V)
                outputs.append(x)
                if len(outputs) == len(self.target_layers):
                    found_all_target_layers = True
                    break
        
        if not found_all_target_layers:
            print("Warning: Not all target layers' outputs were found.")

        return outputs