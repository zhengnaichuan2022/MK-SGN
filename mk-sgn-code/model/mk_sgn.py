import math

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from spikingjelly.activation_based import neuron, layer, functional
from spikingjelly.activation_based.encoding import *


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)

import math

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)

 
import torch
import torch.nn as nn
import torch.nn.functional as F


class NormalizeSkeleton(nn.Module):
    def __init__(self, num_features):
        super(NormalizeSkeleton, self).__init__()
        self.batch_norm = nn.BatchNorm1d(num_features)

    def forward(self, x):
        # Reshape tensor to (N * T, V * C)
        N, C, T, V = x.size()
        x = x.permute(0, 2, 3, 1).contiguous().view(N * T, V * C)
        
        # Apply batch normalization along the last dimension
        x = self.batch_norm(x)

        # Reshape back to original shape
        x = x.view(N, T, V, C)
        # Normalize each coordinate dimension separately
        for c in range(C):
            # Select coordinates for current dimension (x, y, or z)
            coord = x[:, :, :, c]
            # Normalize along the coordinate dimension (V)
            coord_min = coord.min(dim=2, keepdim=True)[0]
            coord_max = coord.max(dim=2, keepdim=True)[0]
            coord = (coord - coord_min) / (coord_max - coord_min + 1e-8)  # Avoid division by zero
            x[:, :, :, c] = coord
        x = x.permute(0,3,1,2).contiguous()
        return x
    
class MineRNN(nn.Module):
    def __init__(self, num_coords=6, num_frame=64, num_point=25, hidden_size=100):
        super().__init__()
        self.num_frame = num_frame
        self.hidden_size = hidden_size
        self.num_point = num_point
        self.num_coords = num_coords

        # LSTM for processing time sequences
        self.lstm = nn.LSTM(input_size=num_coords*num_point, hidden_size=hidden_size, batch_first=True)

        # Final layer: Fully connected layer
        self.fc = nn.Linear(hidden_size, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.normal_(param, std=0.02)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        nn.init.normal_(self.fc.weight, std=0.02)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, input):
        # Adjust input shape for LSTM
        if len(input.shape) == 5:  # If batch and sequence are separate
            N, M, C, T, V = input.shape
            input = input.view(N * M, T, C * V)  # Merge batch and sequence
        else:  # If batch and sequence dimensions are already merged
            NM, C, T, V = input.shape
            input = input.view(NM, T, C * V)  # Keep batch and sequence merged

        # Passing the input through LSTM
        output, (hn, cn) = self.lstm(input)

        # Only take the output of the last time step
        last_output = output[:, -1, :]

        # Passing the last output through a fully connected layer
        output = self.fc(last_output)
        return output

     
class MSA_Conv(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        layer=1
    ):
        super().__init__()
        self.dim=dim
        self.num_heads = num_heads
        self.scale = 0.125
        self.q_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.q_bn = nn.BatchNorm2d(dim)
        self.q_lif =neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
        self.k_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.k_bn = nn.BatchNorm2d(dim)
        self.k_lif = neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
        self.v_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False)
        self.v_bn = nn.BatchNorm2d(dim)
        self.v_lif = neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
        self.attn_lif =neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
        self.talking_heads_lif =neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
        self.shortcut_lif = neuron.LIFNode(step_mode='m',v_threshold=0.5,backend='cupy')
        self.proj_conv = nn.Conv2d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm2d(dim)
        self.layer = layer

    def forward(self,x,hook=None):
        N, B, C, T, V = x.shape
        identity = x
        O = T*V        
        x = self.shortcut_lif(x)
        if hook is not None:
            hook[self._get_name() +str(self.layer)+"_lifx"] = x.detach()   
        x_for_qkv = x.flatten(0, 1)
        q_conv_out = self.q_conv(x_for_qkv)
        q_conv_out = self.q_bn(q_conv_out).reshape(N, B, C, T, V).contiguous()
        q_conv_out = self.q_lif(q_conv_out)  
        if hook is not None:
            hook[self._get_name()+str(self.layer)+"_lifq"] = q_conv_out   
        q = (
            q_conv_out.flatten(3)
            .transpose(-1, -2)
            .reshape(N, B, O, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        k_conv_out = self.k_conv(x_for_qkv)
        k_conv_out = self.k_bn(k_conv_out).reshape(N, B, C, T, V).contiguous()
        k_conv_out = self.k_lif(k_conv_out) 
        if hook is not None:
            hook[self._get_name() +str(self.layer)+ "_lifk"] = k_conv_out       
        k = (
            k_conv_out.flatten(3)
            .transpose(-1, -2)
            .reshape(N, B, O, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )   
   
        v_conv_out = self.v_conv(x_for_qkv)
        v_conv_out = self.v_bn(v_conv_out).reshape(N, B, C, T, V).contiguous()
        v_conv_out = self.v_lif(v_conv_out) 
        if hook is not None:
            hook[self._get_name()+str(self.layer)+"_lifv"] = v_conv_out                    
        v = (
            v_conv_out.flatten(3)
            .transpose(-1, -2)
            .reshape(N, B, O, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )  

        kv = k.mul(v)      

        kv = kv.sum(dim=-2, keepdim=True)

        kv = self.talking_heads_lif(kv)    
        if hook is not None:
            hook[self._get_name()+str(self.layer)+ "_lifkv"] = kv            
        x = q.mul(kv)
        x = x.transpose(3, 4).reshape(N,B, C, T, V).contiguous()
        kv = x

        x = (
            self.proj_bn(self.proj_conv(x.flatten(0, 1)))
            .reshape(N,B, C, T, V).contiguous()
            .contiguous()
        )  
  
        return x,kv,hook

    
class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1,Times=10,num_point=25,layer=1,res=None):
        super(unit_tcn, self).__init__()
        self.out_c = out_channels
        self.num_point=num_point
        self.res= res
        self.T_v = 64
        self.layer=layer
        self.Times= Times
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = neuron.LIFNode(step_mode='m',backend='cupy')
        
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self,x,hook):
        B,C,T,V = x.shape
        M = int(B/self.Times)
        x=self.bn(self.conv(x))
        x = x.reshape(self.Times,M,self.out_c,-1,V)
        x = self.relu(x)
        if hook is not None:
            hook[self._get_name() + str(self.layer)+str(self.res)+"_lif"] = x   
        x= x.flatten(0,1).contiguous()
        return x,hook

class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, A, adaptive=True,Times =10,layer=1):
        super(unit_gcn, self).__init__()
        self.out_c = out_channels
        self.layer = layer
        self.in_c = in_channels
        self.Times=Times
        self.num_subset = A.shape[0]
        self.adaptive = adaptive
        if adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)), requires_grad=True)
        else:
            self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)

        self.conv_d = nn.ModuleList()
        for i in range(self.num_subset):
            self.conv_d.append(nn.Conv2d(in_channels, out_channels, 1))

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x

        self.bn = nn.BatchNorm2d(out_channels)
        self.SSA = MSA_Conv(out_channels,num_heads=8,layer=self.layer)
        self.lif1 =neuron.LIFNode(step_mode='m',backend='cupy')
        self.lif2 = neuron.LIFNode(step_mode='m',backend='cupy')
        self.relu =neuron.LIFNode(step_mode='m',backend='cupy')

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)
        for i in range(self.num_subset):
            conv_branch_init(self.conv_d[i], self.num_subset)

    def L2_norm(self, A):
        # A:N,V,V
        A_norm = torch.norm(A, 2, dim=1, keepdim=True) + 1e-4  # N,1,V
        A = A / A_norm
        return A
    

    def forward(self, x,hook=None):
        N, C, T, V = x.size()
        M = int(N/self.Times)
        y = None
        if self.adaptive:
            A = self.PA
            A = self.L2_norm(A)
        else:
            A = self.A.cuda(x.get_device())
        for i in range(self.num_subset):
            
            A1 = A[i]
            A2 = x.view(N, C * T, V)
            z = self.conv_d[i](torch.matmul(A2, A1).view(N, C, T, V))
            y = z + y if y is not None else z
        y = self.bn(y).reshape(self.Times,M, self.out_c, T, V).contiguous()
        y = self.lif1(y)
        if hook is not None:
            hook[self._get_name() +str(self.layer)+"_lif2"] = y.detach()       
        y =y+ self.lif2(self.down(x).reshape(self.Times,M, self.out_c, T, V).contiguous())
        if hook is not None:
            hook[self._get_name() +str(self.layer)+ "_lif3"] = y.detach()   
        y,kv,hook = self.SSA(y,hook)
        y = y.flatten(0,1).contiguous()
        return y,kv,hook


class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, adaptive=True,Times = 10,num_point=25,layer=1):
        super(TCN_GCN_unit, self).__init__()
        self.Times = Times
        self.layer = layer
        self.num_point = num_point
        self.shortcut_lif = neuron.LIFNode(step_mode='m',backend='cupy')
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive,Times=self.Times,layer=self.layer)
        self.tcn1 = unit_tcn(out_channels, out_channels, stride=stride,Times=self.Times,num_point=self.num_point,layer=self.layer)
        self.relu = neuron.LIFNode(step_mode='m',backend='cupy')
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

        self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride,Times=self.Times,num_point=self.num_point,layer=self.layer,res='res')

    def forward(self, x,hook=None):
        B,C,T,V = x.shape
        M = int(B/self.Times)
        x = x.reshape(self.Times,M,C,T,V).contiguous()
        x = x.flatten(0,1).contiguous()
        g,kv,hook = self.gcn1(x,hook)
        y,hook = self.tcn1(g,hook)

        if self.in_channels == self.out_channels and (self.stride == 1):
            x =  x
            y = y+x
        else:
            x,hook = self.residual(x,hook)
            y = y+x
        
        return y,kv,hook


class Model(nn.Module):
    def __init__(self, num_class=60, num_point=25, num_person=1, graph=None, graph_args=dict(), in_channels=3,
                 drop_out=0.45, adaptive=True, num_set=3,Times=4):
        super(Model, self).__init__()

        if graph is None:
            raise ValueError()
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        self.Times=Times
        A = np.stack([np.eye(num_point)] * num_set, axis=0)
        # A = self.graph.A # 3,25,25
        self.multimodelfusion = MMF(num_point=num_point, num_person=num_person,in_channels=3,Times=self.Times)
        self.Times = Times
        self.num_class = num_class
        self.num_point = num_point
        self.num_frames = 64
        self.l1 = TCN_GCN_unit(3, 64, A, residual=False, adaptive=adaptive,Times = self.Times,num_point=self.num_point,layer=1)
        self.l2 = TCN_GCN_unit(64, 64, A, adaptive=adaptive,Times = self.Times,num_point=self.num_point,layer=2)
      
        self.l5 = TCN_GCN_unit(64, 128, A, stride=2, adaptive=adaptive,Times = self.Times,num_point=self.num_point,layer=3)
        self.l6 = TCN_GCN_unit(128, 128, A, adaptive=adaptive,Times = self.Times,num_point=self.num_point,layer=4)
      
        self.l8 = TCN_GCN_unit(128, 256, A,  stride=2, adaptive=adaptive,Times = self.Times,num_point=self.num_point,layer=4)
        self.l10 = TCN_GCN_unit(256, 256, A, adaptive=adaptive,Times = self.Times,num_point=self.num_point,layer=6)
        self.fc = nn.Linear(256, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        # bn_init(self.data_bn, 1)
        if drop_out:
            self.drop_out = nn.Dropout(drop_out)
        else:
            self.drop_out = lambda x: x
    def forward(self, x_tuple,hook=None):
        Times = self.Times
        x1, x2, x3, x4 = x_tuple
        if len(x1.shape) == 3:
            N, T, VC = x2.shape
            x1 = x1.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        if len(x2.shape) == 3:
            N, T, VC = x2.shape
            x2 = x2.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        if len(x3.shape) == 3:
            N, T, VC = x3.shape
            x3 = x3.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        if len(x4.shape) == 3:
            N, T, VC = x4.shape
            x4 = x4.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        N, C, T, V, M = x1.size()
        x,mi_value,hook= self.multimodelfusion(x_tuple,hook)
        # x = self.proj_bn(x).reshape(self.Times,N * M, C, T, V).contiguous()
        # x = self.proj_lif(x).flatten(0, 1).contiguous()
        # get fire
        x,kv1,hook = self.l1(x,hook)
        x,kv2,hook = self.l2(x,hook)
        # x = self.l3(x)
        # x = self.l4(x)
        x,kv3,hook = self.l5(x,hook)
        x,kv4,hook = self.l6(x,hook)
        # x = self.l7(x)
        x,kv5,hook = self.l8(x,hook)
        # x = self.l9(x)
        x,kv6,hook = self.l10(x,hook)

        # Times*N*M,C,T,V
        c_new = x.size(1)
        x = x.view(Times,N, M, c_new, -1)
        x = x.mean(4).mean(2)
        x = self.drop_out(x).mean(0)
        if hook is not None:
            return self.fc(x),hook
        else:
            return self.fc(x),[kv1,kv2,kv3,kv4,kv5,kv6]
    


class Fire(nn.Module):
    def __init__(self,num_point=25, num_person=2,in_channels=3,Times=4,layer=1):
        super(Fire, self).__init__()
        self.num_person = num_person
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        self.normalization = NormalizeSkeleton(3*num_point)
        self.Times = Times
        self.proj_conv = nn.Conv2d(
            3,3,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.proj_bn = nn.BatchNorm2d(3)
        self.proj_lif = neuron.LIFNode(step_mode='m',backend='cupy')
        self.layer=layer
    def forward(self,x,hook=None):
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        # print(x.size())
        # print(self.num_person)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)
        x = self.normalization(x)
        x = (x.unsqueeze(0)).repeat(self.Times, 1, 1, 1, 1)
        x = x.view(self.Times, N*M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M * self.Times, C, T, V)
        x = self.proj_conv(x)
        x = self.proj_bn(x).reshape(self.Times,N * M, C, T, V).contiguous()

        x = self.proj_lif(x).flatten(0, 1).contiguous()
        if hook is not None:
            hook[self._get_name() +str(self.layer)+"_lif"] = x.detach()
        return x,hook

class  MMF(nn.Module):
    def __init__(self,num_point=25, num_person=2,in_channels=3,Times=4):
        super(MMF, self).__init__()
        self.fire1= Fire(num_point, num_person,in_channels,Times,layer=1)
        self.fire2= Fire(num_point, num_person,in_channels,Times,layer=2)
        self.fire3 = Fire(num_point, num_person,in_channels,Times,layer=3)
        self.fire4 = Fire(num_point, num_person,in_channels,Times,layer=4)
        self.mine_net = MineRNN(6,64,num_point)

    def forward(self, x_tuple,hook=None):
        x1, x2, x3, x4 = x_tuple
        x1,hook = self.fire1(x1,hook)
        x2,hook = self.fire2(x2,hook)
        x3,hook = self.fire3(x3,hook)
        x4,hook = self.fire4(x4,hook)
        x_fused,mi_value=self.calculate_weighted_fusion(x1,x2,x3,x4)

        return x_fused,mi_value,hook
    
    
    def learn_mine(self, batch,ma_rate=0.01):

        x, y = batch
        joint = torch.cat((x, y), dim=1)
        N, C, T, V = y.size()
        y_shuffled = y[torch.randperm(N)]
        marginal = torch.cat((x, y_shuffled), dim=1)
        mi_lb, t, et = self.mutual_information(joint, marginal)

        # loss = -(torch.mean(t) - (1 / ma_et.mean()).detach() * torch.mean(et))
        return mi_lb
    
    def mutual_information(self, joint, marginal):
        t = self.mine_net(joint)
        et = torch.exp(self.mine_net(marginal))
        mi_lb = torch.mean(t) - torch.log(torch.mean(et))
        return mi_lb, t, et

    def calculate_weighted_fusion(self,x1, x2, x3, x4):
        mi_matrix = torch.zeros((4, 4))
        sequences = [x1, x2, x3, x4]
        mi_value = 0.0
        # Calculate mutual information matrix
        for i in range(4):
            for j in range(i + 1, 4):
                pair_key = (i, j)
                # Assuming learn_mine is modified to return mi_lb as "mi" here
                mi = self.learn_mine((sequences[i], sequences[j]),ma_rate=0.01)
                mi_matrix[i, j] = mi.item()  # Use the mutual information estimate
                mi_matrix[j, i] = mi.item()  # Mutual information is symmetric
                mi_value += mi

        weights = torch.sum(mi_matrix, dim=1) / torch.sum(mi_matrix)

        min_val, max_val = 0.5, 1.5
        range_val = max_val - min_val

        weights_normalized = (weights - weights.min()) / (weights.max() - weights.min())
        weights = (range_val * weights_normalized) + min_val
        x_fused = torch.zeros_like(x1)
        for i in range(4):
            x_fused += weights[i] * sequences[i]+sequences[i]

        
        return x_fused,mi_value