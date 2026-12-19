"""Handwritten sampling and per-example group statistics."""
import torch
from torch import nn
from torch.nn import functional as F

class AntiAlias(nn.Module):
    def __init__(self,edge='reflect',identity=False):
        super().__init__()
        if edge not in ('reflect','replicate'):raise ValueError(edge)
        # 7 x 7 after dense max. Indexing avoids the CUDA reflection_pad2d backward.
        order=[1 if edge=='reflect' else 0,*range(7),5 if edge=='reflect' else 6]
        self.register_buffer('order',torch.tensor(order))
        c=torch.tensor([0.,1.,0.] if identity else [.25,.50,.25])
        self.register_buffer('kernel',torch.outer(c,c)[None,None].repeat(32,1,1,1))
    def forward(self,x):
        if x.dtype not in (torch.float32,torch.float64):raise TypeError("Only FP32 and FP64 supported")
        if not x.numel() or x.shape[1:]!=(32,8,8):raise ValueError('32x8x8 expected')
        dense=F.max_pool2d(x,2,1)
        padded=dense.index_select(2,self.order).index_select(3,self.order)
        return F.conv2d(padded,self.kernel,stride=2,groups=32)

class SampleNorm(nn.Module):
    def __init__(self,c,groups=4,eps=1e-5):
        super().__init__()
        if eps<=0 or c<1 or groups<1 or c%groups:raise ValueError('groups')
        self.channels=c
        self.eps=eps
        self.groups=groups
        self.weight=nn.Parameter(torch.ones(c))
        self.bias=nn.Parameter(torch.zeros(c))
    def forward(self,x):
        if x.ndim!=4 or not x.numel() or x.size(1)!=self.channels:raise ValueError('shape')
        if x.dtype not in (torch.float32,torch.float64):raise TypeError("Only FP32 and FP64 supported")
        t=x.reshape(len(x),self.groups,-1)
        centered=t-t.mean(-1,keepdim=True)
        u=centered*torch.rsqrt(centered.square().mean(-1,keepdim=True)+self.eps)
        return u.reshape_as(x)*self.weight[None,:,None,None]+self.bias[None,:,None,None]
