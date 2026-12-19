"""Preserve phase-one tensor layout. Multi-head attention is implemented here."""
import math
import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(32,96)
        self.proj=nn.Linear(32,32)
        self.capture=True
        self.weights=None
    def forward(self,x):
        b,n,c=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,4,8).permute(2,0,3,1,4).unbind(0)
        weights=(q@k.transpose(-2,-1)/math.sqrt(8)).softmax(-1)
        self.weights=weights.detach() if self.capture else None
        return self.proj((weights@v).transpose(1,2).reshape(b,n,c))

class Classifier(nn.Module):
    def __init__(self,encoder=True,position=False):
        super().__init__()
        if position and not encoder:raise ValueError('Position requires encoder')
        self.conv=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),
            nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2))
        self.head=nn.Linear(32,10)
        self.enc=encoder
        if self.enc:
            self.attn=Attention()
            self.ln1=nn.LayerNorm(32)
            self.ln2=nn.LayerNorm(32)
            self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
            self.drop=nn.Dropout(.1)
        self.pos=nn.Parameter(torch.randn(1,16,32)*.02) if position else None
    def forward(self,x):
        if x.shape[1:]!=(1,8,8):raise ValueError('Expected grayscale digits')
        h=self.conv(x).flatten(2).transpose(1,2)
        if self.pos is not None:h=h+self.pos
        if self.enc:
            h=h+self.drop(self.attn(self.ln1(h)))
            h=h+self.drop(self.ff(self.ln2(h)))
        return self.head(h.mean(1))

__all__=['Classifier','Attention']
