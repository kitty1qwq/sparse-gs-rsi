"""Bounded self-improvement: Transformer + REINFORCE acquisition + validation rollback."""
import argparse, copy, hashlib, io, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

class Detector(nn.Module):
    def __init__(self):
        super().__init__(); self.embed=nn.Linear(8,32); self.pos=nn.Parameter(torch.zeros(1,16,32))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True),2,enable_nested_tensor=False)
        self.head=nn.Linear(32,1)
    def forward(self,x): return self.head(self.encoder(self.embed(x)+self.pos).mean(1)).squeeze(-1)

def digest(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); rank=np.argsort(-p,kind='stable'); z=y[rank]
    # AP groups tied scores; this matches non-interpolated threshold AP.
    end=np.r_[np.flatnonzero(np.diff(p[rank])),len(p)-1]; tp=np.cumsum(z)[end]; n=end+1
    ap=float((np.diff(np.r_[0,tp])*tp/n).sum()/max(1,y.sum()))
    pred=p>=0.5; t=float((pred*y).sum()); fp=float((pred*(1-y)).sum()); fn=float(((~pred)*y).sum())
    return dict(ap=ap,f1=2*t/max(1,2*t+fp+fn),precision=t/max(1,t+fp),recall=t/max(1,t+fn),brier=float(((p-y)**2).mean()))

@torch.no_grad()
def predict(m,x,ids):
    m.eval(); return torch.cat([m(x[c]).sigmoid().cpu() for c in torch.as_tensor(ids,device=x.device).split(512)]).numpy()
