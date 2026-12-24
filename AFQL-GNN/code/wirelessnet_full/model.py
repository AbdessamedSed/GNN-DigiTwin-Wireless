import torch
from torch import nn
from torch.nn import functional as F

class WirelessNetFull(nn.Module):
    """Two relation-specific message and local-update functions (Eq. 4–9)."""
    def __init__(self,hidden_dim=64):
        super().__init__()
        def message(): return nn.Sequential(nn.Linear(5,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,hidden_dim,bias=False))
        self.comm=message(); self.interference=message()
        self.local_comm=nn.Linear(13,hidden_dim,bias=False)
        self.local_interference=nn.Linear(13,hidden_dim,bias=False)
        self.bn=nn.BatchNorm1d(hidden_dim); self.readout=nn.Linear(hidden_dim,1)
    def forward(self,g):
        device=self.readout.weight.device
        def t(k,dtype=torch.float32): return torch.as_tensor(g[k],dtype=dtype,device=device)
        f,q,l=t('flow_feat'),t('queue_feat'),t('link_feat')
        fq,ql=t('flow_to_queue',torch.long),t('queue_to_link',torch.long)
        bs=t('bs_feat'); serving=t('queue_to_bs',torch.long)
        ue=torch.cat((f,q[fq,:2],l[ql[fq],:4]),dim=1)
        ac=self.comm(bs)[serving]*t('comm_weight')[:,None]
        src,dst=t('int_src',torch.long),t('int_dst',torch.long)
        messages=self.interference(bs)[src]*t('int_weight')[:,None]
        ai=torch.full_like(ac,-torch.inf)
        ai=ai.scatter_reduce(0,dst[:,None].expand_as(messages),messages,reduce='amax',include_self=True)
        ai=torch.where(torch.isneginf(ai),torch.zeros_like(ai),ai)
        h=F.relu(self.local_comm(ue)+self.local_interference(ue)+ac[fq]+ai[fq])
        if self.training and len(h)==1:
            h=F.batch_norm(h,self.bn.running_mean,self.bn.running_var,self.bn.weight,self.bn.bias,False,0.,self.bn.eps)
        else: h=self.bn(h)
        return self.readout(h).squeeze(-1),h
