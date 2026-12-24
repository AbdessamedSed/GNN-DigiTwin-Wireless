import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from wirelessnet_full.model import WirelessNetFull

class WirelessNetNoDelay(WirelessNetFull):
    def __init__(self, hidden_dim=64):
        super().__init__(hidden_dim)
        self.local_comm=nn.Linear(10,hidden_dim,bias=False)
        self.local_interference=nn.Linear(10,hidden_dim,bias=False)
    def forward(self,g):
        if g['flow_feat'].shape[1]!=4: raise ValueError('Expected four delay-free flow features')
        return super().forward(g)

class AFQLLite(nn.Module):
    """K shared spatial rounds, no history; attention isolated by snapshot."""
    def __init__(self,hidden_dim=48,iterations=4):
        super().__init__(); d=hidden_dim; self.iterations=iterations
        if d%4: raise ValueError('hidden_dim must be divisible by 4')
        self.femb=nn.Linear(4,d); self.qemb=nn.Linear(5,d); self.lemb=nn.Linear(6,d)
        self.fq=nn.Linear(d,d); self.lq=nn.Linear(d,d); self.ql=nn.Linear(d,d)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True,dropout=.1)
        self.qgru=nn.GRUCell(d,d)
        self.gate=nn.Linear(2*d,d); self.value=nn.Linear(d,d)
        self.qnorm=nn.LayerNorm(d); self.lnorm=nn.LayerNorm(d); self.fnorm=nn.LayerNorm(d)
        self.readout=nn.Sequential(nn.Linear(d,d//2),nn.GELU(),nn.Linear(d//2,1))
        if sum(p.numel() for p in self.parameters() if p.requires_grad)>50000:
            raise ValueError('AFQL-Lite exceeds 50k parameters')
    def forward(self,g):
        device=self.femb.weight.device
        def t(k,dtype=torch.float32): return torch.as_tensor(g[k],dtype=dtype,device=device)
        f,q,l=F.gelu(self.femb(t('flow_feat'))),F.gelu(self.qemb(t('queue_feat'))),F.gelu(self.lemb(t('link_feat')))
        fq,ql=t('flow_to_queue',torch.long),t('queue_to_link',torch.long)
        sizes=g['link_sizes']; sizes=list(map(int,sizes)); lens=torch.tensor(sizes,device=device)
        mask=torch.arange(max(sizes),device=device)[None,:]>=lens[:,None]
        count=torch.bincount(fq,minlength=len(q)).clamp_min(1).to(q.dtype)[:,None]
        for _ in range(self.iterations):
            fa=torch.zeros_like(q).index_add(0,fq,self.fq(f))/count
            padded=pad_sequence(l.split(sizes),batch_first=True)
            a,_=self.attn(padded,padded,padded,key_padding_mask=mask,need_weights=False)
            l=self.lnorm(l+a[~mask])
            q=self.qnorm(self.qgru(fa+self.lq(l[ql]),q))
            # one queue per link, verified by loader
            l2q=torch.empty(len(l),dtype=torch.long,device=device); l2q[ql]=torch.arange(len(q),device=device)
            l=self.lnorm(l+F.gelu(self.ql(q[l2q])))
            qi=q[fq]; gate=torch.sigmoid(self.gate(torch.cat([f,qi],dim=-1)))
            f=self.fnorm(f+gate*self.value(qi))
        return self.readout(f).squeeze(-1),f
