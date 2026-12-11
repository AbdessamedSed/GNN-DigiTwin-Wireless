"""WirelessNet B.1 adaptation, Perdomo et al. (2025), equations 4–9.
One directed serving BS -> UE edge per eligible DL UE, unit edge weight.
No attention, reverse edges, temporal history or explicit F/Q/L message passing.
"""
import torch
from torch import nn
from torch.nn import functional as F

class WirelessNetB1(nn.Module):
    def __init__(self, hidden_dim=64, num_heads=4, iterations=4, dropout=0.1, target='throughput'):
        super().__init__()
        if target != 'throughput':
            raise ValueError('DL throughput only')
        self.target = target
        # Original B.1 has one GNN layer; unused AFQL interface arguments intentional.
        self.message = nn.Sequential(nn.Linear(5, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.local = nn.Linear(13, hidden_dim, bias=False)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, graph):
        device = self.local.weight.device
        def tensor(k, dtype=torch.float32):
            return torch.as_tensor(graph[k], dtype=dtype, device=device)
        f, q, l = tensor('flow_feat'), tensor('queue_feat'), tensor('link_feat')
        fq = tensor('flow_to_queue', torch.long)
        ql = tensor('queue_to_link', torch.long)
        first = tensor('bs_first_queue', torch.long)
        serving = tensor('queue_to_bs', torch.long)
        # Use the same normalized values as AFQL, not a second fit of the stats.
        bs = torch.cat((q[first, 2:5], l[ql[first], 4:6]), dim=1)
        ue = torch.cat((f, q[fq, :2], l[ql[fq], :4]), dim=1)
        # For one communication neighbor and weight 1, max pooling is exactly a gather.
        a = self.message(bs)[serving[fq]]
        h = F.relu(self.local(ue) + a)
        # AFQL trains one graph at a time; BN cannot estimate variance for N=1.
        # Use running statistics only in this singleton case, without dropping the graph.
        if self.training and h.shape[0] == 1:
            h = F.batch_norm(h, self.bn.running_mean, self.bn.running_var, self.bn.weight, self.bn.bias, False, 0.0, self.bn.eps)
        else:
            h = self.bn(h)
        return self.readout(h).squeeze(-1), h
