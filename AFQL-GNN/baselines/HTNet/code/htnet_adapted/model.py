"""Dense, batched implementation of HTNet's heterogeneous edge-aware GAT."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class EdgeAwareRelation(nn.Module):
    """Relation-specific EGAT: edge update, attention, and weighted messages."""

    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.hidden, self.heads, self.head_dim = hidden, heads, hidden // heads
        self.src_edge = nn.Linear(hidden, hidden, bias=False)
        self.dst_edge = nn.Linear(hidden, hidden, bias=False)
        self.edge_edge = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn)

    def edge_update(self, src: torch.Tensor, dst: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(self.src_edge(src) + self.dst_edge(dst) + self.edge_edge(edge) + self.bias, 0.2)

    def forward_to_index(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge: torch.Tensor,
        dst_index: torch.Tensor,
        src_valid: torch.Tensor,
        dst_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Edges are aligned with src; aggregate them into indexed destinations."""
        n, e, h = src.shape
        edge_out = self.edge_update(src, dst, edge)
        score = (edge_out.view(n, e, self.heads, self.head_dim) * self.attn).sum(-1)
        value = self.value(src).view(n, e, self.heads, self.head_dim)
        out = torch.zeros((n, dst_valid.shape[1], self.heads, self.head_dim), device=src.device, dtype=src.dtype)
        valid = src_valid & dst_valid.gather(1, dst_index.clamp(0, dst_valid.shape[1] - 1))
        # Networks are small (<= 60 flows and <= 4 gNBs); this avoids optional scatter packages.
        for d in range(dst_valid.shape[1]):
            m = valid & (dst_index == d)
            if not m.any():
                continue
            masked = score.masked_fill(~m.unsqueeze(-1), -torch.inf)
            alpha = torch.softmax(masked, dim=1).nan_to_num(0.0)
            out[:, d] = (alpha.unsqueeze(-1) * value).sum(1)
        return self.dropout(out.reshape(n, dst_valid.shape[1], h)), edge_out

    def forward_one_to_one(
        self, src: torch.Tensor, dst: torch.Tensor, edge: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_out = self.edge_update(src, dst, edge)
        # One serving AP per flow: edge softmax is exactly one on valid edges.
        out = self.dropout(self.value(src)) * valid.unsqueeze(-1)
        return out, edge_out


class HTLayer(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.sta_ap = EdgeAwareRelation(hidden, heads, dropout)
        self.ap_sta = EdgeAwareRelation(hidden, heads, dropout)
        self.ap_ap = EdgeAwareRelation(hidden, heads, dropout)
        self.ap_norm = nn.LayerNorm(hidden)
        self.sta_norm = nn.LayerNorm(hidden)

    def forward(
        self,
        ap: torch.Tensor,
        sta: torch.Tensor,
        e_sta_ap: torch.Tensor,
        e_ap_sta: torch.Tensor,
        e_ap_ap: torch.Tensor,
        serving: torch.Tensor,
        ap_mask: torch.Tensor,
        sta_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n, a, h = ap.shape
        s = sta.shape[1]
        idx = serving.clamp(0, max(a - 1, 0))
        dst_ap = ap.gather(1, idx.unsqueeze(-1).expand(-1, -1, h))
        sta_to_ap, e_sta_ap = self.sta_ap.forward_to_index(sta, dst_ap, e_sta_ap, idx, sta_mask, ap_mask)

        src_ap = dst_ap
        ap_to_sta, e_ap_sta = self.ap_sta.forward_one_to_one(src_ap, sta, e_ap_sta, sta_mask)

        if a > 1:
            src_ids, dst_ids = zip(*[(i, j) for i in range(a) for j in range(a) if i != j])
            src_ids = torch.tensor(src_ids, device=ap.device)
            dst_ids = torch.tensor(dst_ids, device=ap.device)
            src = ap[:, src_ids]
            dst = ap[:, dst_ids]
            valid = ap_mask[:, src_ids]
            ap_to_ap, e_ap_ap = self.ap_ap.forward_to_index(src, dst, e_ap_ap, dst_ids.expand(n, -1), valid, ap_mask)
            ap_new = 0.5 * (sta_to_ap + ap_to_ap)
        else:
            ap_new = sta_to_ap
        ap_new = F.relu(self.ap_norm(ap_new)) * ap_mask.unsqueeze(-1)
        sta_new = F.relu(self.sta_norm(ap_to_sta)) * sta_mask.unsqueeze(-1)
        return ap_new, sta_new, e_sta_ap, e_ap_sta, e_ap_ap


class HTNetAdapted(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        layers: int = 2,
        heads: int = 1,
        dropout: float = 0.1,
        lstm_layers: int = 2,
        use_lstm: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.use_lstm = use_lstm
        self.ap_in = nn.Linear(7, hidden)
        self.sta_in = nn.Linear(4, hidden)
        self.edge_in = nn.Linear(4, hidden)
        self.layers = nn.ModuleList([HTLayer(hidden, heads, dropout) for _ in range(layers)])
        self.jk = nn.Sequential(nn.Linear(hidden * (layers + 2), hidden), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(hidden, hidden, num_layers=lstm_layers, batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.readout = nn.Linear(hidden, 1)
        self.softplus = nn.Softplus()

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        ap_x, sta_x, link_x = batch["ap_x"], batch["sta_x"], batch["link_x"]
        b, t, a, _ = ap_x.shape
        s = sta_x.shape[2]
        ap_mask = batch["ap_mask"].reshape(b * t, a)
        sta_mask = batch["sta_mask"].reshape(b * t, s)
        ap = F.relu(self.ap_in(ap_x)).reshape(b * t, a, self.hidden) * ap_mask.unsqueeze(-1)
        sta = F.relu(self.sta_in(sta_x)).reshape(b * t, s, self.hidden) * sta_mask.unsqueeze(-1)
        edge = F.relu(self.edge_in(link_x)).reshape(b * t, s, self.hidden) * sta_mask.unsqueeze(-1)
        e_sta_ap, e_ap_sta = edge, edge.clone()
        e_ap_ap = torch.zeros((b * t, a * max(a - 1, 0), self.hidden), device=ap.device, dtype=ap.dtype)
        serving = batch["serving"].reshape(b * t, s)
        sta_history = [sta, edge]
        for layer in self.layers:
            ap, sta, e_sta_ap, e_ap_sta, e_ap_ap = layer(
                ap, sta, e_sta_ap, e_ap_sta, e_ap_ap, serving, ap_mask, sta_mask
            )
            sta_history.append(sta)
        h = self.jk(torch.cat(sta_history, dim=-1)).reshape(b, t, s, self.hidden)
        if self.use_lstm:
            h = h.permute(0, 2, 1, 3).reshape(b * s, t, self.hidden)
            h = self.lstm(h)[0][:, -1].reshape(b, s, self.hidden)
        else:
            h = h[:, -1]
        return self.softplus(self.readout(h).squeeze(-1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

