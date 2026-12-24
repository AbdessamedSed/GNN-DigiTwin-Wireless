import torch

from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from ablation_k4.model import AFQLLite

VARIANTS = {
    "A00": (True, True, True),
    "A01": (False, True, True),
    "A02": (True, False, True),
    "A03": (True, True, False),
    "A04": (False, False, False)
}


class AFQLAblation(AFQLLite):

    def __init__(
        self,
        hidden_dim=52,
        iterations=4,
        variant="A00"
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            iterations=iterations
        )

        self.variant = variant

        (
            self.use_attention,
            self.use_gru,
            self.use_gating
        ) = VARIANTS[variant]

        # Remove unused parameters.
        if not self.use_attention:
            del self.attn

        if not self.use_gru:
            del self.qgru

        if not self.use_gating:
            del self.gate

    def forward(self, g):

        device = self.femb.weight.device

        def t(k, dtype=torch.float32):
            return torch.as_tensor(
                g[k], dtype=dtype, device=device
            )

        f = F.gelu(self.femb(t("flow_feat")))
        q = F.gelu(self.qemb(t("queue_feat")))
        l = F.gelu(self.lemb(t("link_feat")))

        fq = t("flow_to_queue", torch.long)
        ql = t("queue_to_link", torch.long)

        sizes = list(map(int, g["link_sizes"]))

        if sum(sizes) != len(l):
            raise ValueError("Invalid snapshot boundaries")

        lens = torch.tensor(sizes, device=device)

        mask = (
            torch.arange(max(sizes), device=device)[None, :]
            >= lens[:, None]
        )

        count = torch.bincount(
            fq, minlength=len(q)
        ).clamp_min(1).to(q.dtype)[:, None]

        l2q = torch.empty(
            len(l),
            dtype=torch.long,
            device=device
        )

        l2q[ql] = torch.arange(len(q), device=device)

        for _ in range(self.iterations):

            # Flow -> Queue.
            fa = torch.zeros_like(q).index_add(
                0, fq, self.fq(f)
            ) / count

            # Spatial attention between links.
            if self.use_attention:

                padded = pad_sequence(
                    l.split(sizes),
                    batch_first=True
                )

                a, _ = self.attn(
                    padded,
                    padded,
                    padded,
                    key_padding_mask=mask,
                    need_weights=False
                )

                l = self.lnorm(l + a[~mask])

            else:

                # Preserve normalization without attention.
                l = self.lnorm(l)

            # Link -> Queue.
            message = fa + self.lq(l[ql])

            # Queue update.
            if self.use_gru:

                q = self.qnorm(
                    self.qgru(message, q)
                )

            else:

                # Parameter-free residual update.
                q = self.qnorm(
                    q + F.gelu(message)
                )

            # Queue -> Link.
            l = self.lnorm(
                l + F.gelu(self.ql(q[l2q]))
            )

            # Queue -> Flow.
            qi = q[fq]

            if self.use_gating:

                gate = torch.sigmoid(
                    self.gate(
                        torch.cat([f, qi], dim=-1)
                    )
                )

                f = self.fnorm(
                    f + gate * self.value(qi)
                )

            else:

                # Same value transformation without gating.
                f = self.fnorm(
                    f + self.value(qi)
                )

        return self.readout(f).squeeze(-1), f
