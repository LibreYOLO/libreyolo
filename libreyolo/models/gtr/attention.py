"""Portable GTR gated linear attention, with optional FLA CUDA acceleration.

Projection layout follows GTR revision 782e737efe2e6437ac537fbdcee089673d3376c1
(MIT). The PyTorch recurrence implements its state update directly. See NOTICE.
"""

from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

_PREFER_PARALLEL_GLA: ContextVar[bool] = ContextVar(
    "_PREFER_PARALLEL_GLA", default=False
)


def _recurrent_gla(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    dtype = q.dtype
    q, k, v, g = q.float(), k.float(), v.float(), g.float()
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    outputs = torch.jit.annotate(list[torch.Tensor], [])
    scale = q.shape[-1] ** -0.5
    for index in range(q.shape[1]):
        state = state * g[:, index].exp().unsqueeze(-1)
        state = state + k[:, index].unsqueeze(-1) * v[:, index].unsqueeze(-2)
        outputs.append(((q[:, index] * scale).unsqueeze(-1) * state).sum(-2))
    return torch.stack(outputs, dim=1).to(dtype)


def _chunk_parallel_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Loop-free pure-4D chunk-wise GLA + Hillis-Steele associative scan.

    Mathematically identical to :func:`_recurrent_gla` (inclusive key-gated
    recurrence with ``g <= 0``), using only static rank-<=4 ops and strictly
    non-positive exponents (``exp(x <= 0) in (0, 1]``) so FP16 backends such
    as Qualcomm Hexagon HTP never overflow or emit ONNX ``Loop`` /
    ``SequenceEmpty`` ops.
    """
    dtype = q.dtype
    b, t, h, dk = (int(d) for d in q.shape)
    dv = int(v.shape[-1])
    c = min(chunk_size, t)
    pad = (-t) % c
    padded_t = t + pad
    n_chunks = padded_t // c
    bh = b * h
    m = bh * n_chunks
    scale = dk**-0.5

    q_bh = q.float().transpose(1, 2).reshape(bh, t, dk)
    k_bh = k.float().transpose(1, 2).reshape(bh, t, dk)
    v_bh = v.float().transpose(1, 2).reshape(bh, t, dv)
    g_bh = g.float().transpose(1, 2).reshape(bh, t, dk)

    if pad > 0:
        q_bh = F.pad(q_bh, (0, 0, 0, pad))
        k_bh = F.pad(k_bh, (0, 0, 0, pad))
        v_bh = F.pad(v_bh, (0, 0, 0, pad))
        g_bh = F.pad(g_bh, (0, 0, 0, pad))

    q_c = q_bh.reshape(m, c, dk)
    k_c = k_bh.reshape(m, c, dk)
    v_c = v_bh.reshape(m, c, dv)
    g_c = g_bh.reshape(m, c, dk)

    # Stage 1: Intra-chunk inclusive cumulative decay & causal attention.
    tril = torch.tril(torch.ones((c, c), device=q.device, dtype=torch.float32))
    g_cum = torch.matmul(tril, g_c)  # [M, C, Dk]

    # Exact pairwise decay exp(G_i - G_j) with G_i - G_j <= 0 for j <= i.
    # Clamping <= 0 before exp() prevents upper-triangle Inf * 0 = NaN.
    decay = torch.exp((g_cum.unsqueeze(2) - g_cum.unsqueeze(1)).clamp(max=0.0))
    ones_dk = torch.ones((dk, 1), device=q.device, dtype=torch.float32)
    attn_prod = (q_c * scale).unsqueeze(2) * k_c.unsqueeze(1) * decay  # [M, C, C, Dk]
    attn = torch.matmul(attn_prod, ones_dk).squeeze(-1) * tril  # [M, C, C]
    o_intra = torch.matmul(attn, v_c)  # [M, C, Dv]

    if n_chunks == 1:
        out = o_intra.reshape(b, h, padded_t, dv)
        if pad > 0:
            out = out[:, :, :t, :]
        return out.transpose(1, 2).contiguous().to(dtype)

    # Stage 2: Chunk summaries + Hillis-Steele associative parallel prefix scan.
    g_end = g_cum[:, -1:, :]  # [M, 1, Dk]
    k_decayed = k_c * torch.exp((g_end - g_cum).clamp(max=0.0))  # [M, C, Dk]
    chunk_kv = torch.matmul(k_decayed.transpose(-1, -2), v_c).reshape(
        bh, n_chunks, dk, dv
    )
    chunk_decay = torch.exp(g_end.clamp(max=0.0)).reshape(bh, n_chunks, dk, 1)

    p_a = chunk_decay
    p_b = chunk_kv
    step = 1
    while step < n_chunks:
        p_b = torch.cat(
            [p_b[:, :step], p_a[:, step:] * p_b[:, :-step] + p_b[:, step:]],
            dim=1,
        )
        if step * 2 < n_chunks:
            p_a = torch.cat(
                [p_a[:, :step], p_a[:, step:] * p_a[:, :-step]],
                dim=1,
            )
        step *= 2

    zero_state = torch.zeros((bh, 1, dk, dv), device=q.device, dtype=torch.float32)
    s_prev = torch.cat([zero_state, p_b[:, :-1]], dim=1).reshape(m, dk, dv)

    # Stage 3: Inter-chunk state readout.
    q_decayed = (q_c * scale) * torch.exp(g_cum.clamp(max=0.0))  # [M, C, Dk]
    o_inter = torch.matmul(q_decayed, s_prev)  # [M, C, Dv]

    out = (o_intra + o_inter).reshape(b, h, padded_t, dv)
    if pad > 0:
        out = out[:, :, :t, :]
    return out.transpose(1, 2).contiguous().to(dtype)


_scripted_recurrent_gla = None


def recurrent_gla(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Inclusive key-gated recurrence on tensors shaped [B, T, H, D].

    Scripted on first use, not at import: scripting warns on recent torch, and
    importing LibreYOLO must not warn for commands that never run GTR.
    """
    if _PREFER_PARALLEL_GLA.get() and torch.onnx.is_in_onnx_export():
        return _chunk_parallel_gla(q, k, v, g)
    global _scripted_recurrent_gla
    if _scripted_recurrent_gla is None:
        _scripted_recurrent_gla = (
            torch.jit.script(_recurrent_gla)
            if hasattr(torch.jit, "script")
            else _recurrent_gla
        )
    return _scripted_recurrent_gla(q, k, v, g)


class RMSNormGated(nn.Module):
    """FP32 RMS normalization and SiLU output gate, with upstream weight keys."""

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x, gate):
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class GatedLinearAttention(nn.Module):
    """The attention configuration used by all four published GTR detectors."""

    def __init__(
        self,
        hidden_size,
        num_heads,
        expand_k=0.5,
        expand_v=1.0,
        gate_logit_normalizer=16,
        gate_low_rank_dim=16,
        norm_eps=1e-5,
        use_short_conv=False,
        qk_norm=False,
        use_output_gate=True,
        gate_fn="swish",
        **kwargs,
    ):
        super().__init__()
        if use_short_conv or qk_norm or not use_output_gate or gate_fn != "swish":
            raise ValueError(
                "GTR supports the published gated attention configuration only"
            )
        self.num_heads = num_heads
        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.gate_logit_normalizer = gate_logit_normalizer
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.gk_proj = nn.Sequential(
            nn.Linear(hidden_size, gate_low_rank_dim, bias=False),
            nn.Linear(gate_low_rank_dim, self.key_dim),
        )
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
        self.g_norm_swish_gate = RMSNormGated(self.value_dim // num_heads, norm_eps)

    def forward(self, x):
        shape = (*x.shape[:-1], self.num_heads, -1)
        q, k, v = (
            projection(x).reshape(shape)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )
        logits = self.gk_proj(x).reshape(shape)
        if torch.onnx.is_in_onnx_export():
            # The legacy exporter lowers logsigmoid to log(sigmoid(x)),
            # which becomes -inf for the large negative gates in real weights.
            g = logits.clamp(max=0) - torch.log1p(torch.exp(-logits.abs()))
        else:
            g = F.logsigmoid(logits)
        g = g / self.gate_logit_normalizer
        if (
            x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and not torch.jit.is_tracing()
        ):
            try:
                from fla.ops.gla import chunk_gla
            except ImportError:
                output = recurrent_gla(q, k, v, g)
            else:
                output, _ = chunk_gla(q=q, k=k, v=v, g=g, output_final_state=False)
        else:
            output = recurrent_gla(q, k, v, g)
        output = self.g_norm_swish_gate(output, self.g_proj(x).reshape(shape))
        return self.o_proj(output.flatten(-2)), None, None
