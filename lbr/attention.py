"""Attention operators of the decoder.

`DifferentialLinearAttention` (DLA) is the operator used by every reported model.
For each head, the first half of the query/key channels forms a global linear-
attention context that excludes the token itself, and the second half forms a
self (diagonal) branch. The two are combined as

    out = RMSNorm(context - lambda * self) * (1 - lambda)

with lambda fixed at 0.5 unless stated otherwise. The other classes are the
controls reported in the decoder tables and ablations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class DifferentialLinearAttention(nn.Module):
    """Differential linear attention (DLA).

    Args:
        lambda_mode: "fixed" (constant `lambda_value`, default 0.5), "dynamic"
            (per-token, per-head sigmoid gate predicted by a two-layer MLP) or
            "zero".
        variant: "default", or one of the mechanism controls
            "include_self" (context branch keeps the diagonal term),
            "self_v" (self branch returns v directly),
            "full_qk" (context uses all query/key channels and the self branch returns v),
            "no_head_norm" (drop the per-head RMSNorm, keep the (1 - lambda) scaling),
            "zero_self" (nothing is subtracted: the self branch is replaced by zeros).
        keep_lambda_mlp: keep the (unused) gate MLP registered when lambda is not
            dynamic. Its output never reaches the result; it only matters for
            loading checkpoints that contain it (see lbr/model.py).
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0,
                 lambda_mode="fixed", lambda_value=0.5, variant="default", keep_lambda_mlp=False):
        super().__init__()
        assert lambda_mode in ("fixed", "dynamic", "zero"), lambda_mode
        assert variant in ("default", "include_self", "self_v", "full_qk", "no_head_norm", "zero_self"), variant
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.lambda_mode = lambda_mode
        self.lambda_value = float(lambda_value)
        self.variant = variant

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # The gate MLP is always constructed so that parameter initialization
        # consumes the random number stream identically in every configuration.
        lambda_mlp = nn.Sequential(nn.Linear(dim, dim // 2), nn.SiLU(), nn.Linear(dim // 2, num_heads))
        if lambda_mode == "dynamic" or keep_lambda_mlp:
            self.lambda_proj = lambda_mlp
            self.unregistered_lambda_mlp = None
        else:
            self.lambda_proj = None
            self.unregistered_lambda_mlp = [lambda_mlp]   # plain list: not a submodule
        self.attn_drop = nn.Dropout(attn_drop)
        self.head_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _lambda(self, x):
        B, N, _ = x.shape
        if self.lambda_mode == "dynamic":
            lam = torch.sigmoid(self.lambda_proj(x))
        elif self.lambda_proj is not None:
            # Gate MLP kept registered (Real-IAD runs): it was evaluated and its output
            # discarded, so it is evaluated here too; this affects compute only.
            self.lambda_proj(x)
            lam = x.new_zeros(B, N, self.num_heads) if self.lambda_mode == "zero" else \
                x.new_full((B, N, self.num_heads), self.lambda_value)
        elif self.lambda_mode == "zero":
            lam = x.new_zeros(B, N, self.num_heads)
        else:
            lam = x.new_full((B, N, self.num_heads), self.lambda_value)
        return lam.transpose(1, 2).unsqueeze(-1)            # [B, H, N, 1]

    def forward(self, x):
        if self.variant == "default":
            return self._forward_default(x)
        return self._forward_variant(x)

    def _forward_default(self, x):
        # Written out term by term: the order of operations is part of what makes
        # retraining with a fixed seed reproduce the reported runs bit for bit.
        B, N, C = x.shape
        lam = self._lambda(x)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        d = self.head_dim // 2
        q1, q2 = F.elu(q[..., :d]) + 1.0, F.elu(q[..., d:]) + 1.0
        k1, k2 = F.elu(k[..., :d]) + 1.0, F.elu(k[..., d:]) + 1.0

        # Global context branch: linear attention over all tokens minus the token itself.
        kv1 = torch.einsum("...sd,...se->...de", k1, v)
        num1 = torch.einsum("...de,...sd->...se", kv1, q1)
        den1 = torch.einsum("...sd,...d->...s", q1, k1.sum(dim=-2))
        diag_num1 = (q1 * k1).sum(dim=-1, keepdim=True) * v
        diag_den1 = (q1 * k1).sum(dim=-1)
        x1 = (num1 - diag_num1) * (1.0 / (den1 - diag_den1 + 1e-6)).unsqueeze(-1)

        # Self branch: the diagonal term only.
        diag_num2 = (q2 * k2).sum(dim=-1, keepdim=True) * v
        diag_den2 = (q2 * k2).sum(dim=-1, keepdim=True)
        x2 = diag_num2 / (diag_den2 + 1e-6)

        out = self.head_norm(x1 - lam * x2) * (1.0 - lam)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out)), None

    def _forward_variant(self, x):
        B, N, C = x.shape
        lam = self._lambda(x)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        d = self.head_dim if self.variant == "full_qk" else self.head_dim // 2
        q1 = F.elu(q[..., :d]) + 1.0
        k1 = F.elu(k[..., :d]) + 1.0
        q2 = F.elu(q[..., d:]) + 1.0
        k2 = F.elu(k[..., d:]) + 1.0

        # Global context branch: linear attention over all tokens.
        kv1 = torch.einsum("...sd,...se->...de", k1, v)
        num1 = torch.einsum("...de,...sd->...se", kv1, q1)
        den1 = torch.einsum("...sd,...d->...s", q1, k1.sum(dim=-2))
        if self.variant == "include_self":
            x1 = num1 * (1.0 / (den1 + 1e-6)).unsqueeze(-1)
        else:                                                # remove the diagonal (the token itself)
            s1 = (q1 * k1).sum(dim=-1)
            x1 = (num1 - s1.unsqueeze(-1) * v) * (1.0 / (den1 - s1 + 1e-6)).unsqueeze(-1)

        # Self branch: the diagonal term only.
        if self.variant == "zero_self":
            x2 = torch.zeros_like(v)
        elif self.variant in ("self_v", "full_qk"):
            x2 = v
        else:
            s2 = (q2 * k2).sum(dim=-1, keepdim=True)
            x2 = s2 * v / (s2 + 1e-6)

        diff = x1 - lam * x2
        out = diff if self.variant == "no_head_norm" else self.head_norm(diff)
        out = (out * (1.0 - lam)).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out)), None


class LinearAttention(nn.Module):
    """Linear attention of Dinomaly (elu + 1 kernel, includes the token itself)."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0,
                 head_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.head_norm = RMSNorm(self.head_dim) if head_norm else None
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.einsum("...sd,...se->...de", k, v)
        z = 1.0 / torch.einsum("...sd,...d->...s", q, k.sum(dim=-2))
        x = torch.einsum("...de,...sd,...s->...se", kv, q, z)
        if self.head_norm is not None:
            x = self.head_norm(x)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x)), None
