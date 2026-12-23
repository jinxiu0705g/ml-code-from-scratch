"""Attention from scratch. All masks use True for positions we may attend to."""
from math import sqrt

import torch
from torch import nn


def sdpa(q, k, v, mask=None):
    """[B,H,L,D] queries, [B,H,S,D] keys. L and S may differ."""
    logits = q @ k.transpose(-2, -1) / sqrt(q.size(-1))
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("expected a boolean keep mask")
        logits = logits.masked_fill(~mask, -torch.inf)
        # An all-masked row has no probability mass. Avoid softmax(-inf, ...).
        logits = logits.masked_fill(~mask.any(-1, keepdim=True), 0.)
    weights = logits.softmax(-1)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0.)
    return weights @ v


def tiled_attention(q, k, v, mask=None, tile=32):
    """Exact dense attention via running softmax. No fused backward kernel."""
    if not isinstance(tile, int) or tile <= 0:
        raise ValueError("tile must be a positive integer")
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or k.shape[:-1] != v.shape[:-1]
            or q.shape[:2] != k.shape[:2] or q.size(-1) != k.size(-1)
            or not q.size(2) or not k.size(2) or not q.size(3)):
        raise ValueError("expected compatible nonempty [batch, heads, sequence, width] tensors")
    if not q.is_floating_point() or q.dtype != k.dtype or k.dtype != v.dtype:
        raise TypeError("expected one floating-point dtype")
    b, h, length, width = q.shape
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("expected a boolean keep mask")
        mask = mask.expand(b, h, length, k.size(2))
    dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    out = []
    for i in range(0, length, tile):
        qi = q[:, :, i:i+tile].to(dtype)
        maximum = qi.new_full((*qi.shape[:-1], 1), -torch.inf)
        mass = torch.zeros_like(maximum)
        values = qi.new_zeros((*qi.shape[:-1], v.size(-1)))
        for j in range(0, k.size(2), tile):
            keys = k[:, :, j:j+tile].to(dtype)
            scores = (qi @ keys.transpose(-1, -2)) / sqrt(width)
            if mask is not None:
                scores = scores.masked_fill(~mask[:, :, i:i+tile, j:j+tile], -torch.inf)
            updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            # Safe shift while all keys seen so far are masked.
            shift = torch.where(torch.isneginf(updated), 0., updated)
            scale = (maximum - shift).exp()
            weights = (scores - shift).exp()
            mass = mass * scale + weights.sum(-1, keepdim=True)
            values = values * scale + weights @ v[:, :, j:j+tile].to(dtype)
            maximum = updated
        # A nonempty row contains exp(max - max) = 1. Empty rows return zero.
        out.append(values / mass.clamp_min(1))
    return torch.cat(out, dim=2).to(q.dtype)


def split_heads(x, heads):
    b, t, d = x.shape
    return x.reshape(b, t, heads, d // heads).transpose(1, 2)


def merge_heads(x):
    return x.transpose(1, 2).contiguous().flatten(2)


def causal_mask(length, past, device=None):
    """Including a cached prefix shifts the causal diagonal by past."""
    q_pos = torch.arange(past, past + length, device=device)
    k_pos = torch.arange(past + length, device=device)
    return k_pos[None, :] <= q_pos[:, None]


class MultiHeadAttention(nn.Module):
    """Set kv_heads = heads for MHA, 1 for MQA, or a divisor for GQA."""

    def __init__(self, dim, heads, kv_heads=None):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if min(dim, heads, kv_heads) <= 0 or dim % heads or heads % kv_heads:
            raise ValueError("require dim % heads == heads % kv_heads == 0")
        self.heads, self.kv_heads = heads, kv_heads
        width = kv_heads * (dim // heads)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, width, bias=False)
        self.v = nn.Linear(dim, width, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def project(self, x, context):
        q = split_heads(self.q(x), self.heads)
        k = split_heads(self.k(context), self.kv_heads)
        v = split_heads(self.v(context), self.kv_heads)
        return q, k, v

    def attend(self, q, k, v, mask):
        # Keep the cache compact. Materialize repeated heads only for this demo.
        repeats = self.heads // self.kv_heads
        if repeats > 1:
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        return self.out(merge_heads(sdpa(q, k, v, mask)))

    def forward(self, x, context=None, mask=None):
        """Self attention by default. Pass an encoder sequence for cross attention."""
        q, k, v = self.project(x, x if context is None else context)
        return self.attend(q, k, v, mask)

    def decode(self, x, cache=None):
        """Causal prefill or chunk decoding. A new request starts with cache=None."""
        q, k, v = self.project(x, x)
        past = 0
        if cache is not None:
            old_k, old_v = cache
            past = old_k.size(-2)
            k = torch.cat((old_k, k), dim=-2)
            v = torch.cat((old_v, v), dim=-2)
        mask = causal_mask(x.size(1), past, x.device)
        return self.attend(q, k, v, mask), (k, v)


def rope(x, offset=0, base=10000.):
    """Rotate adjacent pairs on [B,H,T,D]. Each pair uses its own frequency."""
    d = x.size(-1)
    if d % 2 or d == 0:
        raise ValueError("rotary dimension must be positive and even")
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = (torch.arange(x.size(-2), device=x.device) + offset)[:, None] * inv
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class LatentAttention(nn.Module):
    """Educational MLA with a shared rotary key. No weight absorption or fused ops."""

    def __init__(self, dim, heads, q_rank, kv_rank, rotary_dim):
        super().__init__()
        if min(dim, heads, q_rank, kv_rank, rotary_dim) <= 0 or dim % heads or rotary_dim % 2:
            raise ValueError("invalid head or latent dimensions")
        self.heads = heads
        self.down_q = nn.Linear(dim, q_rank, bias=False)
        self.up_q = nn.Linear(q_rank, dim, bias=False)
        self.q_pos = nn.Linear(q_rank, heads * rotary_dim, bias=False)
        self.down_kv = nn.Linear(dim, kv_rank, bias=False)
        self.up_kv = nn.Linear(kv_rank, 2 * dim, bias=False)
        self.k_pos = nn.Linear(dim, rotary_dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache=None):
        # The latent alone cannot reconstruct the independently projected rotary key.
        past = 0 if cache is None else cache[0].size(1)
        zq = self.down_q(x)
        q_content = split_heads(self.up_q(zq), self.heads)
        q_rot = rope(split_heads(self.q_pos(zq), self.heads), past)
        z = self.down_kv(x)
        k_rot = rope(self.k_pos(x).unsqueeze(1), past)
        if cache is not None:
            z = torch.cat([cache[0], z], 1)
            k_rot = torch.cat([cache[1], k_rot], 2)
        k, v = self.up_kv(z).chunk(2, dim=-1)
        q = torch.cat([q_content, q_rot], -1)
        k = torch.cat([split_heads(k, self.heads), k_rot.expand(-1, self.heads, -1, -1)], -1)
        mask = causal_mask(x.size(1), past, x.device)
        y = sdpa(q, k, split_heads(v, self.heads), mask)
        return self.out(merge_heads(y)), (z, k_rot)


class TransformerBlock(nn.Module):
    """Pre-norm block with distinct norms for attention and feed-forward branches."""

    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.attention = MultiHeadAttention(dim, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, mask=None):
        x = x + self.attention(self.norm1(x), mask=mask)
        return x + self.ffn(self.norm2(x))
