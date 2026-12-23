"""Small PyTorch interview problems. The last axis holds classes or features."""

import torch


def _work(x):
    if not x.is_floating_point() or x.ndim == 0 or not x.size(-1):
        raise ValueError("expected a floating tensor with a nonempty last axis")
    # Keep reductions in float32 for half-precision inputs.
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _shift(x, dim):
    x = _work(x)
    maximum = x.amax(dim=dim, keepdim=True)
    if not torch.isfinite(maximum).all():
        raise ValueError("each slice needs a finite maximum")
    return x - maximum


def softmax(x, dim=-1):
    """沿 dim 归一化。减去最大值再取指数，允许部分位置为 -inf。"""
    numer = _shift(x, dim).exp()
    return numer / numer.sum(dim=dim, keepdim=True)


def softmax_backward(y, upstream, dim=-1):
    """已知 y = softmax(x) 和 dL/dy，求 dL/dx。禁止显式构造雅可比矩阵。"""
    if y.shape != upstream.shape:
        raise ValueError("probabilities and incoming gradient must have matching shapes")
    y, upstream = _work(y), _work(upstream)
    dot = (y * upstream).sum(dim=dim, keepdim=True)
    return y * (upstream - dot)


def log_softmax(x, dim=-1):
    """稳定计算 log 概率。即使 exp(-1000) 下溢也要给出有限的 log 概率。"""
    shifted = _shift(x, dim)
    log_z = shifted.exp().sum(dim=dim, keepdim=True).log()
    return shifted - log_z


def cross_entropy(logits, target, ignore_index=-100):
    """输入 [..., C] 和整数标签 [...]。只平均有效位置，全部忽略时抛出 ValueError。"""
    if logits.shape[:-1] != target.shape or target.dtype != torch.long:
        raise ValueError("expected one int64 label per class vector")
    valid = target != ignore_index
    labels = target[valid]
    if not labels.numel() or (labels < 0).any() or (labels >= logits.size(-1)).any():
        raise ValueError("no valid targets or class index out of bounds")
    logp = log_softmax(logits[valid])
    return -logp.gather(-1, labels.unsqueeze(-1)).mean()


def kl(p, q):
    """计算每行 KL(P || Q)，输入为概率，按最后一维求和。正确处理概率为 0 的项。"""
    if p.shape != q.shape:
        raise ValueError("distribution shapes must match")
    p, q = _work(p), _work(q)
    for x in (p, q):
        mass = x.sum(-1)
        if (x < 0).any() or not torch.allclose(mass, torch.ones_like(mass), atol=1e-6):
            raise ValueError("expected normalized, nonnegative probabilities")
    # Outside P's support the summand is zero. Inside, q=0 correctly yields +inf.
    zero = p == 0
    log_p = p.masked_fill(zero, 1).log()
    log_q = q.masked_fill(zero, 1).log()
    return (p * (log_p - log_q)).sum(-1)


def kl_logits(p_logits, q_logits):
    """输入两个同形的有限 logits，逐行求 KL(P || Q)，避免先将 Q 转成概率。"""
    if p_logits.shape != q_logits.shape:
        raise ValueError("logit shapes must match")
    if not (torch.isfinite(p_logits).all() and torch.isfinite(q_logits).all()):
        raise ValueError("expected finite logits")
    log_p, log_q = log_softmax(p_logits), log_softmax(q_logits)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def layer_norm(x, weight, bias, eps=1e-5):
    """对最后一维做 LayerNorm，使用总体方差和逐特征仿射参数。"""
    x = _work(x)
    if weight.shape != x.shape[-1:] or bias.shape != weight.shape or eps <= 0:
        raise ValueError("expected per-feature weight, bias and positive epsilon")
    centered = x - x.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    return centered * torch.rsqrt(variance + eps) * weight + bias


def rms_norm(x, weight, eps=1e-6):
    """对最后一维做 RMSNorm，只用均方根缩放和逐特征权重。"""
    x = _work(x)
    if weight.shape != x.shape[-1:] or eps <= 0:
        raise ValueError("expected per-feature weight and positive epsilon")
    mean_square = x.square().mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps) * weight
