"""Small differentiable objectives for hand-written PyTorch practice."""
import torch
from torch.nn import functional as F


def masked_mean(x, mask):
    if mask.shape != x.shape or mask.dtype != torch.bool or not mask.any(-1).all():
        raise ValueError("expected a boolean mask with at least one token per response")
    return x.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)


def dpo(chosen, rejected, ref_chosen, ref_rejected, beta=.1):
    """Inputs are sequence log probability sums, one per response."""
    win = chosen - ref_chosen.detach()
    lose = rejected - ref_rejected.detach()
    return -F.logsigmoid(beta * (win - lose)).mean()


@torch.no_grad()
def gae(rewards, values, terminal, gamma=.99, lam=.95):
    """[B,T] rewards and episode ends. values includes one bootstrap column."""
    b, t = rewards.shape
    if values.shape != (b, t + 1) or terminal.shape != rewards.shape or terminal.dtype != torch.bool:
        raise ValueError("check bootstrap column and terminal mask")
    running = torch.zeros_like(values[:, 0])
    adv = torch.zeros_like(values[:, :-1])
    for i in reversed(range(t)):
        live = ~terminal[:, i]
        delta = rewards[:, i] + gamma * live * values[:, i + 1] - values[:, i]
        running = delta + gamma * lam * live * running
        adv[:, i] = running
    return adv, adv + values[:, :-1]


def surrogate(ratio, adv, low, high):
    """Minimize the negative clipped objective. Negative advantages flip the active bound."""
    if not (0 <= low < 1 and 0 <= high < 1):
        raise ValueError("invalid clip widths")
    adv = adv.detach()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - low, 1 + high) * adv)


def log_ratio(new, old, mask):
    if new.shape != old.shape or new.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("log probabilities and mask must have matching shapes")
    return new.masked_fill(~mask, 0) - old.detach().masked_fill(~mask, 0)


def ppo(new, old, adv, mask, clip=.2):
    """Policy loss, all inputs [B,T]. Only valid actions count."""
    if adv.shape != new.shape:
        raise ValueError("expected per-action advantages")
    ratio = log_ratio(new, old, mask).exp()
    losses = surrogate(ratio, adv.masked_fill(~mask, 0), clip, clip)
    return masked_mean(losses, mask).mean()


def value_loss(values, returns, mask):
    error = values.masked_fill(~mask, 0) - returns.detach().masked_fill(~mask, 0)
    return masked_mean(error.square(), mask).mean()


def group_advantage(rewards):
    """Normalize across responses to the same prompt, never across prompts."""
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("expected [B,G], G >= 2")
    r = rewards.detach().float()
    std = r.std(dim=1, unbiased=False, keepdim=True)
    return (r - r.mean(dim=1, keepdim=True)) / std.clamp_min(1e-8)


def grouped_inputs(new, old, rewards, mask):
    if new.ndim != 3 or new.shape[:2] != rewards.shape:
        raise ValueError("expected [B,G,T] log probabilities and [B,G] rewards")
    delta = log_ratio(new, old, mask)
    if not mask.any(-1).all():
        raise ValueError("empty response")
    return delta, group_advantage(rewards)


def grpo(new, old, ref, rewards, mask, beta=.04, clip=.2):
    """Token ratios, sampled KL penalty, then equal weight per response."""
    delta, adv = grouped_inputs(new, old, rewards, mask)
    policy = surrogate(delta.exp(), adv.unsqueeze(-1), clip, clip)
    d = -log_ratio(new, ref, mask)
    kl = torch.expm1(d) - d
    return masked_mean(policy + beta * kl, mask).mean()


def dapo(new, old, rewards, mask, low=.2, high=.28):
    """DAPO-style Clip-Higher and token-level aggregation only."""
    delta, adv = grouped_inputs(new, old, rewards, mask)
    policy = surrogate(delta.exp(), adv.unsqueeze(-1), low, high)
    return policy.masked_fill(~mask, 0).sum() / mask.sum()


def gspo(new, old, rewards, mask, low=.0003, high=.0004):
    """One ratio per sequence. Average log ratios BEFORE taking the exponential."""
    delta, adv = grouped_inputs(new, old, rewards, mask)
    ratio = masked_mean(delta, mask).exp()
    return surrogate(ratio, adv, low, high).mean()
