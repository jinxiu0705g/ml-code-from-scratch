"""Streaming top-k and token sampling. No torch.topk or heapq needed."""

from math import isfinite

import torch


def topk(values, k):
    """手写小根堆，单遍读取可迭代对象。保留重复值，降序返回最大的 k 个数。"""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if not k:
        return []
    heap = []

    def sift_down(i):
        while 2 * i + 1 < len(heap):
            child = 2 * i + 1
            if child + 1 < len(heap) and heap[child + 1] < heap[child]:
                child += 1
            if heap[i] <= heap[child]:
                break
            heap[i], heap[child] = heap[child], heap[i]
            i = child

    for value in values:
        if len(heap) < k:
            heap.append(value)
            if len(heap) == k:
                for i in reversed(range(k // 2)):
                    sift_down(i)
        elif value > heap[0]:
            heap[0] = value
            sift_down(0)

    if len(heap) < k:
        raise ValueError("k exceeds the number of inputs")
    result = []
    while heap:
        result.append(heap[0])
        last = heap.pop()
        if heap:
            heap[0] = last
            sift_down(0)
    return result[::-1]


def _validate(logits):
    if not logits.is_floating_point() or not logits.ndim or not logits.size(-1):
        raise ValueError("expected nonempty floating-point vocabulary")
    if not torch.isfinite(logits.amax(-1)).all():
        raise ValueError("each row needs a finite maximum")


def top_k_filter(logits, k):
    """保留每行前 k 名的原始 logits，其他设为 -inf。同分时优先保留较小的 token ID。"""
    _validate(logits)
    if type(k) is not int or not 1 <= k <= logits.size(-1):
        raise ValueError("expected 1 <= k <= vocabulary size")
    # A score threshold alone may retain more than k indices at a tie.
    order = logits.argsort(dim=-1, descending=True, stable=True)
    indices = order[..., :k]
    out = torch.full_like(logits, -torch.inf)
    return out.scatter(-1, indices, logits.gather(-1, indices))


def top_p_filter(logits, p):
    """保留按概率降序、累计概率达到 p 的最短前缀，再还原 token 顺序。"""
    _validate(logits)
    if not 0 < p <= 1:
        raise ValueError("expected 0 < p <= 1")
    if p == 1:
        return logits.clone()
    scores, ids = logits.sort(dim=-1, descending=True, stable=True)
    dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
    cumulative = scores.softmax(-1, dtype=dtype).cumsum(-1)
    # Remove a token only if the preceding tokens already reach the target.
    remove = torch.zeros_like(scores, dtype=torch.bool)
    remove[..., 1:] = cumulative[..., :-1] >= p
    kept = scores.masked_fill(remove, -torch.inf)
    return torch.empty_like(scores).scatter(-1, ids, kept)


def sample(logits, temperature=1., k=None, p=1., generator=None):
    """每行抽一个 token。依次应用温度、可选 Top-k、Top-p、归一化和采样。"""
    _validate(logits)
    if not isfinite(temperature) or temperature < 0 or not 0 < p <= 1:
        raise ValueError("invalid temperature or probability")
    if k is not None and (type(k) is not int or not 1 <= k <= logits.size(-1)):
        raise ValueError("invalid k")
    if temperature == 0:
        return logits.argmax(-1)
    scores = logits if logits.dtype == torch.float64 else logits.float()
    scores = (scores - scores.amax(-1, keepdim=True)) / temperature
    if k is not None:
        scores = top_k_filter(scores, k)
    scores = top_p_filter(scores, p)
    probs = scores.softmax(-1).reshape(-1, scores.size(-1))
    token = torch.multinomial(probs, 1, generator=generator)
    return token.reshape(logits.shape[:-1])
