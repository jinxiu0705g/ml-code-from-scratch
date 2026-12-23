import unittest

import torch
from torch.nn import functional as F

from attention import (LatentAttention, MultiHeadAttention, TransformerBlock, causal_mask,
                       merge_heads, rope, sdpa, split_heads, tiled_attention)

torch.set_num_threads(1)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.x = torch.randn(2, 7, 16)

    def test_tiled_cross_attention_outputs_and_gradients(self):
        q, k, v = [torch.randn(*s, dtype=torch.double, requires_grad=True)
                   for s in [(2, 2, 7, 4), (2, 2, 11, 4), (2, 2, 11, 3)]]
        keep = torch.rand(2, 1, 7, 11) > .3
        keep[:, :, 1] = False
        keep[:, :, 2, :7] = False
        expected = sdpa(q, k, v, keep)
        upstream = torch.randn_like(expected)
        grads = torch.autograd.grad(expected, (q, k, v), upstream)
        for size in (1, 4, 32):
            result = tiled_attention(q, k, v, keep, tile=size)
            torch.testing.assert_close(result, expected)
            for x, y in zip(torch.autograd.grad(result, (q, k, v), upstream), grads):
                torch.testing.assert_close(x, y)

    def test_tiled_stability_and_low_precision(self):
        x = torch.tensor([[[[600., 100.], [-600., -100.], [2., 3.]]]])
        v = torch.arange(3.).view(1, 1, 3, 1)
        keep = torch.ones(3, 3, dtype=torch.bool).tril()
        actual = tiled_attention(x.half(), x.half(), v.half(), keep, tile=2)
        torch.testing.assert_close(actual.float(), sdpa(x, x, v, keep), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(tiled_attention(x,x,v,tile=1), sdpa(x,x,v))

    def test_tiled_invalid_inputs(self):
        x = self.x[:, None]
        with self.assertRaises(ValueError):
            tiled_attention(x, x, x, tile=0)
        with self.assertRaises(TypeError):
            tiled_attention(x, x, x, torch.ones(7,7))
        with self.assertRaises(ValueError):
            tiled_attention(x, x[:, :, :0], x[:, :, :0])

    def test_split_merge(self):
        y = split_heads(self.x, 4)
        self.assertEqual(y.shape, (2, 4, 7, 4))
        torch.testing.assert_close(merge_heads(y), self.x)

    def test_reference_attention_and_grad(self):
        x = self.x.clone().requires_grad_()
        q = split_heads(x, 4)
        y = sdpa(q, q, q, causal_mask(7, 0))
        ref = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0],
                                   torch.autograd.grad(ref.sum(), x)[0])

    def test_cross_attention(self):
        m = MultiHeadAttention(16, 4)
        context = self.x[:, :3]
        q, k, v = m.project(self.x, context)
        expected = m.out(merge_heads(F.scaled_dot_product_attention(q, k, v)))
        torch.testing.assert_close(m(self.x, context), expected)

    def test_full_mask_is_zero_with_finite_grad(self):
        x = self.x.clone().requires_grad_()
        mask = torch.zeros(7, 7, dtype=torch.bool)
        out = MultiHeadAttention(16, 4)(x, mask=mask)
        self.assertEqual(out.abs().sum().item(), 0.)
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_grouped_query_matches_separate_heads(self):
        for h in (1, 2, 4):
            m = MultiHeadAttention(16, 4, h)
            q, k, v = m.project(self.x, self.x)
            heads = []
            for i in range(4):
                j = i // (4 // h)
                heads.append(F.scaled_dot_product_attention(q[:, i], k[:, j], v[:, j]))
            torch.testing.assert_close(m(self.x), m.out(torch.cat(heads, -1)))

    def test_decode_cache(self):
        for h in (1, 2, 4):
            m = MultiHeadAttention(16, 4, h)
            full = m(self.x, mask=causal_mask(7, 0))
            cache, parts = None, []
            for chunk in self.x.split([3, 1, 3], dim=1):
                y, cache = m.decode(chunk, cache)
                parts.append(y)
            self.assertEqual(cache[0].shape, (2, h, 7, 4))
            torch.testing.assert_close(torch.cat(parts, 1), full)
            torch.testing.assert_close(m.decode(self.x)[0], full)

    def test_rope_offset_and_norm(self):
        q = split_heads(self.x, 4)
        torch.testing.assert_close(rope(q).norm(dim=-1), q.norm(dim=-1))
        torch.testing.assert_close(rope(q[:, :, 2:], 2), rope(q)[:, :, 2:])
        torch.testing.assert_close(rope(q)[:, :, 0], q[:, :, 0])

    def test_latent_cache(self):
        m = LatentAttention(16, 4, 8, 6, 4)
        full, _ = m(self.x)
        _, cache = m(self.x[:, :4])
        self.assertEqual(cache[0].shape, (2, 4, 6))
        self.assertEqual(cache[1].shape, (2, 1, 4, 4))
        suffix, _ = m(self.x[:, 4:], cache)
        torch.testing.assert_close(suffix, full[:, 4:])

    def test_transformer_causality(self):
        block = TransformerBlock(16, 4, 32)
        future = self.x.clone()
        future[:, 4:] = torch.randn_like(future[:, 4:])
        torch.testing.assert_close(block(self.x, causal_mask(7, 0))[:, :4],
                                   block(future, causal_mask(7, 0))[:, :4])

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            MultiHeadAttention(16, 4, 3)
        with self.assertRaises(ValueError):
            rope(self.x[..., :3])
