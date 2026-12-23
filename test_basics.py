from math import log
import unittest

import torch
from torch.nn import functional as F

from basics import (cross_entropy, kl, kl_logits, layer_norm, log_softmax,
                    rms_norm, softmax, softmax_backward)

torch.set_num_threads(1)


class BasicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.x = torch.randn(2, 3, 5, dtype=torch.double, requires_grad=True)

    def check_value_and_grad(self, actual, reference, *args):
        torch.testing.assert_close(actual, reference)
        upstream = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, args, upstream)
        expected = torch.autograd.grad(reference, args, upstream)
        for got, want in zip(grads, expected):
            torch.testing.assert_close(got, want)

    def test_softmax_large_scores(self):
        x = torch.tensor([[10000., 10001., -torch.inf], [-10001., -10000., -torch.inf]])
        torch.testing.assert_close(softmax(x), x.softmax(-1))
        torch.testing.assert_close(softmax(x)[0], softmax(x)[1])

    def test_softmax_arbitrary_dim(self):
        self.check_value_and_grad(softmax(self.x, 1), self.x.softmax(1), self.x)

    def test_softmax_backward(self):
        y = self.x.softmax(1)
        g = torch.randn_like(y)
        dx = softmax_backward(y.detach(), g, 1)
        torch.testing.assert_close(dx, torch.autograd.grad(y, self.x, g)[0])
        torch.testing.assert_close(dx.sum(1), torch.zeros_like(dx.sum(1)))

    def test_log_softmax_underflow(self):
        x = torch.tensor([[0., -1000.]], dtype=torch.float16)
        torch.testing.assert_close(log_softmax(x), x.float().log_softmax(-1))

    def test_all_masked(self):
        for fn in (softmax, log_softmax):
            with self.assertRaises(ValueError):
                fn(torch.tensor([-torch.inf, -torch.inf]))

    def test_cross_entropy_ignores_padding(self):
        y = torch.tensor([[0, -100, 4], [1, 2, 3]])
        ref = F.cross_entropy(self.x.transpose(1, 2), y)
        self.check_value_and_grad(cross_entropy(self.x, y), ref, self.x)

    def test_cross_entropy_bad_labels(self):
        for label in (-100, 5, -1):
            with self.assertRaises(ValueError):
                cross_entropy(self.x, torch.full((2, 3), label))

    def test_kl_direction_and_support(self):
        p = torch.tensor([[1., 0., 0.], [.5, .5, 0.]])
        q = torch.tensor([[.5, .5, 0.], [.5, .5, 0.]])
        torch.testing.assert_close(kl(p, q), torch.tensor([log(2), 0.]))
        self.assertTrue(torch.isposinf(kl(q, p)[0]))

    def test_kl_invalid_probability(self):
        for p in (torch.tensor([.2, .3]), torch.tensor([-.2, 1.2])):
            with self.assertRaises(ValueError):
                kl(p, torch.tensor([.5, .5]))

    def test_kl_logits_both_gradients(self):
        q = torch.randn_like(self.x, requires_grad=True)
        ref = F.kl_div(q.log_softmax(-1), self.x.log_softmax(-1),
                       reduction="none", log_target=True).sum(-1)
        self.check_value_and_grad(kl_logits(self.x, q), ref, self.x, q)

    def test_kl_logits_large_gap(self):
        a = torch.tensor([[0., -1000.]])
        torch.testing.assert_close(kl_logits(a, a.flip(-1)), torch.tensor([1000.]))

    def test_layer_norm(self):
        w, b = [torch.randn(5, dtype=torch.double, requires_grad=True) for _ in range(2)]
        ref = F.layer_norm(self.x, (5,), w, b)
        self.check_value_and_grad(layer_norm(self.x, w, b), ref, self.x, w, b)

    def test_rms_norm_noncentered(self):
        w = torch.randn(5, dtype=torch.double, requires_grad=True)
        # Independent reference via L2 length, valid even before F.rms_norm.
        rms = (self.x.norm(dim=-1, keepdim=True).square() / 5 + 1e-6).sqrt()
        self.check_value_and_grad(rms_norm(self.x, w), self.x / rms * w, self.x, w)

    def test_constant_and_zero_inputs(self):
        x = torch.full((2, 4), 7.)
        w = torch.ones(4)
        torch.testing.assert_close(layer_norm(x, w, w), w.expand_as(x))
        torch.testing.assert_close(rms_norm(x, w), w.expand_as(x))
        torch.testing.assert_close(rms_norm(x * 0, w), x * 0)
