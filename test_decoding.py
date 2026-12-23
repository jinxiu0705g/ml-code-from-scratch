import random
import unittest

import torch

from decoding import sample, top_k_filter, top_p_filter, topk

torch.set_num_threads(1)


class DecodingTests(unittest.TestCase):
    def test_topk_single_pass(self):
        values = (x for x in [3, -2, 5, 5, -1, 1, 4])
        self.assertEqual(topk(values, 4), [5, 5, 4, 3])
        self.assertEqual(topk([], 0), [])

    def test_topk_property(self):
        rng = random.Random(21)
        for n in range(1, 35):
            nums = [rng.randint(-7, 7) for _ in range(n)]
            for k in range(n + 1):
                self.assertEqual(topk(iter(nums), k), sorted(nums, reverse=True)[:k])

    def test_topk_invalid_k(self):
        for k in [-1, 3, 1.5, True]:
            with self.assertRaises(ValueError):
                topk([1, 2], k)

    def test_top_k_ties_and_position(self):
        x = torch.tensor([[2., 5., 2., 2.], [4., 4., 4., 6.]])
        masked = top_k_filter(x, 2)
        expected = torch.tensor([[2., 5., -torch.inf, -torch.inf],
                                 [4., -torch.inf, -torch.inf, 6.]])
        torch.testing.assert_close(masked, expected)
        self.assertTrue(x.isfinite().all())

    def test_top_p_crossing_token(self):
        x = torch.tensor([.1, .6, .3]).log()
        keep = top_p_filter(x, .8).isfinite()
        self.assertEqual(keep.tolist(), [False, True, True])

    def test_top_p_exact_and_extreme(self):
        x = torch.zeros(2, 4)
        for p, count in ((.01, 1), (.5, 2), (1., 4)):
            mask = top_p_filter(x, p).isfinite()
            self.assertEqual(mask.tolist(), [[i < count for i in range(4)]] * 2)
        logits = torch.tensor([0., -1000.])
        torch.testing.assert_close(top_p_filter(logits, 1.), logits)

    def test_sampling_greedy(self):
        x = torch.tensor([[0., 8., 7.], [5., 5., 3.]])
        self.assertEqual(sample(x, temperature=0.).tolist(), [1, 0])
        self.assertEqual(sample(x, k=1).tolist(), [1, 0])

    def test_sampling_reproducible_and_in_support(self):
        x = torch.tensor([0., 2., 1., 2.]).expand(4, 32, -1)
        def draw():
            return sample(x, k=2, generator=torch.Generator().manual_seed(42))
        result = draw()
        self.assertEqual(result.shape, (4, 32))
        torch.testing.assert_close(result, draw())
        self.assertEqual(set(result.flatten().tolist()), {1, 3})

    def test_k_before_p(self):
        x = torch.tensor([.4, .3, .3]).log().expand(128, -1)
        # 0.4 / (0.4 + 0.3) exceeds p only after the k-filter.
        tokens = sample(x, k=2, p=.55, generator=torch.Generator().manual_seed(1))
        self.assertTrue((tokens == 0).all())

    def test_invalid_inputs(self):
        x = torch.zeros(4)
        for fn, arg in [(top_k_filter, 0), (top_k_filter, 5), (top_p_filter, 0),
                        (top_p_filter, 1.1), (sample, -1.), (sample, float("nan"))]:
            with self.assertRaises(ValueError):
                fn(x, arg)
        with self.assertRaises(ValueError):
            sample(torch.tensor([-torch.inf, -torch.inf]))
