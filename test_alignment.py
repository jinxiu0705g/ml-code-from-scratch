from math import log
import unittest

import torch

from alignment import dapo, dpo, gae, group_advantage, grpo, gspo, ppo, value_loss

torch.set_num_threads(1)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.full((1, 2, 3), -2., dtype=torch.double)
        self.r = torch.tensor([[0., 1.]])
        self.m = torch.tensor([[[True, False, False], [True, True, True]]])

    def test_dpo_preference_and_reference(self):
        c, r, ref = [torch.tensor([-2.], requires_grad=True) for _ in range(3)]
        loss = dpo(c, r, ref, ref)
        self.assertAlmostEqual(loss.item(), log(2))
        loss.backward()
        self.assertLess(c.grad.item(), 0)
        self.assertGreater(r.grad.item(), 0)
        self.assertIsNone(ref.grad)

    def test_gae_respects_end_and_bootstrap(self):
        r = torch.tensor([[1., 2., 4.]])
        v = torch.tensor([[.5, .5, 1., 2.]])
        terminal = torch.tensor([[False, True, False]])
        a, returns = gae(r, v, terminal, gamma=1., lam=1.)
        torch.testing.assert_close(returns, torch.tensor([[3., 2., 6.]]))
        torch.testing.assert_close(a, returns - v[:, :-1])

    def test_gae_zero_lambda(self):
        a, _ = gae(torch.ones(1, 2), torch.zeros(1, 3), torch.zeros(1, 2, dtype=torch.bool), lam=0.)
        torch.testing.assert_close(a, torch.ones(1, 2))

    def test_ppo_clipping_both_sides(self):
        old = torch.full((1, 2), -2.)
        new = old + torch.tensor([[.6, 1.5]]).log()
        loss = ppo(new, old, torch.tensor([[-1., 1.]]), torch.ones_like(old).bool())
        self.assertAlmostEqual(loss.item(), -.2)

    def test_masked_value(self):
        self.assertEqual(value_loss(torch.tensor([[2., 7.]]), torch.zeros(1, 2),
                                    torch.tensor([[True, False]])).item(), 4.)

    def test_groups(self):
        r = torch.tensor([[0, 1], [9, 8], [3, 3]])
        self.assertEqual(group_advantage(r).tolist(), [[-1., 1.], [1., -1.], [0., 0.]])

    def test_reduction(self):
        x = self.x
        self.assertEqual(grpo(x, x, x, self.r, self.m).item(), 0.)
        self.assertEqual(dapo(x, x, self.r, self.m).item(), -.5)

    def test_kl_reference_over_current(self):
        x = self.x
        loss = grpo(x, x, x - log(2), self.r, self.m, beta=1.)
        self.assertAlmostEqual(loss.item(), log(2) - .5)

    def test_gspo_geometric_mean(self):
        x = self.x
        new = x.clone()
        new[0, 1] += torch.tensor([log(.5), log(2), 0.])
        self.assertAlmostEqual(gspo(new, x, self.r, self.m).item(), 0.)

    def test_dapo_gradient_at_124(self):
        new = (self.x + log(1.24)).requires_grad_()
        dapo(new, self.x, self.r, self.m).backward()
        self.assertAlmostEqual(new.grad[0, 1].sum().item(), -1.24 * 3 / 4)

    def test_padding_and_freezing(self):
        old = self.x.masked_fill(~self.m, -torch.inf).requires_grad_()
        new = old.detach().clone().requires_grad_()
        loss = grpo(new, old, old, self.r, self.m) + gspo(new, old, self.r, self.m)
        loss.backward()
        self.assertTrue(torch.isfinite(new.grad).all())
        self.assertIsNone(old.grad)
        self.assertEqual(new.grad[~self.m].abs().sum().item(), 0.)

    def test_reject_empty(self):
        with self.assertRaises(ValueError):
            dapo(self.x, self.x, self.r, ~self.m)
