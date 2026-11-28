import unittest

import torch

from decode import diffuse, generate, mask_visual, rank


class TestVisualBaselines(unittest.TestCase):
    def test_vcd_can_change_token_but_not_leave_plausible_set(self):
        n, r = torch.tensor([[3., 2., -1.]]), torch.tensor([[5., 0., -30.]])
        self.assertEqual(rank("vcd", n, r)[0].item(), 1)
        self.assertEqual(rank("vcd", n, r, beta=0)[0].item(), 2)
        for a, b in zip(rank("vcd", n, r, 0, 0), rank("native-control", n, None)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_vigor_uses_probability_of_the_same_token(self):
        clean = torch.tensor([[0., 4.], [3., 0.]])
        ablated = torch.tensor([[-3., 4.], [-2., 2.]])
        ids, scores = rank("vigor", clean, ablated)
        self.assertEqual(ids.tolist(), [1, 0])
        p = clean.double().softmax(1)[1, 0]
        q = ablated.double().softmax(1)[1, 0]
        self.assertAlmostEqual(scores[1].item(), (p-q+(p/q).log()).item())
        self.assertLess(scores[0], 0)
        self.assertEqual(scores.argmax().item(), 1)
        self.assertTrue(rank("vigor", clean, ablated * 1000)[1].isfinite().all())

    def test_reference_preparation(self):
        prefix = torch.arange(12).reshape(1, 4, 3)
        ref = mask_visual(prefix, torch.tensor([False, True, True, False]), torch.tensor([[-4, 0, 9]]))
        self.assertEqual(ref[0].tolist(), [[0,1,2], [-4,0,9], [-4,0,9], [9,10,11]])
        self.assertEqual(prefix[0,1].tolist(), [3,4,5])
        pixels = torch.linspace(-1, 1, 120).reshape(2,3,4,5)
        state = torch.random.get_rng_state()
        a = diffuse(pixels, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(a, diffuse(pixels, 7)))
        self.assertFalse(torch.equal(a, diffuse(pixels, 8)))

    def test_branches_share_state_and_respect_blocks(self):
        clean, ref = torch.zeros(1, 3, 2), torch.ones(1, 3, 2)
        calls = []
        def forward(prefix, x, active):
            calls.append((prefix, x.clone()))
            logits = torch.zeros(len(active), 5)
            logits[:, 1] = 1 + active.float() / 10
            if prefix is ref:
                logits[:, 2] = 1
            return logits
        ids, log = generate(forward, clean, ref, method="vigor", mask_id=4, length=6, block=3, steps=6)
        self.assertEqual(ids.tolist(), [1]*6)
        self.assertEqual(len(calls), 12)
        for (p, x), (q, y) in zip(calls[::2], calls[1::2]):
            self.assertIs(p, clean)
            self.assertIs(q, ref)
            self.assertTrue(torch.equal(x, y))
        for b in range(2):
            self.assertEqual(sorted(r["position"] for r in log[3*b:3*b+3]), list(range(3*b,3*b+3)))


if __name__ == "__main__":
    unittest.main()
