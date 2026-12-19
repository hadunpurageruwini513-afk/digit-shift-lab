"""Run python -m unittest -v test_robustness. Only synthetic inputs."""
import math
import unittest

import torch

from robustness import perturbations


def variants(x, ids=None):
    return {(f, l): t for f, l, t in perturbations(x, ids=ids)}


class StressTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.linspace(0., 1., 64).reshape(1, 1, 8, 8).repeat(4, 1, 1, 1)

    def test_order_and_range(self):
        expected = [(f, n) for f in ("left", "right", "up", "down") for n in (1, 2)]
        for f, levels in [("rotate", (-10, 10, -20, 20)), ("gaussian", (.05, .1)),
                          ("salt_pepper", (.03, .08)), ("occlusion", (1, 2)),
                          ("brightness", (-.1, .1, -.2, .2)), ("contrast", (.8, 1.2, .6, 1.4))]:
            expected.extend((f, l) for l in levels)
        original = self.x.clone()
        outs = list(perturbations(self.x))
        self.assertEqual([(f, l) for f, l, _ in outs], expected)
        for _, _, y in outs:
            self.assertTrue(y.shape == self.x.shape and y.dtype == self.x.dtype)
            self.assertTrue(((y >= 0) & (y <= 1)).all())
            self.assertNotEqual(y.data_ptr(), self.x.data_ptr())
        self.assertTrue(torch.equal(original, self.x))

    def test_geometry(self):
        y = variants(self.x)
        p = torch.nn.functional.pad(self.x, (2, 2, 2, 2))
        for f, (dy, dx) in zip(("left","right","up","down"), ((0,-1),(0,1),(-1,0),(1,0))):
            for n in (1, 2):
                a, b = 2-dy*n, 2-dx*n
                self.assertTrue(torch.equal(y[f, n], p[:, :, a:a+8, b:b+8]))
        # Independent scalar bilinear sampler about the geometric center, with zero exterior.
        for angle in (-20, -10, 10, 20):
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            for j in range(8):
                for i in range(8):
                    u, v = c*(i-3.5) - s*(j-3.5)+3.5, s*(i-3.5)+c*(j-3.5)+3.5
                    ref = sum(float(self.x[0, 0, r, k])*max(0, 1-abs(u-k))*max(0, 1-abs(v-r))
                              for r in range(8) for k in range(8))
                    self.assertAlmostEqual(ref, float(y["rotate", angle][0,0,j,i]), delta=2e-6)

    def test_shared_draws(self):
        x = torch.full((64,1,8,8), 0.5)
        y = variants(x)
        a, b = y["gaussian", .05], y["gaussian", .1]
        self.assertGreater(float(a.std()), 0.01)
        torch.testing.assert_close((2*a-.5).clamp(0,1), b, rtol=0, atol=2e-7)
        a, b = y["salt_pepper",.03], y["salt_pepper",.08]
        self.assertTrue(torch.equal(a[a!=.5], b[a!=.5]))
        self.assertTrue((a==0).any() and (a==1).any() and (a!=b).any())
        s, t = y["occlusion", 1]==0, y["occlusion", 2]==0
        self.assertTrue((s.sum((1,2,3))==1).all() and (t.sum((1,2,3))==4).all())
        self.assertFalse((s & ~t).any())
        self.assertTrue(torch.equal(y["contrast", 1.4], x))
        self.assertTrue(torch.equal(y["brightness", -.2], x-.2))

    def test_photometric(self):
        y = variants(self.x)
        for f in (.8, 1.2, .6, 1.4):
            torch.testing.assert_close(y["contrast", f], ((self.x-.5)*f+.5).clamp(0,1))
        for d in (-.1, .1, -.2, .2):
            torch.testing.assert_close(y["brightness", d], (self.x+d).clamp(0,1))

    def test_pairing(self):
        before = torch.get_rng_state()
        ids = [9999, 2, 37, 0]
        full = variants(self.x, ids)
        for j in (1, 2, 3, 0):
            sub = variants(self.x[j:j+1], [ids[j]])
            for k, y in full.items():
                self.assertTrue(torch.equal(y[j:j+1], sub[k]), k)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_reject_bad_inputs(self):
        for bad in (self.x.double(), self.x[:0], self.x*float("nan"),
                    self.x+1, self.x-1, self.x[:,0], self.x[:,:,:,:7]):
            with self.assertRaises((TypeError, ValueError)):
                next(perturbations(bad))
        for ids in ([0],[1,1,2,3],[-1,0,1,2],[0,1,2,10000],[0.,1.,2.,3.]):
            with self.assertRaises(ValueError):
                next(perturbations(self.x, ids=ids))


if __name__=="__main__":
    unittest.main()
