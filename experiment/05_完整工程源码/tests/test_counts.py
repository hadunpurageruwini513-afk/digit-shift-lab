import unittest
import numpy as np
from summarize import transitions,group_stats
from ablation import core
class Counts(unittest.TestCase):
    def test_transfer(self):
        a=np.array([True,True,False,False])
        b=np.array([True,False,True,False])
        self.assertEqual(transitions(a,b),dict(lost=1,saved=1,both_wrong=1,both_right=1))
    def test_guard(self):
        from summarize import guarded,transfer
        x=np.random.default_rng(0).random(64,dtype=np.float32)
        m=np.array([[x.sum(dtype=float)],[x[::-1].sum(dtype=float)]])
        p=np.ones((2,1,10))*.1
        self.assertEqual(guarded(p,m)[1,0],0)
        m[1]+=1e-13
        self.assertEqual(guarded(p,m)[1,0],0)
        m[1]+=1e-9
        with self.assertRaises(ValueError):guarded(p,m)
        m[1]=np.nan
        with self.assertRaises(ValueError):guarded(p,m)
        m[1]=m[0]
        for v in [np.nan,np.inf]:
            with self.assertRaises(ValueError):guarded(p*v,m)
        a=np.ones((5,8),bool)
        d=transfer(a,~a)
        self.assertEqual(d.pop('n_eval'),40)
        self.assertEqual(sum(d.values()),40)
    def test_paired(self):
        h={g:np.zeros((5,5,20),bool) for g in ['T','A','B','AB']}
        h['AB'][:,1:,0]=True
        r=core(h,np.arange(20))
        self.assertAlmostEqual(group_stats(h['AB'])['S'],.04)
        self.assertEqual(r['clean']['difference'],0.)
        self.assertTrue(r['met'])
        self.assertFalse(r['stable'])
if __name__=='__main__':unittest.main()
