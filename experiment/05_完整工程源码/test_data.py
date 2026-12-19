from dataset import *
import unittest
class Inputs(unittest.TestCase):
    def test_pairs(self):
        a,b=uci('train'),uci('val')
        self.assertEqual((len(a[0]),len(b[0])),(2293,765))
        self.assertFalse(set(a[-1])&set(b[-1]))
        self.assertTrue((a[0]>=0).all() and (a[0]<=1).all())
    def test_borders(self):
        x=torch.arange(2*3*8*8).view(2,3,8,8)
        for dy in range(-9,10):
            for dx in (-8,-2,0,1,9):
                p=torch.nn.functional.pad(x,(10,10,10,10))
                self.assertTrue(torch.equal(translate(x,dy,dx),p[:,:,10-dy:18-dy,10-dx:18-dx]))
        self.assertTrue(torch.equal(translate(x,[1,-1],[-1,1]),torch.cat([translate(x[:1],1,-1),translate(x[1:],-1,1)])))
    def test_guards(self):
        x=torch.ones(3,1,8,8)
        self.assertEqual(set(five(x)),set('clean left right up down'.split()))
        for bad in (True,0.2,[0,1],[[1,1,1]]):
            with self.assertRaises(ValueError):translate(x,bad)
        with tempfile.TemporaryDirectory() as td:
            lock=Path(td)/'lock.json'
            lock.write_text('{}')
            with self.assertRaises(ValueError):external(lock)
        z=gzip.compress(struct.pack('>II',2049,2)+bytes([0,7]))
        h=hashlib.md5(z).hexdigest()
        self.assertEqual(decode(z,h,(2049,2)).tolist(),[0,7])
        with self.assertRaises(ValueError):decode(z,h,(2049,3))
    def test_external_synthetic(self):
        x=torch.full((10000,28,28),255,dtype=torch.uint8)
        z=shrink(x)
        self.assertEqual(z.shape,(10000,1,8,8))
        self.assertEqual(float(z[0].sum()),49.)
        self.assertEqual(float(z[0,0,0,0]),.25)
if __name__=='__main__':unittest.main()
