from models.base import Classifier,Attention
import torch
from torch import nn
import unittest
from models.legacy import Net

class Reuse(unittest.TestCase):
    def test_reference(self):
        torch.manual_seed(17)
        a=Attention().double();a.capture=True
        ref=nn.MultiheadAttention(32,4,batch_first=True,dtype=torch.float64)
        with torch.no_grad():
            ref.in_proj_weight.copy_(a.qkv.weight)
            ref.in_proj_bias.copy_(a.qkv.bias)
            ref.out_proj.load_state_dict(a.proj.state_dict())
        x=torch.randn(5,16,32,dtype=torch.float64,requires_grad=True)
        z=x.detach().clone().requires_grad_()
        p=a(x);q,w=ref(z,z,z,average_attn_weights=False)
        p.square().sum().backward();q.square().sum().backward()
        for l,r in [(a.qkv.bias.grad,ref.in_proj_bias.grad),(a.proj.bias.grad,ref.out_proj.bias.grad),(p,q),(x.grad,z.grad),(a.weights,w),(a.weights.sum(-1),torch.ones_like(w.sum(-1))),(a.qkv.weight.grad,ref.in_proj_weight.grad),(a.proj.weight.grad,ref.out_proj.weight.grad)]:
            torch.testing.assert_close(l,r,rtol=0,atol=1e-12)
    def test_equivalence(self):
        for name,n in [('CNN',5226),('T',13770),('TP',14282)]:
            torch.manual_seed(7);old=Net(name).eval()
            torch.manual_seed(7);new=Classifier(name!='CNN',name=='TP').eval()
            self.assertEqual(sum(p.numel() for p in new.parameters()),n)
            x=torch.randn(7,1,8,8,requires_grad=True)
            z=x.detach().clone().requires_grad_()
            p=old(x);q=new(z)
            self.assertTrue(torch.equal(p,q))
            p.sum().backward();q.sum().backward()
            self.assertTrue(torch.equal(x.grad,z.grad))
            new.load_state_dict(old.state_dict(),strict=True)
            old.load_state_dict(new.state_dict(),strict=True)
            new.train();old.train()
            new.zero_grad();old.zero_grad()
            torch.manual_seed(22);u=old(x)
            torch.manual_seed(22);v=new(z)
            torch.testing.assert_close(u,v)
            u.sum().backward();v.sum().backward()
            for a,b in zip(old.parameters(),new.parameters()):torch.testing.assert_close(a.grad,b.grad)
            for a,b in zip(old.buffers(),new.buffers()):torch.testing.assert_close(a,b)
            first=new.conv[0].weight.detach().clone()
            if new.enc:self.assertTrue(new.drop.training)
            self.assertTrue(new.conv[1].training)
            opt=torch.optim.SGD(new.parameters(),.01)
            opt.zero_grad();initial=new.head.weight.detach().clone()
            new(z).square().mean().backward()
            self.assertTrue(all(torch.isfinite(t.grad).all() for t in new.parameters()))
            opt.step();self.assertFalse(torch.equal(initial,new.head.weight))
            self.assertFalse(torch.equal(first,new.conv[0].weight))
    def test_capture(self):
        a=Attention()
        x=torch.randn(2,16,32)
        p=a(x)
        self.assertEqual(a.weights.shape,(2,4,16,16))
        a.capture=False
        torch.testing.assert_close(p,a(x))
        self.assertIsNone(a.weights)
        with self.assertRaises(ValueError):Classifier(False,True)
        with self.assertRaises(ValueError):Classifier()(x)
if __name__=='__main__':unittest.main()
