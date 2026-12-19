from modules.layers import AntiAlias,SampleNorm
import torch,unittest,os
from torch.nn import functional as F
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
class Layers(unittest.TestCase):
    def test_errors(self):
        with self.assertRaises(ValueError):SampleNorm(32,eps=0.)
        with self.assertRaises(ValueError):SampleNorm(32,eps=-1.)
        for a in [SampleNorm(32),AntiAlias()]:
            for shape in [(0,32,8,8),(32,8,8)]:
                with self.assertRaises(ValueError):a(torch.empty(shape))
            for dtype in (torch.bfloat16,torch.float16):
                with self.assertRaises(TypeError):a(torch.ones(2,32,8,8,dtype=dtype))
    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA')
    def test_independent(self):
        with self.assertRaises(ValueError):AntiAlias('unknown')
        with self.assertRaises(ValueError):AntiAlias()(torch.ones(1,3,8,8))
        torch.manual_seed(17)
        data=torch.randn(4,32,8,8)
        shift=torch.nn.functional.pad(data[:,:,:,:-1],(1,0))
        for edge in ('replicate','reflect'):
            for identity in (True,False):
                for base in (data,shift):
                    a=AntiAlias(edge,identity)
                    self.assertEqual(sum(p.numel() for p in a.parameters()),0)
                    x=base.clone().requires_grad_()
                    p=a(x)
                    ref=F.pad(F.max_pool2d(base,2,1),(1,1,1,1),mode=edge)
                    if identity:
                        torch.testing.assert_close(p,F.max_pool2d(base,2))
                    else:
                        kernel=torch.tensor([[1.,2,1],[2,4,2],[1,2,1]])/16
                        windows=ref.unfold(2,3,2).unfold(3,3,2)
                        torch.testing.assert_close(p,(windows*kernel).sum((-2,-1)),rtol=1e-6,atol=1e-6)
                    w=torch.randn_like(p);(w*p).sum().backward()
                    if identity:
                        z=base.clone().requires_grad_()
                        (F.max_pool2d(z,2)*w).sum().backward()
                        torch.testing.assert_close(x.grad,z.grad)
                    if torch.cuda.is_available():
                        b=a.cuda()
                        for _ in range(2):
                            y=base.cuda().requires_grad_()
                            q=b(y)
                            (q*w.cuda()).sum().backward()
                            torch.testing.assert_close(q.cpu(),p,atol=3e-5,rtol=3e-5)
                            torch.testing.assert_close(y.grad.cpu(),x.grad,atol=3e-5,rtol=3e-5)
                            if _==0:prev=(q.detach(),y.grad.clone())
                            else:
                                self.assertTrue(torch.equal(q,prev[0]))
                                self.assertTrue(torch.equal(y.grad,prev[1]))
    def test_norm(self):
        torch.manual_seed(17)
        for c in (16,32):
            a=SampleNorm(c).double()
            with torch.no_grad():a.weight.normal_();a.bias.normal_()
            ref=torch.nn.GroupNorm(4,c).double()
            ref.load_state_dict(a.state_dict())
            x=torch.randn(3,c,8,8,dtype=torch.float64,requires_grad=True)
            z=x.detach().clone().requires_grad_()
            w=torch.randn_like(x)
            p=a(x);q=ref(z)
            (p*w).sum().backward();(q*w).sum().backward()
            for u,v in [(p,q),(x.grad,z.grad),(a.weight.grad,ref.weight.grad),(a.bias.grad,ref.bias.grad)]:
                torch.testing.assert_close(u,v,atol=1e-11,rtol=1e-11)
            torch.testing.assert_close(a(x[:1]),p[:1])
            torch.testing.assert_close(a(torch.ones_like(x)),a.bias[None,:,None,None].expand_as(x))
        with self.assertRaises(ValueError):SampleNorm(17)
    def test_norm32(self):
        torch.manual_seed(7)
        for dev in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            a=SampleNorm(32).to(dev)
            with torch.no_grad():a.weight.normal_();a.bias.normal_()
            r=torch.nn.GroupNorm(4,32).to(dev)
            r.load_state_dict(a.state_dict())
            x=torch.randn(4,32,8,8,device=dev,requires_grad=True);z=x.detach().clone().requires_grad_()
            p=a(x);q=r(z);w=torch.randn_like(p)
            (p*w).sum().backward();(q*w).sum().backward()
            for l,h in [(p,q),(x.grad,z.grad),(a.weight.grad,r.weight.grad),(a.bias.grad,r.bias.grad)]:
                torch.testing.assert_close(l,h,atol=3e-5,rtol=3e-5)
            a.eval()
            torch.testing.assert_close(a(torch.cat([x[:1],x[1:]*5]))[:1],p[:1])
            for shape in ((0,32,8,8),(2,32,0,1),(1,3,8,8)):
                with self.assertRaises(ValueError):a(torch.empty(shape,device=dev))
            with self.assertRaises(TypeError):a(x.half())
    def test_blur(self):
        torch.manual_seed(17)
        x=torch.randn(3,32,8,8,dtype=torch.float64,requires_grad=True)
        for edge in ['reflect','replicate']:
            a=AntiAlias(edge).double()
            z=x.detach().clone().requires_grad_()
            expected=F.pad(F.max_pool2d(z,2,1),(1,1,1,1),mode=edge)
            k=torch.tensor([1.,2.,1.],dtype=x.dtype)
            ref=F.conv2d(expected,(torch.outer(k,k)/16)[None,None].repeat(32,1,1,1),groups=32)[:,:,::2,::2]
            out=a(x)
            torch.testing.assert_close(out,ref,rtol=0,atol=1e-12)
            x.grad=None
            w=torch.randn_like(out)
            (out*w).sum().backward();(ref*w).sum().backward()
            torch.testing.assert_close(x.grad,z.grad,rtol=0,atol=1e-12)
            self.assertTrue(torch.equal(AntiAlias(edge,True).double()(x),F.max_pool2d(x,2)))
            torch.testing.assert_close(a(torch.ones_like(x)),torch.ones_like(out))
    @unittest.skipUnless(torch.cuda.is_available(),'CPU')
    def test_gpu(self):
        x=torch.randn(3,32,8,8,device='cuda',requires_grad=True)
        y=AntiAlias().cuda()(SampleNorm(32).cuda()(x))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
if __name__=='__main__':unittest.main(verbosity=2)
