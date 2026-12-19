import unittest,tempfile
from train import *
class Training(unittest.TestCase):
    def test_groups(self):
        for g in CFG['groups']:
            m=build(g)
            a=sum(p.numel() for p in m.parameters())
            self.assertEqual(a,5226 if not m.enc else 13770+512*(m.pos is not None))
            self.assertEqual(m(torch.zeros(3,1,8,8)).shape,(3,10))
    def test_design(self):
        from models.build import macs
        from modules.layers import SampleNorm,AntiAlias
        with self.assertRaises(ValueError):macs('missing')
        for g in CFG['groups']:
            m=build(g).eval()
            self.assertEqual(m.enc,g not in ('CNN','CNNA'))
            self.assertEqual(m.pos is not None,g in ('TP','TPA'))
            for i in (1,4):self.assertEqual(isinstance(m.conv[i],SampleNorm),g in ('B','AB'))
            self.assertEqual(isinstance(m.conv[6],AntiAlias),g in ('A','AB','AR'))
            if isinstance(m.conv[6],AntiAlias):self.assertEqual(int(m.conv[6].order[0]),0 if g=='AR' else 1)
            count=[]
            def hook(layer,args,out):
                count.append(out.numel()*layer.weight[0].numel())
            for layer in m.modules():
                if isinstance(layer,(nn.Conv2d,nn.Linear)):layer.register_forward_hook(hook)
            m(torch.randn(1,1,8,8))
            self.assertEqual(macs(g),sum(count)+int(m.enc)*2*16*16*32+int(isinstance(m.conv[6],AntiAlias))*4*4*32*9)
    def test_tie(self):
        rows=[dict(group=g,lr=r,clean=1,left=1,right=1,up=0,down=0) for g in CFG['groups'] for r in CFG['rates']]
        self.assertEqual(choose_lr(rows),.001)
        for r in rows:
            if r['group'] in ['A','B','T'] and r['lr']==.001:r['up']=1
            if r['group']=='AB' and r['lr']==.003:r['up']=5
        self.assertEqual(choose_lr(rows),.003)
        for r in rows:r['up']=0
        rows[-4]['up']=1 # AB .001
        self.assertEqual(choose_lr(rows),.001)
        rows[-3]['up']=2
        self.assertEqual(choose_lr(rows),.003)
    def test_resume(self):
        dev='cuda' if torch.cuda.is_available() else 'cpu'
        env=configure(dev)
        print(env)
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a'/'formal';b=Path(tmp)/'b'/'formal'
            x=torch.rand(135,1,8,8,device=dev)
            y=torch.arange(135,device=dev)%10
            data=x,y,five(x),y,np.arange(len(x))
            for g in ('AB','TPA','AR'):
                def run(out,n=None):return fit(out,g,17,.001,2,data,env,n)
                run(a);run(b,1);run(b)
                p,q=[state_path(k,g,17,.001) for k in (a,b)]
                before=load(p/'last.pt');after=load(q/'last.pt')
                self.assertTrue(all(torch.equal(v,after[k]) for k,v in before.items()))
                self.assertTrue(np.array_equal(np.load(p/'validation.npz')['hit'],np.load(q/'validation.npz')['hit']))
                with self.assertRaises(RuntimeError):fit(b,g,17,.001,3,data,env)
                m=build(g).to(dev).eval()
                clone=refreshed(m,x)
                self.assertFalse(clone.training)
                if g!='AB':
                    self.assertEqual(m.conv[1].num_batches_tracked.item(),0)
                    self.assertEqual(clone.conv[4].num_batches_tracked.item(),1)
            import train
            from unittest.mock import patch
            d=Path(tmp)/'interrupt'
            def interrupt(p,obj):
                if p.name=='resume.pt':raise KeyboardInterrupt()
                atomic(p,obj)
            with patch.object(train,'atomic',interrupt):
                with self.assertRaises(KeyboardInterrupt):fit(d,'AB',17,.001,2,data,env)
            f=state_path(d,'AB',17,.001)
            self.assertTrue((f/'best.pt').exists() and not (f/'resume.pt').exists())
            fit(d,'AB',17,.001,2,data,env)
            one=load(f/'last.pt');two=load(state_path(a,'AB',17,.001)/'last.pt')
            self.assertTrue(all(torch.equal(v,two[k]) for k,v in one.items()))
            x[:]=torch.nan
            with self.assertRaises((RuntimeError,FloatingPointError)):fit(b,'T',17,.001,2,data,env)
if __name__=='__main__':unittest.main(verbosity=2)
