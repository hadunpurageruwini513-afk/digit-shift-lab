from evaluate import *
import unittest
class Tests(unittest.TestCase):
    def test_choose(self):
        h={g:np.zeros((5,5,20),bool) for g in GROUPS}
        for a in h.values():a[:,0]=True
        self.assertEqual(choose(h),'CNN')
        h['AB'][:,1:]=True
        h['AB'][0,0,:2]=False
        self.assertEqual(choose(h),'CNN')
        h['AB'][0,0,1]=True
        self.assertEqual(choose(h),'AB')
        res=core(h,np.arange(20))
        self.assertTrue(res['met'] and res['stable'])
        self.assertAlmostEqual(res['effects']['interaction'],399/500)
    def test_freeze(self):
        import tempfile,ablation,evaluate
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            record=dict(choice='AB')
            atomic(root/'validation.json',record)
            path=root/'original.pt'
            atomic(path,dict(a=torch.ones(2)))
            paths={f'{g}_{s}.pt':path for g in GROUPS for s in SEEDS}
            with patch.multiple(ablation,ROOT=root,LOCK=root,RESULT=root,validate_all=lambda:(record,paths),files=lambda:[root/'validation.json']),patch.multiple(evaluate,ROOT=root,LOCK=root,RESULT=root,preflight=lambda:None,files=lambda:[root/'validation.json']):
                freeze()
                self.assertEqual(verify(),sha(root/'lock.json'))
                with self.assertRaises(FileExistsError):freeze()
                (root/'T_17.pt').write_bytes(b'x')
                with self.assertRaises(ValueError):verify()
    def test_cache(self):
        import tempfile,evaluate
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            x=torch.rand(20,1,8,8)
            fake=(x,torch.arange(20)%10,np.arange(20))
            atomic(root/'T_17.pt',build('T').state_dict())
            with patch.multiple(evaluate,LOCK=root,RUN=root,verify=lambda:'verified',GROUPS=['T'],SEEDS=[17],uci=lambda part:fake):
                evaluate.evaluate('history','cpu')
                with patch('evaluate.predict',side_effect=AssertionError):
                    evaluate.evaluate('history','cpu')
                p=root/'history/T_17.npz'
                with np.load(p) as data:bad=dict(data)
                bad['domain']='external'
                np.savez(p,**bad)
                with self.assertRaises(ValueError):evaluate.evaluate('history','cpu')
                atomic(root/'history/index.json',{p.name:sha(p)})
                with self.assertRaises(ValueError):evaluate.evaluate('history','cpu')
                speed('cpu')
                self.assertGreater(read(root/'efficiency.json')['T']['throughput_ips'],0)
    def test_predict(self):
        x=torch.rand(513,1,8,8)
        vs=inputs(x,np.arange(len(x)),True)
        self.assertEqual(len(vs),27)
        self.assertEqual(list(vs)[:5],VIEWS)
        m=build('AB')
        p=predict(m,x,'cpu')
        np.testing.assert_allclose(p.sum(1),1)
        np.testing.assert_allclose(p,m(x).double().softmax(-1).detach().numpy(),atol=1e-6)
    def test_verify(self):
        from unittest.mock import patch
        with patch('evaluate.frozen',return_value=dict(weights={})):
            with self.assertRaises(ValueError):verify()
if __name__=='__main__':unittest.main()
