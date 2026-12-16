import unittest
import importlib.util
from collections import Counter
from pathlib import Path
from part3.rl_env import TRAIN,DEV,TEST,prompt,examples,ACTIONS
from part3.simulator import observe,transition,starts,HORIZON

class UserTests(unittest.TestCase):
    def test_topics_and_visibility(self):
        self.assertEqual(len(TRAIN+DEV+TEST),len({v[0] for v in TRAIN+DEV+TEST}))
        for split in ('train','dev','test'):
            users=list(starts(split))
            a,b=users[2:4]
            self.assertNotEqual(a.wants_plan,b.wants_plan)
            self.assertEqual(prompt(observe(a)),prompt(observe(b)))
            self.assertNotEqual(observe(transition(a,2)[0]),observe(transition(b,2)[0]))
            hidden=users[0]
            self.assertNotIn(hidden.goal,str(prompt(observe(hidden))))
            self.assertNotIn('wants_plan',str(prompt(observe(hidden))))
            self.assertNotIn('mode',str(prompt(observe(hidden))))

    def test_requires_new_user_reaction(self):
        u=list(starts('test'))[0]
        path=[]
        for action in [1,2,3]:
            u,r,signals=transition(u,action)
            path.append(r)
        self.assertTrue(u.success and u.done)
        self.assertTrue(all(i>0 for i in path))
        with self.assertRaises(ValueError):
            transition(u,0)

    def test_stopping_respected(self):
        u=list(starts('test'))[4]
        self.assertTrue(transition(u,0)[0].success)
        v,r,s=transition(u,3)
        self.assertTrue(s['early'] and s['pressure'])
        self.assertLess(r,0)
        for _ in range(3):
            v,r,s=transition(v,1)
        self.assertTrue(s['repeat'] and v.done and not v.success)

    def test_no_forced_action(self):
        for u in starts('test'):
            self.assertEqual([transition(u,i)[0].actions for i in range(4)],[(0,),(1,),(2,),(3,)])

    @unittest.skipUnless(Path('data/zh.jsonl').exists(),'needs training inputs')
    def test_sft(self):
        sets={s:examples(s) for s in ('train','dev','test')}
        self.assertEqual(Counter(a for x,a,t in sets['train']),{i:192 for i in range(4)})
        fp=lambda s:{str(prompt(x)) for x,a,t in sets[s]}
        self.assertFalse(fp('train') & (fp('dev')|fp('test')))
        self.assertFalse(fp('dev') & fp('test'))

@unittest.skipUnless(importlib.util.find_spec('torch'),'requires torch')
class MathTests(unittest.TestCase):
    def test_flat_reward_zero(self):
        import torch
        from part3.rl_math import normalize
        x=normalize(torch.tensor([[1.,1.,1.],[0.,1.,2.]]))
        self.assertEqual(x[0].abs().sum(),0)
        self.assertAlmostEqual(float(x[1].mean()),0)
        self.assertAlmostEqual(float(x[1].std(unbiased=False)),1,places=5)
    def test_aggregated_clipping(self):
        import torch
        from part3.rl_math import objective
        torch.manual_seed(10)
        logits=torch.randn(3,4,requires_grad=True)
        old=torch.randn(3,4).log_softmax(-1)
        ref=torch.randn(3,4).log_softmax(-1)
        pos=torch.rand(3,4)
        neg=-torch.rand(3,4)
        wt=torch.tensor([.2,.35,.45])
        loss,kl=objective(logits,old,ref,wt,pos,neg)
        direct=0.
        lp=(logits/1.25).log_softmax(-1)
        for i in range(3):
            for j in range(4):
                ratio=(lp[i,j]-old[i,j]).exp()
                for adv in [pos[i,j],neg[i,j]]:
                    direct-=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
            direct+=.04*wt[i]*torch.distributions.kl_divergence(torch.distributions.Categorical(logits=lp[i]),torch.distributions.Categorical(logits=ref[i]))
        torch.testing.assert_close(loss,direct)
        torch.testing.assert_close(torch.autograd.grad(loss,logits)[0],torch.autograd.grad(direct,logits)[0])
        self.assertGreater(float(kl.detach()),0)
    def test_preferred_action_gradient(self):
        import torch
        from part3.rl_math import objective
        p=torch.zeros(1,4,requires_grad=True)
        lp=p.detach().log_softmax(-1)
        adv=torch.tensor([[1.,-1.,0.,0.]])
        loss,kl=objective(p,lp,lp,torch.ones(1),adv.clamp_min(0),adv.clamp_max(0))
        loss.backward()
        self.assertLess(p.grad[0,0],0)
        self.assertGreater(p.grad[0,1],0)
        self.assertAlmostEqual(float(kl.detach()),0)
