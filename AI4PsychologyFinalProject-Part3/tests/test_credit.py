import unittest
from dataclasses import replace
import importlib.util

@unittest.skipUnless(importlib.util.find_spec("torch"),"requires torch")
class CreditTests(unittest.TestCase):
    def test_equal_fractional(self):
        import torch
        from part3.rl_math import normalize
        t=torch.tensor([[1.95]*8,[-1.15]*8,[.55]*8,[.1,.2,.1,.1,.2,.2,.2,.1]])
        self.assertEqual(normalize(t)[:3].count_nonzero().item(),0)
        torch.testing.assert_close(normalize(t)[3],torch.tensor([-1.,1.,-1.,-1.,1.,1.,1.,-1.]))

    def test_cases(self):
        from part3.credit import fresh_cases,observe,starts
        fresh=list(fresh_cases())
        old={u.topic for s in ('train','dev','test') for u in starts(s)}
        self.assertEqual(len(fresh),96)
        self.assertFalse(old & {u.topic for u in fresh})
        for i in range(0,len(fresh),8):
            for j in (i,i+2):
                self.assertEqual(observe(fresh[j]),observe(fresh[j+1]))
                self.assertNotEqual(fresh[j].wants_plan,fresh[j+1].wants_plan)

    @unittest.skipUnless(importlib.util.find_spec('peft'),'server integration')
    def test_branches(self):
        import torch
        from part3.grpo import Runner
        from part3.credit import sample,audit_batch,starts,TEMPERATURE,VARIANTS
        class Mock:
            def logits(self,keys):
                return torch.zeros(len(keys),4)
            ref_logits=logits
        class Trial(Runner):
            def key(self,x):
                return str(x)
        sim=Trial(Mock(),None,TEMPERATURE)
        users=list(starts('train'))[:8]
        for variant in VARIANTS:
            torch.manual_seed(42)
            keys,meta,stats,groups=sample(sim,users,variant)
            audit_batch(users,variant,groups)
            self.assertEqual(meta.shape,(len(keys),17))
            self.assertAlmostEqual(meta[:,8].sum().item(),1.,places=5)
            if variant=='Efix':
                torch.manual_seed(42)
                k,m,_,_=sim.sample(users)
                for key,r in zip(k,m):
                    torch.testing.assert_close(meta[keys.index(key)],r)
            else:
                self.assertGreater(len(groups),len(users))
                self.assertEqual(stats['actor_turns'],8*len(groups))
                self.assertEqual(stats['env_steps']>stats['actor_turns'],variant=='F2')
                max_steps=max(len(a) for g in groups for a in g['actions'])
                self.assertEqual(max_steps,2 if variant=='F2' else 1)
                self.assertEqual(set(keys),{sim.key(obs) for obs in self._trunk(users,groups)})

    def _trunk(self,users,groups):
        from part3.simulator import transition,observe
        for g in groups:
            u=users[g['root']]
            for a in g['prefix']:
                u=transition(u,a)[0]
            yield observe(u)
