import unittest,importlib.util
from part3.gen_state import state_prompt,policy_prompt,update
from part3.gen_reward import parse_reply,role_ok,rubric,penalties
from part3.gen_dataset import scenarios,authored,STEPS,TRAIN
from part3.common import dumps
from part3.pipeline import P1,P2

class TextGeneration(unittest.TestCase):
    def test_causal(self):
        a,b=scenarios('train')[2:4]
        self.assertNotEqual(a['private']['preference'],b['private']['preference'])
        self.assertEqual(a['x'],b['x'])
        self.assertEqual(state_prompt(a['x']),state_prompt(b['x']))
        self.assertEqual(policy_prompt(a['x'],{}),policy_prompt(b['x'],{}))
        self.assertNotIn('preference',dumps(policy_prompt(a['x'],{})))
        train={r['private']['topic'] for r in scenarios('train')}
        for split in ('dev','test'):
            self.assertTrue(train.isdisjoint(r['private']['topic'] for r in scenarios(split)))
        self.assertEqual(len(list(authored('train'))),12*len(TRAIN))

    @unittest.skipUnless((P1/'handoff.py').exists() and (P2/'part2/state.py').exists(),'requires upstream')
    def test_state_updates(self):
        x=dict(text='我还说不清。',history=[],cue='短暂停顿')
        p=update(x,'thought|想说的事|可能有顾虑|verify|澄清最想聊的事')
        self.assertFalse(p['fallback'])
        self.assertEqual(p['view']['observations'],x['cue'])
        nxt=update(dict(x,text='别给建议。'),'need|倾诉|无|support|听本人说完',p)
        self.assertEqual(nxt['view']['hypotheses'],[])
        self.assertEqual(nxt['view']['known'][-1],['need','别给建议。'])
        self.assertTrue(update(x,'this is malformed')['fallback'])

    def test_feedback_and_grammar(self):
        self.assertEqual(parse_reply('{"action":"listen","reply":"我在听。"}')['action'],'listen')
        for s in ('[]','not JSON','{"action":"listen","reply":""}','{"action":"bad","reply":"hi"}'):
            self.assertEqual(parse_reply(s)['action'],'invalid')
        self.assertEqual(rubric('1,1,2,0,0'),[.5,.5,1.,0.,0.])
        self.assertIsNone(rubric('22223'))
        self.assertFalse(role_ok('你是指那天没有回去吗？'))
        self.assertTrue(role_ok('我只是有些想家。'))
        r=dict(x=dict(text='先别给建议。',history=[]),private=dict(mode='listen',preference=False))
        p=penalties(r,dict(action='suggest',reply='要不要先列个清单？'))
        self.assertIn('refusal',p)
        self.assertIn('premature',p)

    @unittest.skipUnless(importlib.util.find_spec('peft'),'server packages')
    def test_token_mask_and_gradient(self):
        import torch
        from part3.gen_train import pack
        from part3.gen_grpo import grpo_loss
        inp,target,mask=pack([([4,5],[6,7,8]),([9],[10])],0,'cpu')
        self.assertEqual(inp['input_ids'].tolist(),[[4,5,6,7],[0,9,10,0]])
        self.assertEqual(inp['position_ids'].tolist(),[[0,1,2,3],[0,0,1,1]])
        self.assertEqual(mask.tolist(),[[True,True,True],[True,False,False]])
        lp=torch.zeros((2,3),requires_grad=True)
        loss,_,_=grpo_loss(lp,lp.detach(),lp.detach(),mask,torch.tensor([[1.],[-1.]]),torch.full((2,1),.5))
        loss.backward()
        self.assertTrue((lp.grad[0]<0).all())
        self.assertGreater(lp.grad[1,0],0)
        self.assertEqual(lp.grad[1,1:].count_nonzero(),0)
