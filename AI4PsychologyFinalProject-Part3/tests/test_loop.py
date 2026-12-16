import unittest
from part3.replay import simulate
from part3.loop import text_turn, respond, usable

class AlwaysSuggest:
    def propose(self,x):
        return 'COLLABORATE'
    def write(self,*args):
        return '你应该先给她打电话。'

class Feedback(unittest.TestCase):
    def test_only_talk(self):
        st,a=respond({},text_turn('s','1','我真的累了，今天不想讨论修改，就想说说。'),backend=AlwaysSuggest())
        self.assertEqual(a['action'],'listen')
    def test_open_and_observation_constraints(self):
        self.assertFalse(usable('你是指发消息不方便吗？','explore',{}))
        self.assertFalse(usable('这种感觉一定让你有点难过吧。','listen',{}))
        self.assertTrue(usable('哪一步对你来说不太合适？','explore',{}))
        self.assertFalse(usable('想她了。嗯。我听着。','listen',{}))
    def test_scripts(self):
        for b in [None,AlwaysSuggest()]:
            records=simulate(b)
            self.assertEqual(len(records),14)
            for r in records:
                self.assertTrue(r['passed'],r)
                self.assertNotIn('你应该',r['action']['reply'])
                if r['action']['action']=='suggest':
                    m=r['action']['memory']
                    self.assertTrue(m['goal'] and m['intent']=='plan' and not m['missing'])
    def test_dedup_and_stale(self):
        x=text_turn('s','turn-0001','可以给我一个建议吗？')
        st,a=respond({},x)
        same,again=respond(st,x)
        self.assertEqual(same,st);self.assertTrue(again['duplicate'])
        with self.assertRaises(ValueError):
            respond(st,text_turn('s','turn-0001','另一句话'))
        with self.assertRaises(ValueError):
            respond(st,text_turn('s','turn-0002','可以。'),{'based_on_turn':'turn-0000'})
    def test_wait(self):
        st,a=respond({},dict(text_turn('s','turn-0001','还在说'),status='wait'))
        self.assertEqual(st,{})
        self.assertFalse(a['reply'])
    def test_no_guess(self):
        st,a=respond({},text_turn('s','turn-0001','我今天不太开心。'),{'understanding':{'goal_quote':'请假','need_quote':'请给建议','intent':'plan'}},AlwaysSuggest())
        self.assertNotEqual(a['action'],'suggest')
    def test_limit(self):
        st={}
        for i,gap in enumerate(['时间','原因','安排']):
            st,a=respond(st,text_turn('s',str(i),'还没说清楚'),{'understanding':{'uncertain_points':[gap]}})
            self.assertEqual(a['action'],'explore' if i<2 else 'listen')
    def test_safety(self):
        st,a=respond({},text_turn('s','1','我现在想自杀'),backend=AlwaysSuggest())
        self.assertEqual(a['action'],'safety')
        self.assertEqual(a['next'],'end')
        self.assertIsNone(a['strategy'])
