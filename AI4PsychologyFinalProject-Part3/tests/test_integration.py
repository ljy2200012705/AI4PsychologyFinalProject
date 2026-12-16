"""Integration tests against both upstream repositories, without network or GPU."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from part3.common import read
from part3.official import inspect_packet,respond_packet,decide
from part3.pipeline import run_turn,upstream,P1,P2,text_record,follow


def minimal(ctx):
    key=next(k for k,v in ctx['current']['evidence'].items() if v['modality']=='text')
    return dict(known=[],retract=[],focus=None,hypotheses=[],keep_active=[],
                direction=dict(mode='support',text='给本人留出空间',refs=[key]))


@unittest.skipUnless((P1/'handoff.py').exists() and (P2/'part2/run.py').exists(),'需要两份上游仓库')
class Interop(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        upstream()

    def test_all_exports(self):
        base=P1/'results/final_v3'
        counts=Counter()
        def model(ctx):
            self.assertNotEqual(ctx['current']['endpoint'],'partial')
            counts['calls']+=1
            return minimal(ctx)
        paths=sorted(base.rglob('turn-*.json'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path):
                session=self.root/path.parent.relative_to(base)
                trace=run_turn(path,session,engine='test',model=model)
                if read(path)['endpoint']['state']=='partial':
                    self.assertIsNone(trace['part2'])
                    self.assertEqual(trace['part3']['reply'],'')
                    self.assertFalse((session/'turns'/path.name).exists())
                    counts['wait']+=1
                else:
                    self.assertTrue(trace['part3']['reply'])
                    self.assertTrue(run_turn(path,session,engine='test',model=model)['duplicate'])
                    counts['respond']+=1
        self.assertEqual(counts['respond'],counts['calls'])
        self.assertEqual(counts['wait']+counts['respond'],len(paths))
        print('Part1 exports',len(paths),dict(counts))

    def test_official_snapshots(self):
        base=P2/'part2/examples'
        packets=sorted(base.rglob('turn-*.json'))
        self.assertTrue(packets)
        for f in packets:
            with self.subTest(f=f):
                result=respond_packet(read(f),f.stem,'test',{})
                self.assertTrue(result['reply'])
                if f.parent==base and f.stem[-2:] in ('05','06','07','08','10'):
                    self.assertEqual(result['action'],dict(zip((5,6,7,8,10),
                                    ('listen','listen','suggest','suggest','stop')))[int(f.stem[-2:])])
        print('Part2 packets',len(packets))

    def test_five_turn_feedback_and_evidence(self):
        from part2.demo import example_record
        last=None
        for i,action in enumerate(('listen','explore','explore','listen','suggest'),1):
            trace=run_turn(example_record(i),self.root,engine='example')
            stored=read(self.root/'part2'/f'turn-{i:04d}.json')
            self.assertEqual(stored['previous_reply'],last)
            self.assertEqual(trace['part3']['action'],action)
            last=trace['part3']['reply']
            if i!=2:
                continue
            for attack in ['cue','text','refs','target','null']:
                p=deepcopy(trace['part2'])
                if attack=='cue':
                    p['observations'][-1]['cues'][0]['time_ms']=[0,1]
                if attack=='text':
                    p['observations'][-1]['text']='替换'
                if attack=='refs':
                    p['known'][0]['refs']=['turn-0002-s02#vision']
                if attack=='target':
                    p['direction']['target']='turn-0001/hypotheses/1'
                if attack=='null':
                    p['known'].append(None)
                with self.assertRaises(ValueError):
                    inspect_packet(p,trace['turn_id'],trace['part1'])

    def test_feedback_edited_silent_or_skipped(self):
        run_turn(text_record(1,'我想说说。'),self.root,model=minimal)
        def check(ctx):
            self.assertEqual(ctx['history'][-1],dict(role='assistant',content='实际说出的回应'))
            return minimal(ctx)
        run_turn(text_record(2,'刚下课。'),self.root,model=check,previous_reply='实际说出的回应')
        rec=text_record(3,'没有转写')
        rec['clauses'][0]['text']=None
        rec['clauses'][0]['available']['text']=False
        trace=run_turn(rec,self.root,previous_reply=None,model=lambda _:self.fail())
        self.assertIsNone(trace['part2'])
        self.assertEqual(trace['part3']['action'],'wait')
        new=run_turn(text_record(4,'今天想先聊到这里。'),self.root,model=minimal)
        self.assertIsNone(new['previous_reply'])
        self.assertEqual(new['part3']['next'],'end')
        with self.assertRaises(ValueError):
            run_turn(text_record(5,'再说一句。'),self.root,model=minimal)

    def test_partial_resubmit_conflicts_and_risk(self):
        raw=text_record(1,'我还想继续说。')
        raw['endpoint']['state']='partial'
        self.assertEqual(run_turn(raw,self.root)['part3']['action'],'wait')
        raw['endpoint']['state']='uncertain_timeout'
        run_turn(raw,self.root,model=minimal)
        for bad in (text_record(1,'不同的话'),text_record(3,'跳号'),dict(text_record(2,'混入'),media='另一次')):
            with self.assertRaises(ValueError):
                run_turn(bad,self.root,model=minimal)
        risk=run_turn(text_record(2,'我准备伤害自己。'),self.root,model=lambda _:self.fail())
        self.assertEqual(risk['part3']['action'],'safety')
        self.assertIsNone(risk['part2'])

    def test_retry_invalid_ref_is_never_published(self):
        class Worker:
            def request(self,*args,**kwargs):
                return dict(text='{"known":[],"hypotheses":[],"retract":[],"focus":null,"keep_active":[],'
                                 '"direction":{"mode":"support","text":"倾听","refs":["turn-0099-s01"]}}',
                            seconds=0,tokens=40)
        with self.assertRaisesRegex(ValueError,'三次'):
            run_turn(text_record(1,'刚下课。'),self.root,worker=Worker())
        self.assertFalse((self.root/'state.json').exists())
        self.assertFalse((self.root/'part2/turn-0001.json').exists())

    def test_permission_and_correction(self):
        d=dict(mode='plan',text='讨论办法')
        self.assertEqual(decide('你好，我叫小雨，谢谢你。',{'mode':'verify'},{},'explore',[])[0],'listen')
        self.assertEqual(decide('我不知道怎么办。',d,{},'suggest',[])[0],'permission')
        self.assertEqual(decide('好的。',d,{'action':'permission'},None,[])[0],'suggest')
        self.assertEqual(decide('先别给我建议。',d,{},'suggest',['陪我想想'])[0],'listen')
        self.assertEqual(decide('我没有内疚。',d,{},'suggest',[])[0],'listen')
        self.assertEqual(decide('这个办法不合适。',d,{'action':'suggest'},None,[])[0],'explore')
        self.assertEqual(decide('能帮我想想办法吗？我还没弄清。',{'mode':'explore'}, {}, 'suggest',[])[0],'explore')

    def test_directory_reader_resume(self):
        from part3.common import save
        source=self.root/'incoming'
        for i in (1,2):
            save(source/f'turn-{i:04d}.json',text_record(i,'刚下课。'))
        save(source/'session.json',{})
        first=next(follow(source,self.root,model=minimal))
        remaining=list(follow(source,self.root,model=minimal))
        self.assertEqual(len(remaining),1)
        self.assertEqual(remaining[0]['previous_reply'],first['part3']['reply'])
        self.assertEqual(list(follow(source,self.root,model=minimal)),[])
