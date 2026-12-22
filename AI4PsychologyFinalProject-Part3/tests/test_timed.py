"""Offline scheduling, revision safety, reporting and Part1 → Part2 → Part3 tests."""
from concurrent.futures import Future
import unittest

from part3.pipeline import text_record, P1, P2
from part3.timed.engine import Trial
from part3.timed.events import Event, events, quote, sufficient
from part3.timed.run import score
from part3.timed.report import analyse


class Stub:
    model = 'test'
    compact_part2 = True

    def request(self, mode, **kwargs):
        if mode=='part2_compact':
            return dict(text='fact|本人介绍自己|本人表达|无|support|简洁回应',seconds=.01,tokens=10)
        if mode=='policy':
            return dict(proposal='listen')
        if mode=='reply':
            return dict(text='我听着，你想说什么都可以。',seconds=.01,tokens=8)
        raise AssertionError(mode)


class Lane:
    def __init__(self):
        self.work = []

    def submit(self, fn, *args):
        f = Future()
        self.work.append((f,fn,args))
        return f

    def finish(self):
        f, fn, args = self.work.pop(0)
        try:
            f.set_result(fn(*args))
        except Exception as exc:
            f.set_exception(exc)


def event(at, text='我现在只想说说。', final=False, part=1):
    key = f'turn-{part:04}-s01'
    return Event(at,'final' if final else 'partial',at*1000,part,dict(
        turn_id=f'turn-{part:04}',evidence={key:dict(modality='text',time_ms=[0,100],detail=text)}))


def new(group):
    return Trial(group,Stub(),Lane())


class ClockTest(unittest.TestCase):
    def test_partial_and_future(self):
        for group in ('S0','S1','S2'):
            t = new(group)
            self.assertIsNone(t.advance(1800,[event(1800)]))
            self.assertEqual(len(t.jobs),int(group=='S2'))
            self.assertIsNone(t.advance(2000,[]))
            self.assertEqual(len(t.jobs),int(group!='S0'))
            with self.assertRaises(ValueError):
                t.advance(2050,[event(2090)])

    def test_semantic_rule(self):
        self.assertFalse(sufficient('我本来是想帮她，但是……'))
        self.assertFalse(sufficient('我觉得'))
        self.assertTrue(sufficient('我真的很难过。'))
        self.assertTrue(sufficient('你能帮我想想办法吗？'))

    def test_latest_only(self):
        t=new('S2')
        for n in range(1,6):
            t.advance(n*100,[event(n*100,f'今天第{n}次感觉有点难过。')])
        self.assertEqual(len(t.pool.work),1)
        self.assertTrue(t.active[1].is_set())
        t.pool.finish()
        t.advance(600,[])
        self.assertEqual(len(t.jobs),2)
        self.assertEqual(t.jobs[-1]['rev'],5)
        self.assertEqual(len(t.pool.work),1)

    def test_guard_after_split(self):
        t=new('S0')
        t.advance(1000,[Event(900,'voice',900000),event(800,final=True)])
        self.assertFalse(t.ready)
        self.assertFalse(t.jobs)
        t.advance(2000,[event(2000,'再等一下。',True,2)])
        self.assertTrue(t.ready)
        self.assertEqual(quote(t.current),'我现在只想说说。再等一下。')
        self.assertEqual(t.sources['turn-0001-s02'],'turn-0002-s01')

    def test_late_prefix_after_final(self):
        t=new('S0')
        t.advance(1800,[event(1700,final=True)])
        prior=t.key
        t.advance(1900,[event(1800,'先前转写。')])
        self.assertEqual(prior,t.key)
        self.assertEqual(t.log[-1]['kind'],'late_input')

    def test_resumed_voice_revokes_job(self):
        t=new('S0')
        t.advance(1500,[event(1500,final=True)])
        t.advance(1650,[Event(1650,'voice',1620000)])
        self.assertFalse(t.ready)
        self.assertTrue(t.active[1].is_set())

    def test_report_counts_failures(self):
        rows=[]
        for i in range(1,13):
            for g,v in zip(('S0','S1','S2'),(3100,2800,2300)):
                fail=g=='S2' and i==7
                rows.append(dict(clip=f'cn-{i:02}',group=g,model='m',kind='recording',valid=not fail,
                                 latency_ms=v,early_cut=False,early=fail,stale=False,missing=False,
                                 reused=False,within_2s=False,requests=3,discarded=0,api_usd=None))
        x=analyse(rows)
        self.assertTrue(x['formal'])
        self.assertTrue(x['groups']['S1']['passed'])
        self.assertFalse(x['groups']['S2']['passed'])
        self.assertEqual(x['groups']['S2']['total'],12)
        self.assertEqual(x['groups']['S2']['valid'],11)
        self.assertIsNone(rows[20]['saved_ms'])

    def test_early_is_not_a_speedup(self):
        t = new('S0')
        t.mark('publish',reused=False)
        out=score(t,[],dict(key=None,decision=dict(reply='早。',reply_source='test',action='listen')),
                  dict(samples=[[300,299]],before=302,after=320,visible=True),900)
        self.assertTrue(out['early'])
        self.assertFalse(out['valid'])
        self.assertFalse(out['within_2s'])


@unittest.skipUnless((P1/'handoff.py').exists() and (P2/'part2/run.py').exists(),'requires Part1 and Part2')
class JointTest(unittest.TestCase):
    def test_completed_draft_is_private_and_only_published_once(self):
        t = new('S2')
        t.advance(100,[event(100)])
        t.pool.finish()
        self.assertIsNone(t.advance(300,[]))
        self.assertIsNotNone(t.draft)
        self.assertFalse(t.closed)
        result=t.advance(600,[event(600,final=True)])
        self.assertEqual(result['decision']['current_text'],'我现在只想说说。')
        self.assertEqual(len(t.jobs),1)
        self.assertEqual(len(t.jobs[0]['calls']),3)
        self.assertIsNone(t.advance(900,[event(900,final=True)]))

    def test_correction_wins_even_if_old_completion_arrives_same_tick(self):
        t=new('S2')
        t.advance(200,[event(200,'你能帮我想想办法吗？')])
        t.pool.finish()
        self.assertIsNone(t.advance(500,[event(500,final=True)]))
        t.pool.finish()
        self.assertEqual(t.advance(650,[])['decision']['action'],'listen')
        self.assertEqual(t.jobs[0]['status'],'discarded')
        self.assertFalse(t.log[-1]['reused'])

    def test_changed_cue_invalidates_same_text(self):
        t=new('S1')
        t.advance(2000,[event(1200)])
        t.pool.finish()
        t.advance(2400,[])
        e=event(2600,final=True)
        e.current['evidence']['turn-0001-s01#loudness']=dict(
            modality='audio',time_ms=[10,100],detail='相对前窗音量变轻')
        self.assertIsNone(t.advance(2600,[e]))
        self.assertEqual(len(t.jobs),2)

    def test_timing_guard(self):
        r=text_record(1,'只是样例。')
        r['causal']=dict(input_through_us=1000000)
        d=dict(version=1,levels=[],passes=[dict(cut_ms=None,through_us=1000000,
            records=[dict(record=r,timing=dict(turn_id='turn-0001',ready_ms=1100))])])
        self.assertEqual(events(d)[0].at,1100)
        d['passes'][0]['records'][0]['timing']['ready_ms']=999
        with self.assertRaises(ValueError):
            events(d)

    def test_same_prefix_input_despite_replaced_suffix(self):
        from part3.common import read
        from part3.timed.events import merge, fingerprint
        root=P1/'results/final_v3/clock_partial'
        if not (root/'original_suffix/turn-0001.json').is_file():
            self.skipTest('缺少上游截断样例')
        keys=[]
        for variant in ('original_suffix','changed_suffix'):
            record=read(root/variant/'turn-0001.json')
            t=read(root/variant/'session.json')
            stream=events(dict(version=1,levels=[],passes=[
                dict(cut_ms=6400,through_us=t['input_through_us'],
                     records=[dict(record=record,timing=t['turns'][0])]),
                dict(cut_ms=None,through_us=7000000,records=[])]))
            self.assertEqual(len(stream),1)
            self.assertGreaterEqual(stream[0].at,6400)
            keys.append(fingerprint(merge([stream[0].current])[0]))
        self.assertEqual(keys[0],keys[1])

    def test_cannot_publish_from_partial_only(self):
        for group in ('S0','S1','S2'):
            t=new(group)
            self.assertIsNone(t.advance(2000,[event(2000)]))
            if t.active:
                t.pool.finish()
            self.assertIsNone(t.advance(5000,[]))
            self.assertFalse(t.closed)

    def test_final_bypasses_next_tick_and_no_pending_duplicate(self):
        t=new('S1')
        t.advance(100,[event(100)])
        t.advance(420,[event(420,final=True)])
        self.assertEqual(t.jobs[0]['started'],420)
        t.pool.finish()
        self.assertTrue(t.advance(2010,[]))
        self.assertEqual(len(t.jobs),1)

    def test_draft_after_reversion_is_never_promoted(self):
        t=new('S2')
        t.advance(100,[event(100)])
        t.pool.finish()
        self.assertIsNone(t.advance(350,[event(200,'我想找人想办法。'),event(350,final=True)]))
        self.assertEqual(t.jobs[0]['status'],'discarded')
        self.assertEqual(t.jobs[1]['trigger'],'final')

    def test_final_safety_overrides_advice(self):
        t=new('S2')
        t.advance(100,[event(100,'你能帮我想想办法吗？')])
        t.pool.finish()
        t.advance(200,[event(200,'我想自杀。',True)])
        t.pool.finish()
        result=t.advance(250,[])
        self.assertEqual(result['decision']['action'],'safety')
        self.assertFalse(t.jobs[-1]['calls'])
