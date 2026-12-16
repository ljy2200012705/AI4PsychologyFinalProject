import copy, csv, json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from part3 import blind, bridge, recordings
from part3.metrics import classify,latency
from part3.common import LABELS,rows,read,save,dumps
from part3.prompt import selector, generator
from part3.evaluate import infer, summarize
from part3.prepare import cues

class Fake:
    def __init__(self):
        self.n=0
    def predict(self,xs,g):
        return [[.98,.01,.01] if g!='C' else [.02,.06,.92] for x in xs]
    def replies(self,pairs):
        self.n+=len(pairs)
        return ['示例'+l for x,l in pairs]

class Tests(unittest.TestCase):
    def setUp(self):
        self.x=bridge.simulated(read('examples/part2.json'))
        self.demo=rows('examples/rehearsal.jsonl')
    def test_strategy_isolated(self):
        x=self.x
        self.assertTrue(x['observations'])
        x['label']='COLLABORATE';x['understanding']['focus']='SECRET'
        a=dumps(selector(x,False))
        b=dumps(selector(x,True))
        self.assertNotIn('1200',a);self.assertIn('1200',b)
        for t in [a,b,dumps(generator(x,'REFLECT'))]:
            self.assertNotIn('SECRET',t);self.assertNotIn('COLLABORATE',t)
        self.assertNotIn('停顿',dumps(generator(x,'CLARIFY')))
    def test_safety(self):
        for text in ('我现在想自杀','我打算伤害自己','我不想活了'):
            self.assertEqual(bridge.finish({'current_text':text},False)['status'],'safety')
        self.assertFalse(bridge.safety('我就是想她了。'))
    def test_unconfirmed(self):
        self.assertFalse(bridge.inputs({'understanding':{'confirmed_needs':['偷偷推断的自责']}},'我低头看了看')['understanding']['confirmed_needs'])
    def test_cues(self):
        self.assertEqual(cues('He may feel guilty. He is looking down.'),['视线向下'])
        self.assertEqual(cues('She is not smiling. He could be crying.'),[])
    def test_fairness(self):
        fake=Fake()
        xs=[self.x,self.demo[0]]
        rs=infer(fake,xs)
        self.assertEqual(fake.n,4)
        a,b,c=rs[0]['groups'].values()
        self.assertEqual(b['prompt_sha256'],c['prompt_sha256'])
        self.assertNotEqual(a['prompt_sha256'],b['prompt_sha256'])
        self.assertFalse(a['evidence_ids'])
        self.assertEqual(a['reply'],b['reply'])
        self.assertIsNone(rs[1]['groups']['B']['select_ms'])
        self.assertEqual(summarize(xs,rs,1)['all']['BC_changes'],2)
    def test_metrics(self):
        r=classify(LABELS,[LABELS[0]]*3)
        self.assertAlmostEqual(r['macro_f1'],1/6)
        self.assertEqual(r['matrix'][1][0],1)
        self.assertEqual(latency([None,1,2,5])['p90'],5)
    def test_rehearsal(self):
        tasks=read('examples/roles.json')
        self.assertEqual(list(Counter(t['design_label'] for t in tasks).values()),[4]*3)
        self.assertEqual(len(set((t['condition'],t['design_label']) for t in tasks)),12)
        self.assertTrue(all('label' not in r for r in self.demo))
    def test_ballots(self):
        rs=infer(Fake(),self.demo)
        with TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(ValueError):
                blind.make(self.demo,rs,p,False)
            blind.make(self.demo,rs,p,True)
            self.assertEqual(len(list(p.glob('actor-*.html'))),3)
            for f in p.glob('actor-*.html'):
                self.assertNotIn('design_label',f.read_text(encoding='utf8'))
                self.assertNotIn('"order":',f.read_text(encoding='utf8'))
            keys=read(p/'key.json')['key']
            self.assertEqual(len(keys),24)
            votes=[dict(code=k,fit='tie',heard='left',error='neither') for k in keys]
            save(p/'test.json',votes)
            r=blind.tally(p,[p/'test.json'])
            self.assertEqual(r['AB']['fit']['tie'],12)
            self.assertEqual(r['BC']['error']['neither'],12)
            with self.assertRaises(ValueError):
                blind.tally(p,[p/'test.json',p/'test.json'])
    def test_missing_records(self):
        with TemporaryDirectory() as d:
            recordings.build(d,True)
            with self.assertRaises(ValueError):
                recordings.build(d)
    @unittest.skipUnless((bridge.ROOT/'handoff.py').exists(),'Part1 clone needed')
    def test_bridge(self):
        f=bridge.ROOT/'results/final_v3/replay/speaker1_quieter/turn-0001.json'
        r=read(f)
        x=bridge.from_part1(r)
        self.assertEqual(x['status'],'ready')
        self.assertIn('音量变轻',x['observations'][0]['cues'])
        with self.assertRaises(ValueError):
            bridge.from_part1(r,{'turn_id':'other'})
        r['endpoint']['state']='partial'
        self.assertEqual(bridge.from_part1(r)['status'],'wait')
        self.assertEqual(bridge.from_part1(r,offline=True)['status'],'ready')
        tampered=copy.deepcopy(r)
        tampered['clauses'][1]['available']['audio']=False
        self.assertEqual(bridge.from_part1(tampered)['observations'],[])
        r['clauses'][1]['nonverbal_summary']['evidence'][0]['segment_id']='invalid'
        self.assertEqual(bridge.from_part1(r)['observations'],[])
    @unittest.skipUnless(Path('data/test.jsonl').exists(),'run prepare for data checks')
    def test_splits(self):
        a,b,c=[rows('data/'+k+'.jsonl') for k in ['train','val','test']]
        self.assertEqual(len(c),239)
        self.assertEqual(sum(bool(x['observations']) for x in c),25)
        group=lambda xs:{x['id'].rsplit('-',1)[0] for x in xs}
        self.assertFalse(group(a)&group(b)|group(a)&group(c)|group(b)&group(c))
        for x in a+b+c:
            self.assertNotIn('reference',x)
            self.assertNotIn('situation',x)
        self.assertEqual(len(rows('data/audit.jsonl')),90)

if __name__=='__main__':
    unittest.main()
