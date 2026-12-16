from unittest import TestCase,skipUnless
from tempfile import TemporaryDirectory
from part3.common import Path,save,read
from part3.watch import process
from part3.bridge import ROOT

@skipUnless((ROOT/'handoff.py').exists(),'requires Part1 handoff')
class TestExchange(TestCase):
    def test_watch(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            d=root/'turn-0001'
            p1=read('examples/turn-0001.json')
            p2=read('examples/part2-turn-0001.json')
            save(d/'part1.json',p1)
            self.assertEqual(process(root),0)
            save(d/'part2.json',p2)
            p1['endpoint']['state']='partial'
            save(d/'part1.json',p1)
            self.assertEqual(process(root),0)
            self.assertFalse((d/'part3.json').exists())
            p1['endpoint']['state']='predicted_end'
            save(d/'part1.json',p1)
            self.assertEqual(process(root),1)
            self.assertEqual(process(root),0)
            self.assertEqual(read(d/'part3.json')['action'],'explore')
            d2=root/'turn-0002'
            p1['turn_id']='turn-0002'
            p1['clauses']=p1['clauses'][:1]
            p1['clauses'][0]['text']='我现在只想让你听听。'
            p1['handoff']={}
            p1['acoustic']={}
            p1['clauses'][0]['segment_id']='turn-0002-s01'
            save(d2/'part1.json',p1)
            p2.update(turn_id='turn-0002',based_on_turn=read(d/'part3.json')['to_part2']['based_on_turn'])
            save(d2/'part2.json',p2)
            self.assertEqual(process(root),1)
            self.assertEqual(read(d2/'part3.json')['action'],'listen')
            self.assertEqual(len(read(root/'state.json')['history']),4)
