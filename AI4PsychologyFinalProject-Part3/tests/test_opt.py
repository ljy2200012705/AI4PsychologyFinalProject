"""Unit tests for plain-spoken anti-metaphor guard, colloquial intent fallback, and compact Part2 compiler."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from part3.official import BAD_OR_POETIC_RE, decide, inspect_packet
from part3.pipeline import run_turn, text_record


class OptimizationTests(unittest.TestCase):
    def test_anti_poetic_and_preachy_filter(self):
        for poetic in (
            '你想她的感觉，像一阵风，轻轻拂过心上。',
            '这种想念，是心里空了一块。',
            '乌云总会过去，这里永远是你的港湾。',
            '你其实是在自责那天没回去。',
        ):
            self.assertIsNotNone(BAD_OR_POETIC_RE.search(poetic), poetic)
        for plain in (
            '你想着她的样子，大概就是那种说不出口的牵挂吧。',
            '你这样夜里总醒，确实挺难受的。',
            '要不要先看看哪几门课作业最多？我可以陪你一块理清楚。',
        ):
            self.assertIsNone(BAD_OR_POETIC_RE.search(plain), plain)

    def test_colloquial_intent_decisions(self):
        plan_dir = {'mode': 'plan', 'text': '商量第一步'}
        verify_dir = {'mode': 'verify', 'text': '核实想法'}
        # Colloquial decline -> listen
        self.assertEqual(decide('道理我都懂，先别给我出主意了，只想有人听我说两句。', plan_dir, {}, 'suggest', [])[0], 'listen')
        # Post-permission agreement -> suggest (no redundant permission)
        self.assertEqual(decide('好呀，我愿意试试。', verify_dir, {'action': 'permission'}, 'permission', [])[0], 'suggest')
        # Post-permission without agreement -> pause repeated permission
        self.assertEqual(decide('我还在犹豫。', plan_dir, {'action': 'permission'}, 'permission', [])[0], 'listen')

    def test_compact_part2_slot_compiler_passes_upstream_contract(self):
        class CompactMockWorker:
            compact_part2 = True
            def request(self, mode, **kwargs):
                if mode == 'part2_compact':
                    return {'text': 'feeling | 夜里总醒想找人聊 | 妈妈住院后的牵挂 | 无 | explore | 了解最放不下的具体事情',
                            'tokens': 24, 'seconds': 0.1}
                if mode == 'policy':
                    return {'proposal': 'explore', 'probabilities': {'listen': 0.1, 'explore': 0.8, 'permission': 0.05, 'suggest': 0.05},
                            'adapter': 'D_state', 'sha256': 'mock', 'seconds': 0.02}
                if mode == 'reply':
                    return {'text': '说到这件事，你心里最放不下的是哪一点？',
                            'candidates': ['像一阵风拂过心上？', '说到这件事，你心里最放不下的是哪一点？'],
                            'tokens': 18, 'seconds': 0.1}
                raise AssertionError(mode)

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'sess'
            tr = run_turn(text_record(1, '妈妈住院两周了，我夜里总醒。'), root, worker=CompactMockWorker())
            self.assertEqual(len(tr['part2_calls']), 1)
            self.assertTrue(tr['part2_calls'][0].get('compact_slot'))
            inspect_packet(tr['part2'], 'turn-0001', tr['part1'])
            self.assertEqual(tr['part3']['action'], 'explore')
            self.assertEqual(tr['part3']['reply_source'], 'model')
            self.assertEqual(tr['part3']['reply'], '说到这件事，你心里最放不下的是哪一点？')


if __name__ == '__main__':
    unittest.main()
