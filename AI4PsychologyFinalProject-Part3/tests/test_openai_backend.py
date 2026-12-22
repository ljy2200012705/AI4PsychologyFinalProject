"""Exercise the real state machine with an in-memory Chat Completions transport."""
import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from part3 import pipeline
from part3.chain_ui import render, submit_turn
from part3.common import dumps, read
from part3.loop import respond, text_turn
from part3.openai_backend import ENDPOINT, OpenAIWorker


def completion(content, finish='stop'):
    text = content if isinstance(content, str) else dumps(content)
    return io.BytesIO(dumps(dict(choices=[dict(finish_reason=finish, message=dict(content=text))],
                                 usage=dict(completion_tokens=12))).encode())


def delta(mode='support'):
    return dict(known=[], focus=None, hypotheses=[], retract=[], keep_active=[],
                direction=dict(mode=mode, text='听本人表达', refs=['turn-0001-s01']))


class MockTransport(unittest.TestCase):
    def setUp(self):
        self.key = 'placeholder-for-mocked-transport'
        self.worker = OpenAIWorker(self.key, 'gpt-5.4-mini')
        self.http = self.worker._http.open = Mock(side_effect=AssertionError('unexpected API call'))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'test'
        self.record = pipeline.text_record(1, '我想找个人说说。')

    def payloads(self):
        bodies = []
        for call in self.http.call_args_list:
            req, = call.args
            self.assertEqual(req.full_url, ENDPOINT)
            self.assertEqual(req.get_method(), 'POST')
            self.assertEqual(req.get_header('Authorization'), 'Bearer ' + self.key)
            self.assertFalse(any(k.lower() == 'authorization' for k in req.headers))
            self.assertNotIn(self.key.encode(), req.data)
            self.assertGreater(call.kwargs['timeout'], 0)
            body = json.loads(req.data)
            self.assertIs(body['store'], False)
            self.assertEqual(body['model'], self.worker.model)
            bodies.append(body)
        return bodies


class OpenAIBackendTests(MockTransport):
    def test_vault_used_only_for_openai_and_env_wins(self):
        from argparse import ArgumentParser, Namespace
        from part3.openai_backend import openai_from_args
        opts = Namespace(openai=False, openai_model=None)
        with patch.dict(os.environ, {'OPENAI_API_KEY': ''}), \
                patch('part3.openai_backend.read_local_key',return_value=self.key) as vault, \
                patch('getpass.getpass',side_effect=AssertionError('unexpected prompt')):
            self.assertIsNone(openai_from_args(ArgumentParser(),opts))
            vault.assert_not_called()
            opts.openai = True
            worker = openai_from_args(ArgumentParser(),opts)
            self.assertEqual(worker._key,self.key)
            worker.close()
            self.assertIsNone(worker._key)
            self.assertEqual(OpenAIWorker()._key,self.key)
            vault.reset_mock()
            os.environ['OPENAI_API_KEY']='environment-placeholder'
            self.assertEqual(OpenAIWorker()._key,'environment-placeholder')
            self.assertEqual(OpenAIWorker(self.key)._key,self.key)
            vault.assert_not_called()

    @unittest.skipUnless(os.name=='nt', 'Windows Credential Manager only')
    def test_wincred_roundtrip_isolated_target(self):
        from part3 import openai_key
        from uuid import uuid4
        target = openai_key.TARGET + '-test-' + uuid4().hex
        with patch.object(openai_key,'TARGET',target):
            self.assertIsNone(openai_key.read_local_key())
            try:
                for _ in range(2):
                    value = 'sk-' + uuid4().hex
                    openai_key.save_local_key(value)
                    self.assertEqual(openai_key.read_local_key(),value)
                with self.assertRaises(ValueError):
                    openai_key.save_local_key('invalid key')
                self.assertEqual(openai_key.read_local_key(),value)
            finally:
                openai_key.remove_local_key()
            self.assertIsNone(openai_key.read_local_key())

    def test_config_and_conflicting_modes(self):
        with patch.dict(os.environ, {'OPENAI_API_KEY': '', 'PART2_API_KEY': self.key}), \
                patch('part3.openai_backend.read_local_key',return_value=None):
            with self.assertRaisesRegex(ValueError, 'OPENAI_API_KEY'):
                OpenAIWorker()
        for key in ('', 'two\nlines', 'x y'):
            with self.assertRaises(ValueError):
                OpenAIWorker(key)
        with self.assertRaises(ValueError):
            OpenAIWorker(self.key, self.key)
        for flags in (['--openai','--gpu','0'], ['--api','--openai'], ['--openai-model','x']):
            with patch.object(sys, 'argv', ['pipeline','--demo','--session',str(self.root),*flags]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_:
                pipeline.main()
            self.assertEqual(exit_.exception.code, 2)

    def test_api_failures_are_sanitized_without_network_retry(self):
        for error in (HTTPError(ENDPOINT,401,self.key,{},io.BytesIO(self.key.encode())),
                      HTTPError(ENDPOINT,429,self.key,{},io.BytesIO(self.key.encode())),
                      TimeoutError(self.key), io.BytesIO(b'invalid JSON'), completion('x','length'),
                      completion(self.key), completion({'action':'unknown'})):
            self.http.side_effect = [error]
            with self.assertRaises(RuntimeError) as e:
                self.worker.request('policy',data={'text':'今天刚搬家。'})
            self.assertNotIn(self.key,str(e.exception))
        self.assertEqual(self.http.call_count, 7)

    def test_manual_snapshot(self):
        self.http.side_effect = [completion({'action':'REFLECT'}), completion('嗯，我在听。')]
        _, out = respond({}, text_turn('demo','turn-0001','我只想说两句。'), {}, self.worker)
        self.assertEqual(out['proposed_strategy'],'REFLECT')
        self.assertEqual(out['reply_source'],'model')
        self.assertEqual(len(self.payloads()),2)

    def test_no_consent_no_network(self):
        with self.assertRaisesRegex(ValueError,'允许发送'):
            submit_turn(self.worker,'a'*32,'我今天有点累。',None,'',False)
        self.http.assert_not_called()


@unittest.skipUnless((pipeline.P1/'handoff.py').is_file() and (pipeline.P2/'part2/run.py').is_file(),
                     'requires upstream checkouts')
class OpenAIChainTests(MockTransport):
    def test_five_turn_cli_without_gpu(self):
        pipeline.upstream()
        from part2.demo import EXAMPLES
        actions = ['listen','explore','explore','listen','suggest']
        replies = ['夜里总醒，这段时间确实挺累的。',
                   '说到该在医院，你最放不下的是什么？',
                   '那天没能回去，你最想说的是什么？',
                   '嗯，你很想她。', '要不要先一起列一下这几天落下了哪些课？']
        self.http.side_effect = [v for d,a,r in zip(EXAMPLES,actions,replies)
                                 for v in (completion(d),completion(dict(action=a)),completion(r))]
        with patch.object(sys,'argv',['pipeline','--demo','--openai','--session',str(self.root)]), \
                patch.dict(os.environ,{'OPENAI_API_KEY':self.key,'PART2_CHAT_URL':'https://invalid.example'}), \
                patch('part3.openai_backend.build_opener',return_value=self.worker._http), \
                patch('part3.relay.Worker',side_effect=AssertionError('no GPU')), \
                redirect_stdout(io.StringIO()) as stdout:
            pipeline.main()
        traces = [read(f) for f in sorted((self.root/'turns').glob('*.json'))]
        self.assertEqual([t['part3']['action'] for t in traces],actions)
        self.assertEqual([t['part3']['reply'] for t in traces],replies)
        self.assertEqual([t['previous_reply'] for t in traces],[None,*replies[:-1]])
        self.assertTrue(all(t['engine']=='openai' and not t['state_after']['gpu_mode'] for t in traces))
        self.assertIn('OpenAI · gpt-5.4-mini',render(traces))
        self.assertNotIn('Qwen3-8B',render(traces))
        self.assertNotIn('probabilities',traces[0]['part3']['policy'])
        self.assertNotIn(self.key,stdout.getvalue())
        summaries = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertTrue(all(r['engine']=='openai' and r['reply_source']=='model' for r in summaries))
        for f in self.root.rglob('*.json'):
            self.assertNotIn(self.key,f.read_text(encoding='utf-8'))
        bodies = self.payloads()
        self.assertEqual(len(bodies),15)
        self.assertEqual(bodies[0]['response_format']['type'],'json_object')
        self.assertTrue(bodies[1]['response_format']['json_schema']['strict'])
        self.assertNotIn('response_format',bodies[2])
        self.assertIn(replies[0],bodies[3]['messages'][1]['content'])
        self.assertNotIn('turn-0002-s02#vision',bodies[5]['messages'][1]['content'])

    def test_retries_fallback_cache_and_model_isolation(self):
        self.http.side_effect = [completion('not json'),completion(delta()),completion({'action':'suggest'}),
                                 completion('你应该马上找人谈谈。')]
        trace = pipeline.run_turn(self.record,self.root,worker=self.worker)
        self.assertEqual(len(trace['part2_calls']),2)
        self.assertEqual(trace['part3']['action'],'listen')
        self.assertEqual(trace['part3']['reply_source'],'template')
        self.assertTrue(pipeline.run_turn(self.record,self.root,worker=self.worker)['duplicate'])
        with self.assertRaisesRegex(ValueError,'模型配置'):
            pipeline.run_turn(self.record,self.root,worker=OpenAIWorker(self.key,'another-model'))
        self.assertEqual(self.http.call_count,4)

    def test_partial_and_safety_bypass_network(self):
        self.record['endpoint']['state']='partial'
        for rec, expected in [(self.record,'wait'),(pipeline.text_record(1,'我现在想伤害自己。'),'safety')]:
            self.assertEqual(pipeline.run_turn(rec,self.root,worker=self.worker)['part3']['action'],expected)
        self.http.assert_not_called()

    def test_retry_after_policy_error_reuses_verified_state(self):
        self.http.side_effect = [completion(delta()),TimeoutError(),
                                 completion({'action':'listen'}),completion('嗯，我在听。')]
        with self.assertRaises(RuntimeError):
            pipeline.run_turn(self.record,self.root,worker=self.worker)
        self.assertFalse((self.root/'state.json').exists())
        with self.assertRaisesRegex(ValueError,'新建会话'):
            pipeline.run_turn(self.record,self.root,engine='example')
        tr = pipeline.run_turn(self.record,self.root,worker=self.worker)
        self.assertEqual(tr['part3']['reply_source'],'model')
        self.assertEqual(self.http.call_count,4)
