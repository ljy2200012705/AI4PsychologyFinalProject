"""Offline routing and credential isolation for the mixed inference path."""
import argparse
import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from part3 import pipeline
from part3.chain_ui import render
from part3.openai_backend import ASTRA_MODEL, ENDPOINT, OpenAIWorker, Part3OpenAI, openai_from_args


def answer(text, model=ASTRA_MODEL):
    return dict(model=model,choices=[dict(finish_reason='stop',message=dict(content=text))],
                usage=dict(prompt_tokens=12,completion_tokens=7))


class Routing(unittest.TestCase):
    def setUp(self):
        self.secret='placeholder-unit-test-key'
        self.api=OpenAIWorker(self.secret, ASTRA_MODEL)
        self.qwen=Mock()
        self.worker=Part3OpenAI(self.qwen,self.api)
        self.addCleanup(self.worker.close)

    def test_only_verified_context_sent(self):
        with patch.object(self.api,'_send',return_value=answer('{"action":"listen"}')) as send:
            self.worker.request('part2_compact',messages=[])
            self.worker.request('part2',messages=[])
            send.assert_not_called()
            got=self.worker.request('policy',data={'text':'你好','filename':'hidden-video.mp4','label':'hidden-data'})
            self.assertEqual(got['served_model'],ASTRA_MODEL)
            req=send.call_args.args[0]
            self.assertEqual(req.full_url,ENDPOINT)
            self.assertNotIn(b'hidden-',req.data)
            self.assertNotIn(self.secret.encode(),req.data)
            self.assertFalse(json.loads(req.data)['store'])
            self.assertEqual(self.qwen.request.call_count,2)
            send.return_value=answer('你好','different-model')
            with self.assertRaisesRegex(RuntimeError,'不一致'):
                self.worker.request('reply',messages=[])
            self.assertEqual(self.qwen.request.call_count,2)

    def test_mutually_exclusive(self):
        for opts in (dict(gpu=None),dict(openai=True),dict(api=True)):
            params=dict(gpu=0,openai=False,api=False,part3_openai=True,openai_model=None)
            params.update(opts)
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                openai_from_args(argparse.ArgumentParser(), argparse.Namespace(**params))

    def test_persistent_http_does_not_follow_redirect(self):
        client=Mock()
        self.api._client=client
        client.post.return_value.status_code=302
        with self.assertRaisesRegex(RuntimeError,'302'):
            self.worker.request('reply',messages=[])
        self.assertEqual(client.post.call_count,1)
        self.qwen.request.assert_not_called()

    @unittest.skipUnless((pipeline.P1/'handoff.py').is_file() and (pipeline.P2/'part2/run.py').is_file(),
                         'requires upstream checkouts')
    def test_history_and_engine_binding(self):
        self.qwen.request.return_value=dict(text='fact|刚开学|开学|无|support|倾听',tokens=9,seconds=0.1)
        source=pipeline.text_record(1,'我刚开学，想说说话。')
        with TemporaryDirectory() as tmp, patch.object(self.api,'_send') as send:
            send.side_effect=[answer('{"action":"listen"}'),answer('刚开学，你想说什么我都愿意听。')]
            trace=pipeline.run_turn(source,Path(tmp),worker=self.worker)
            self.assertEqual(trace['engine'],'qwen_openai')
            self.assertTrue(trace['state_after']['gpu_mode'])
            self.assertEqual(trace['part3']['reply_api']['served_model'],ASTRA_MODEL)
            self.assertIn(ASTRA_MODEL,render([trace]))
            self.assertNotIn(self.secret,json.dumps(trace))
            self.assertTrue(pipeline.run_turn(source,Path(tmp),worker=self.worker)['duplicate'])
            with self.assertRaisesRegex(ValueError,'新建会话'):
                pipeline.run_turn(source,Path(tmp),worker=self.api)
            self.assertEqual(send.call_count,2)
            self.assertEqual(self.qwen.request.call_count,1)
