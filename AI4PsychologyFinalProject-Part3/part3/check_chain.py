"""Joint smoke checks with real Part1 exports and Part2's fictional example inputs."""
from .pipeline import upstream, run_turn, P1, P2, text_record
from .common import read, save, Path, dumps
import time

def live_check(worker,root):
    upstream()
    if root.exists() and any(root.iterdir()):
        raise ValueError('请指定新的 --out 目录，避免把缓存计作本次模型推理')
    from part2.demo import example_record
    base=P1/'results/final_v3'
    cases={'quieter':[base/'replay/speaker1_quieter/turn-0001.json'],
           'hospital':[example_record(i) for i in range(1,6)],
           'pause':[base/'replay/speaker1_pause_1200/turn-0001.json'],
           'no_face':[base/'replay/speaker1_no_face/turn-0001.json'],
           'neutral':sorted((base/'av_hesitation/exact_control_neutral_adaptive').glob('turn-*.json'))}
    assert len(cases['neutral'])==2
    cases['stop']=[text_record(1,'谢谢，我今天想先聊到这里。')]
    rows=[]
    for name,records in cases.items():
        assert records,name
        previous=None
        for r in records:
            start=time.monotonic()
            print('RUN',name,r.name if isinstance(r,Path) else r['turn_id'],flush=True)
            try:
                trace=run_turn(r,root/name,worker=worker)
                out=trace['part3']
                stored=read(root/name/'part2'/f"{trace['turn_id']}.json")
                assert stored['previous_reply']==previous==trace['previous_reply']
                previous=out['reply']
                assert previous and out['action']!='wait'
                if name=='hospital' and trace['turn_id'] in ('turn-0004','turn-0005'):
                    assert out['action']==('listen' if trace['turn_id']=='turn-0004' else 'suggest')
                if name=='stop':
                    assert out['action']=='stop'
                else:
                    assert out['policy']['adapter'] in ('D_state', 'F1_43')
                assert run_turn(r,root/name,worker=worker)['duplicate']
                row=dict(case=name,turn=trace['turn_id'],text=out['current_text'],mode=out['mode'],
                         proposal=out['policy'].get('proposal'),action=out['action'],source=out['reply_source'],
                         reply=out['reply'],attempts=len(trace['part2_calls']),seconds=round(time.monotonic()-start,2))
            except Exception as e:
                row=dict(case=name,error=repr(e))
            print(dumps(row),flush=True)
            rows.append(row)
            save(root/'summary.json',rows)
            if 'error' in row or out['next']=='end':
                break
    if len(rows)!=11 or any('error' in row for row in rows):
        raise RuntimeError('存在未通过的会话，请查 summary.json')

class LocalGpuWorker:
    compact_part2 = True
    def __init__(self, gpu):
        import json, os, subprocess, sys
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1')
        if ',' in str(gpu):
            env['PART3_DEVICE_MAP'] = 'auto'
        self._json = json
        self.proc = subprocess.Popen(
            [sys.executable, '-u', '-m', 'part3.relay_gpu'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', env=env
        )
    def request(self, mode, **kwargs):
        self.proc.stdin.write(dumps(dict(mode=mode, **kwargs)) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('Local relay_gpu exited unexpectedly')
        res = self._json.loads(line)
        if 'error' in res:
            raise RuntimeError(res['error'])
        return res
    def close(self):
        import subprocess
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.terminate()

if __name__=='__main__':
    import argparse
    from .relay import Worker
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',required=True,help='GPU index (or comma-separated indices with --local)')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--local',action='store_true',help='Run relay_gpu subprocess directly on current host')
    a=parser.parse_args()
    worker=LocalGpuWorker(a.gpu) if a.local else Worker(int(a.gpu))
    try:
        live_check(worker,a.out)
    finally:
        worker.close()
