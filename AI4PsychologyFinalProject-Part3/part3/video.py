"""Opt-in video file replay through Part1 on psych-gpu, then local Part2/Part3 orchestration."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
from .common import save,read,dumps
from .pipeline import run_turn,upstream
from .relay import Worker

# Run only this fixed program remotely. No user filename or shell input is interpolated.
ALIGN = """
import json,shutil,subprocess,sys,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory(dir='.') as tmp:
    media=Path(tmp)/'source.mp4'
    out=Path(tmp)/'output'
    with media.open('wb') as f:
        shutil.copyfileobj(sys.stdin.buffer,f)
    cmd=[sys.executable,'-s','align.py','run',str(media),'--output',str(out)]
    subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=sys.stderr,check=True)
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    print(json.dumps({'session': read(out/'session.json'),
                      'turns': [read(f) for f in sorted(out.glob('turn-*.json'))]}))
"""


def align(video,session):
    session=Path(session)
    video=Path(video)
    if video.suffix.lower()!='.mp4' or not video.is_file():
        raise ValueError('请指定视频文件 .mp4')
    run=upstream()
    with video.open('rb') as fd:
        digest=hashlib.file_digest(fd,'sha256').hexdigest()
    index=session/'part1'/'session.json'
    if index.exists():
        manifest=read(index)
        if manifest['sha256']!=digest:
            raise ValueError('视频不同，请使用新的会话目录')
        return [read(index.parent/f'turn-{i+1:04d}.json') for i in range(manifest['count'])]
    if (session/'state.json').exists():
        raise ValueError('会话内已有其他输入，请使用新的会话目录')
    command=('cd ~/AI4PsychologyFinalProject-Part1 && '
             'exec env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .align/bin/python -s -c '+shlex.quote(ALIGN))
    print('将指定视频经 SSH 传给 psych-gpu 上的 Part1，临时处理后返回轮次。',flush=True)
    start=time.monotonic()
    with video.open('rb') as fd:
        result=subprocess.run(['ssh','-T','-o','BatchMode=yes','psych-gpu',command],stdin=fd,
                              stdout=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError('服务器上的第一部分未完成。请查看上方 align.py 或 SSH 的错误信息。')
    batch=json.loads(result.stdout)
    records=batch['turns']
    if not records:
        raise ValueError('第一部分没有检测到发言，未调用后续模型')
    for i,record in enumerate(records,1):
        if run.read_turn(record)['turn_id']!=f'turn-{i:04d}':
            raise ValueError('视频转写轮次不连续')
        save(index.parent/f'turn-{i:04d}.json',record)
    save(index,dict(sha256=digest,seconds=round(time.monotonic()-start,2),
                    count=len(records),session=batch['session']))
    return records


def process_video(video,session,worker):
    session=Path(session)
    rows=[]
    for rec in align(video,session):
        start=time.monotonic()
        trace=run_turn(rec,session,worker=worker)
        out=trace['part3']
        row=dict(turn=trace['turn_id'],endpoint=rec['endpoint']['state'],text=out.get('current_text'),
                 mode=out.get('mode'),action=out['action'],reply=out['reply'],source=out.get('reply_source'),
                 attempts=len(trace.get('part2_calls',[])),seconds=round(time.monotonic()-start,2),
                 duplicate=trace.get('duplicate',False))
        print(dumps(row),flush=True)
        rows.append(row)
        if out['next']=='end' or out.get('reason')=='partial':
            break
    if not (session/'summary.json').exists() or not all(r['duplicate'] for r in rows):
        save(session/'summary.json',rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description='将指定 MP4 经 SSH 交给 psych-gpu 执行第一部分，再运行第二、三部分')
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--session',type=Path,required=True)
    from .openai_backend import add_openai,openai_from_args
    backend=parser.add_mutually_exclusive_group(required=True)
    backend.add_argument('--gpu',type=int)
    add_openai(parser,backend)
    args=parser.parse_args()
    worker=openai_from_args(parser,args) or Worker(args.gpu)
    try:
        process_video(args.input,args.session,worker)
    finally:
        worker.close()


if __name__=='__main__':
    main()
