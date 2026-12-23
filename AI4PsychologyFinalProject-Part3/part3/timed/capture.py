"""Build an immutable trace of Part1 availability for controlled 1x replay."""
import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from ..common import save
from ..pipeline import P1
from ..relay import ssh_host

STRESS = P1 / 'results/final_v3/av_hesitation'
SAMPLES = [STRESS / ('exact1800_' + k + '.mp4') for k in ('head_down', 'neutral')]


def collect(video, dest, host, interval, *, prefixes=None):
    import json
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', host) or not 500 <= interval <= 4000:
        raise ValueError('检查 SSH 主机名及采样间隔（500 至 4000 ms）')
    if video.suffix.lower() != '.mp4' or video.stat().st_size > 200_000_000:
        raise ValueError('只接受单段 MP4，最大 200 MB')
    payload = video.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    path = dest / (video.stem + '.json')
    prefix_digest = None
    if prefixes is not None:
        original = (prefixes / path.name).read_bytes()
        prefix_digest = hashlib.sha256(original).hexdigest()
        source = json.loads(original)
        if (source['sha256'] != digest or source['media_name'] != video.name or source.get('tail_ms')
                or source['interval_ms'] != interval or source['version'] != 1):
            raise ValueError('原片与前缀采集记录不一致')
    if path.exists():
        old = json.loads(path.read_text(encoding='utf8'))
        if (old['sha256'] != digest or old['interval_ms'] != interval
                or old.get('prefix_trace_sha256') != prefix_digest):
            raise ValueError('同名素材或间隔有变，请另选输出目录')
        print('复用', path)
        return
    code = Path(__file__).with_name('collect_host.py').read_bytes()
    # Only a byte count and an integer interval enter the shell command.
    cmd = ('cd ~/AI4PsychologyFinalProject-Part1 && exec env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 '
           'GLOG_minloglevel=2 .align/bin/python -B -u -c '
           f"'import sys;exec(sys.stdin.buffer.read({len(code)}))' {interval}")
    if prefixes is not None:
        cmd += ' tail'
    print(f'{video.name} → {host} 的 Part1 临时目录，逐个截点按 1× 回放', flush=True)
    response = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', host, cmd],
                              input=code + payload, stdout=subprocess.PIPE, check=True,
                              timeout=max(1800, 3 * 120 * (120000 // interval + 2)))
    obj = json.loads(response.stdout)
    if prefixes is not None:
        if (obj.get('tail_ms') != 3000 or obj['duration_ms'] != source['duration_ms']
                or obj['levels'] != source['levels'] or len(obj['passes']) != 1):
            raise ValueError('原片的时长或声音记录有变化')
        before = [p for p in source['passes'] if p['cut_ms'] is not None]
        if [p['cut_ms'] for p in before] != list(range(interval, obj['duration_ms'], interval)):
            raise ValueError('缺少原始前缀')
        obj['passes'] = before + obj['passes']
        obj['prefix_trace_sha256'] = prefix_digest
    obj.update(version=1, sha256=digest, media_name=video.name, host=host)
    save(path, obj)
    print('已保存', path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--stress', action='store_true', help='仅限仓库两段公开停顿样例')
    g.add_argument('--video', type=Path, nargs='+')
    p.add_argument('--allow-transfer', action='store_true', help='已获得授权将所选视频临时传给 SSH 服务器')
    p.add_argument('--host', help='仅覆盖本次采集使用的 SSH 主机别名')
    p.add_argument('--interval', type=int, default=1000)
    p.add_argument('--tail-from', type=Path, help='复用该目录的原始前缀，仅重跑片尾接 3 秒模拟静默的完整采集')
    p.add_argument('--out', type=Path, default=Path('private/timed/inputs'))
    a = p.parse_args()
    if a.video and not a.allow_transfer:
        p.error('自录视频需先确认传输与处理授权，添加 --allow-transfer')
    for path in SAMPLES if a.stress else a.video:
        collect(path, a.out, a.host or ssh_host(), a.interval, prefixes=a.tail_from)


if __name__ == '__main__':
    main()
