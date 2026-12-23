"""Build a local, self-contained gallery from the original muxed CH-SIMS excerpts.

One source MP4 per entry. No demux, editing, concatenation or ASR text rewrite.
Only full-file snapshots are used for offline illustration. Never commits partial
turns into a live dialogue or feeds these results into the timed benchmark.
"""
import argparse
import base64
from hashlib import sha256
from pathlib import Path
from threading import Event

from ..common import dumps, read, save
from ..pipeline import upstream
from .events import merge, quote
from .inference import infer, validate
from .qwen import ReplayWorker

SOURCE = 'https://huggingface.co/datasets/THUIAR/MMLA-Datasets/tree/ff135d32adaac2c3d5b0268e88a7ce6af200f544/CH-SIMSv2.0'
# Title and viewing notes are never passed to the model.
CASES = [
    ('video_0011_0017', '担心日子难过', '留意“我是怕”之后的语气变化。'),
    ('test7_00006', '看到四位数', '观察说话人低头的动作。“好多天以前”说的是上次看到四位数的时间。'),
    ('video_0020_0006', '报名物理竞赛', '说完“物理小组”后停了一下，接着才说出后半句。'),
    ('video_0038_0015', '说起加班', '留意说到“整天就让你加班”时的低头动作。'),
    ('video_0022_0019', '记忆里的温暖', '两次停顿把回忆分成三段。这段原片没有内嵌字幕，可对照下方转写。'),
]


def clip(root, name, title, note):
    video = (root / 'media' / (name + '.mp4')).read_bytes()
    trace = read(root / 'inputs' / (name + '.json'))
    digest = sha256(video).hexdigest()
    if digest != trace['sha256'] or trace['media_name'] != name + '.mp4':
        raise ValueError(f'{name} 音视频与识别记录不匹配')
    full, = [p for p in trace['passes'] if p['cut_ms'] is None]
    entries = [item['record'] for item in full['records']]
    if not entries or any(e['causal']['input_through_us'] > full['through_us'] for e in entries):
        raise ValueError(f'{name} 缺少可验证的原片记录')
    current, _ = merge([upstream().read_turn(e) for e in entries])
    sentences = [dict(begin=v['time_ms'][0], end=v['time_ms'][1], text=v['detail'])
                 for v in current['evidence'].values() if v['modality']=='text']
    if not sentences:
        raise ValueError('缺少原声转写')
    cues = [v['detail'] for v in current['evidence'].values() if v['modality']!='text']
    return current, dict(id=name, title=title, note=note, duration=trace['duration_ms'], digest=digest,
                         sentences=sentences, cues=cues, data=base64.b64encode(video).decode('ascii'))


def build(root, worker=None, cases=CASES):
    cards = []
    for entry in cases:
        current, card = clip(root, *entry)
        cache = root/'responses'/(entry[0]+'.json')
        if worker and not cache.exists():
            calls = []
            result = infer(worker, current, '', Event(), calls)
            validate(result, current)
            save(cache, dict(result=result, calls=calls, sha256=card['digest'], model=worker.model))
        if cache.exists():
            saved = read(cache)
            if saved['sha256'] != card['digest']:
                raise ValueError('回复来源与当前视频不匹配')
            validate(saved['result'], current)
            d = saved['result']['decision']
            card['response'] = dict(text=d['reply'], action=d['action'], model=saved['model'],
                                    origin=d['reply_source'])
            if card['id'] == 'test7_00006' and '出现好几天' in d['reply']:
                card['response']['review'] = '这条回复误解了时间关系，把“上次看到是在好多天以前”听成了“连续出现了好几天”。'
        print(entry[0], quote(current), '→',card.get('response',{}).get('text',''), flush=True)
        cards.append(card)
    template = Path(__file__).with_name('showcase.html').read_text(encoding='utf-8')
    path = root / 'index.html'
    payload = dumps(cards).replace('<',r'\u003c')
    link = ('<a href="experiment/review.html">三部分完整回放 ↗</a>' if (root/'experiment/review.html').is_file()
            else '<small>CH-SIMS v2.0　/　课堂展示</small>')
    template = template.replace('__REPLAY_LINK__',link)
    path.write_text(template.replace('__SOURCE__', SOURCE).replace('__CARDS__',payload),encoding='utf-8')
    print(path.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('private/synced'))
    parser.add_argument('--gpu', type=int, help='用服务器 Qwen 为完整片段生成单次离线接话示例')
    opt = parser.parse_args()
    worker = ReplayWorker(opt.gpu) if opt.gpu is not None else None
    try:
        build(opt.root, worker)
    finally:
        if worker:
            worker.close()


if __name__ == '__main__':
    main()
