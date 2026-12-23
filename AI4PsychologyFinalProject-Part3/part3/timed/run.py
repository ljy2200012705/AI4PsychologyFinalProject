"""1x browser benchmark. One trial never receives the offline stop annotation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import math
import re
import sys
from threading import Event
import time
from pathlib import Path

from ..common import read, save
from ..openai_backend import openai_from_args, add_openai, add_part3_openai, Part3OpenAI
from ..pipeline import text_record, upstream
from .capture import SAMPLES
from .engine import Trial, GROUPS
from .events import events, describe, merge
from .inference import infer, validate
from .qwen import ReplayWorker

NAMES = {'S0': '串行处理', 'S1': '每 2 秒起草', 'S2': '语义触发'}
LABELS = dict(partial='获得临时转写', final='收到正式话轮', discard='旧稿已作废',
              resumed='检测到续说', started='开始推理', prepared='草稿已备好',
              publish='通过核验并提交', failed='推理失败', incomplete='仍未确认说完')


def warmup(worker):
    current, _ = merge([upstream().read_turn(text_record(1, '今天事情有点多，我只想找人说说。'))])
    calls = []
    result = infer(worker, current, '', Event(), calls)
    validate(result, current)
    return calls


def display(trial):
    updates = [f"{e['at']/1000:5.2f} s　{LABELS[e['kind']]}" for e in trial.log if e['kind'] in LABELS]
    out = dict(state=trial.message, activity='\n'.join(updates[-4:]), ver=f'V{trial.revision:02}')
    if trial.current:
        summary = describe(trial.current)
        out.update(text=summary['text'] or '暂未识别到文字', cues=' · '.join(summary['cues'][-3:]) or '暂无可用线索')
    return out


def play(page, video, stream, engine, timeout, title):
    page.goto(Path(__file__).with_name('screen.html').resolve().as_uri())
    args = dict(group=engine.group+'　'+NAMES[engine.group], tag='1× 原速回放', backend=engine.worker.model,
                source=title, url=video.resolve().as_uri())
    duration = page.evaluate('o=>begin(o)', args)
    if not math.isfinite(duration):
        raise ValueError('视频无法播放')
    index = 0
    started = time.monotonic()
    last_count = -1
    result = None
    deadline = duration*1000 + timeout*1000
    while not engine.failure:
        now, media_limit = page.evaluate('()=>clocks()')
        if now >= deadline or time.monotonic()-started > deadline/1000 + 2:
            engine.failure = '等待正式回复超时'
            break
        end = index
        while end < len(stream) and stream[end].at <= media_limit:
            end += 1
        result = engine.advance(now, stream[index:end])
        index = end
        if result:
            info = display(engine)
            dec = result['decision']
            info.update(answer=dec['reply'], state='已核验 · '+('复用草稿' if engine.log[-1]['reused'] else '终稿生成'))
            # No precomputation preview reaches the reply element.
            clock = page.evaluate('o=>publish(o)', info)
            break
        if len(engine.log) != last_count:
            page.evaluate('o=>update(o)', display(engine))
            last_count = len(engine.log)
        if index == len(stream) and not engine.ready and now > duration*1000 and now >= stream[-1].at + 3000:
            engine.failure = '无完整终稿'
            break
        page.wait_for_timeout(12)
    if not result:
        engine.invalidate('未发布')
        clock = dict(samples=page.evaluate('()=>samples'), visible=False)
    return result, clock


def score(engine, stream, result, clock, stop, rates=None):
    samples = clock['samples']
    # Use the actual mid-play media clock, including buffering. An early reply
    # can precede the reference, so the media timestamp itself is a fallback.
    ref = next((t - (m - stop) for t, m in samples if m >= stop), float(stop))
    drift = max([abs(t-m) for t, m in samples] or [float('inf')])
    displayed = bool(result and clock['visible'])
    early = displayed and clock['before'] < ref
    stale = bool(result and (result['key'] != engine.key or any(
        e.kind == 'voice' and e.through > engine.parts[max(engine.parts)].through
        and e.at <= clock['after'] for e in stream)))
    valid = displayed and not early and not stale and drift <= 120
    latency = round(clock['after'] - ref, 1) if displayed else None
    calls = [call for job in engine.jobs for call in job['calls']]
    cost = 0 if isinstance(engine.worker, ReplayWorker) else None
    billed = [c for c in calls if c['kind'] in ('policy','reply')] if isinstance(engine.worker,Part3OpenAI) else calls
    if rates and all(c.get('input_tokens') is not None and c.get('tokens') is not None for c in billed):
        cost = round(sum((c['input_tokens']-c.get('cached_tokens',0))*rates[0]+c.get('cached_tokens',0)*rates[1]
                         + c['tokens']*rates[2] for c in billed)/1e6, 7)
    ready = [e for e in engine.log if e['kind']=='verified_input']
    first = next((e for e in stream if e.kind == 'final'), None)
    return dict(group=engine.group, model=engine.worker.model, valid=valid, error=engine.failure,
                early=early, stale=stale, missing=not displayed, early_cut=bool(first and first.through/1000 < stop),
                stop_ms=stop, ref_clock_ms=round(ref,1), clock_drift_ms=round(drift,1) if samples else None,
                input_ready_ms=ready[-1]['at'] if ready else None,
                visible_ms=round(clock['after'],1) if displayed else None,
                frame_bound_ms=round(clock['after']-clock['before'],1) if displayed else None,
                latency_ms=latency, within_2s=valid and latency <= 2000,
                reused=bool(result and engine.log[-1]['reused']),
                discarded=sum(e['kind']=='discard' for e in engine.log),
                requests=len(calls), api_usd=cost, reply=result['decision']['reply'] if result else '',
                origin=result['decision']['reply_source'] if result else '',
                action=result['decision']['action'] if result else '')


def run_one(browser, worker, group, video, stream, prior, name, stop, out, args):
    print(f'{name} {group} 播放中', flush=True)
    page = browser.new_page(viewport=dict(width=1120,height=780), locale='zh-CN')
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            trial = Trial(group, worker, pool, prior)
            title = {'exact1800_head_down': '停顿对照 · 低头', 'exact1800_neutral': '停顿对照 · 平视'}.get(name, name)
            if getattr(args, 'synced', None):
                from .showcase import CASES
                title = next(label for key,label,_ in CASES if key==name)
            result, clock = play(page, video, stream, trial, args.timeout, title)
        row = score(trial, stream, result, clock, stop, args.usd_per_million)
        row.update(clip=name, kind='synced' if getattr(args, 'synced', None) else ('stress' if args.stress else 'recording'))
        note = f"{row['latency_ms']/1000:.3f} s" if row['valid'] else '未通过'
        page.evaluate('o=>update(o)', dict(latency=note))
        page.screenshot(path=str(out / f'{name}-{group}.png'))
        save(out / f'{name}-{group}.json', dict(score=row, events=trial.log, jobs=trial.jobs, clock=clock,
                                               sources=trial.sources, published=result))
        print(name, group, note, '调用', row['requests'], '复用', row['reused'], '失败', row['error'],flush=True)
        return row
    finally:
        page.close()


def original_cases(root, inputs):
    """Use the original recording's last Silero interval only for offline scoring."""
    from .showcase import CASES
    cases = []
    for key, _, _ in CASES:
        source = root/'inputs'/(key+'.json')
        initial, replay = read(source), read(inputs/source.name)
        if (replay.get('tail_ms') != 3000 or replay.get('prefix_trace_sha256') != sha256(source.read_bytes()).hexdigest()
                or replay['sha256'] != initial['sha256'] or replay['levels'] != initial['levels']
                or replay['duration_ms'] != initial['duration_ms']
                or replay['passes'][:-1] != [x for x in initial['passes'] if x['cut_ms'] is not None]):
            raise ValueError(key+' 原片或增量依据已变更')
        full, = [x for x in initial['passes'] if x['cut_ms'] is None]
        acoustic = full['records'][-1]['record']['acoustic']
        if not acoustic['speech_source'].startswith('silero'):
            raise ValueError(key+' 无法估计最后发声时间')
        stop = min(initial['duration_ms'], acoustic['speech_intervals_ms'][-1][-1])
        cases.append((key,root/'media'/(key+'.mp4'),stop,''))
    return cases


def samples(args):
    if getattr(args, 'synced', None):
        return original_cases(args.synced, args.inputs)
    if args.stress:
        # Reference for this pair only, estimated from the last 20ms voiced PCM
        # frame. It is not passed to the input scheduler or to any model.
        return [(p.stem,p,8800,'') for p in SAMPLES]
    records = read(args.manifest)
    cases = []
    for r in records:
        if not re.fullmatch(r'cn-(?:0[1-9]|1[0-2])',r['id']) or r.get('authorized') is not True:
            raise ValueError('需使用 cn-01 至 cn-12，且已获得授权')
        video = args.manifest.parent / r['video']
        if not isinstance(r.get('stop_ms'), int) or r['stop_ms'] <= 0:
            raise ValueError(f"{r['id']} 请标注用户最后一次停声的毫秒数")
        cases.append((r['id'],video,int(r['stop_ms']),r.get('prior','')))
    if not cases or len(set(r[0] for r in cases))!=len(cases):
        raise ValueError('缺少样本或编号重复')
    if len({r[1].stem for r in cases}) != len(cases):
        raise ValueError('每段视频请使用不同文件名，例如 cn-01.mp4')
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--stress', action='store_true')
    g.add_argument('--manifest', type=Path)
    g.add_argument('--synced', type=Path, help='五段原片目录，使用原始末次语音区间计分，片尾模拟静默')
    h = p.add_mutually_exclusive_group(required=True)
    h.add_argument('--gpu', type=int)
    add_openai(p, h)
    add_part3_openai(p)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--out', type=Path, default=Path('private/timed') / datetime.now().strftime('run-%Y%m%d-%H%M%S'))
    p.add_argument('--timeout', type=int, default=150, help='每轮在视频时长外的等待秒数')
    p.add_argument('--show', action='store_true', help='让浏览器显示回放过程')
    p.add_argument('--browser', default='msedge' if sys.platform == 'win32' else 'chromium')
    p.add_argument('--usd-per-million', nargs=3, type=float, help='每百万普通输入、缓存输入、输出的美元单价')
    args = p.parse_args()
    if not args.inputs:
        args.inputs = args.synced/'stream' if args.synced else Path('private/timed/inputs')
    if args.usd_per_million and not (args.openai or args.part3_openai):
        p.error('单价仅供 OpenAI 估算使用')
    from playwright.sync_api import sync_playwright
    cases = []
    for name,video,stop,prior in samples(args):
        path = args.inputs / (video.stem+'.json')
        obj = read(path)
        if (sha256(video.read_bytes()).hexdigest()!=obj['sha256'] or not 0 < stop <= obj['duration_ms']
                or (stop == obj['duration_ms'] and not args.synced)):
            raise ValueError('视频与采集记录不一致，或标注时间无效')
        stream = events(obj)
        if not stream:
            raise ValueError('回放记录为空')
        cases.append((name, video, stop, prior, stream, obj['sha256'], sha256(path.read_bytes()).hexdigest()))
    if len({case[-2] for case in cases}) != len(cases):
        p.error('同一视频不可重复计入配对实验')
    api = openai_from_args(p,args)
    worker = Part3OpenAI(ReplayWorker(args.gpu),api) if args.part3_openai else (api or ReplayWorker(args.gpu))
    args.out.mkdir(exist_ok=False, parents=True)
    print('结果目录',args.out, '预热', worker.model, flush=True)
    rows = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=args.browser,headless=not args.show,
                args=['--disable-background-timer-throttling','--disable-renderer-backgrounding'])
            try:
                config = dict(model=worker.model, gpu=args.gpu, browser=browser.version, headless=not args.show,
                              replay_speed=1, price=args.usd_per_million, warmup=warmup(worker),
                              clips={n:dict(video_sha256=v,trace_sha256=t) for n,_,_,_,_,v,t in cases})
                if args.synced:
                    config.update(protocol='synced', tail_ms=3000, stop_reference='original_silero_last_end_capped_at_duration',
                                  stop_ms={n:s for n,_,s,*_ in cases}, seed=None if api else 42)
                    for name, video, *_ in cases:
                        cfg = config['clips'][name]
                        cfg['media_path'] = str(video.resolve().relative_to(args.synced.resolve()))
                        cfg['source_sha256'] = sha256((args.synced/'inputs'/(name+'.json')).read_bytes()).hexdigest()
                if args.part3_openai:
                    config.update(engine='qwen_openai', part2_model='Qwen3-8B',part3_model=worker.model,
                                  persistent_http=api._client is not None)
                save(args.out/'config.json',config)
                for i,(name,video,stop,prior,stream,_,_) in enumerate(cases):
                    k = i % 3
                    for group in GROUPS[k:]+GROUPS[:k]:
                        row = run_one(browser,worker,group,video,stream,prior,name,stop,args.out,args)
                        rows.append(row)
                        save(args.out/'summary.json',rows)
            finally:
                browser.close()
    finally:
        worker.close()
    from .report import report
    report(args.out)


if __name__ == '__main__':
    main()
