"""Release only the part of a single-speaker clip actually available at each instant."""
from dataclasses import dataclass
import hashlib
import json
import re

from ..pipeline import upstream
from ..official import ASK, DECLINE, CORRECTION


@dataclass(frozen=True)
class Event:
    at: float
    kind: str
    through: int
    part: int = 0
    current: dict | None = None


def events(data):
    """No scoring label, file name or complete transcript is in a model event."""
    run = upstream()
    stream = []
    if data['version'] != 1 or sum(p['cut_ms'] is None for p in data['passes']) != 1:
        raise ValueError('需要一份完整视频记录')
    for batch in data['passes']:
        cut = batch['cut_ms']
        if cut is not None and batch['through_us'] > cut * 1000:
            raise ValueError('时间截点越界')
        for item in batch['records']:
            record = item['record']
            raw = run.read_turn(record)  # invokes Part1's verify_turn_handoff
            partial = raw['endpoint'] == 'partial'
            if cut is not None and not partial:
                continue  # one canonical source for each actual endpoint
            timing = item['timing']
            through = record['causal']['input_through_us']
            ready = timing['ready_ms']
            if (through > batch['through_us'] or not isinstance(ready, (int, float))
                    or not through / 1000 <= ready < 1_000_000
                    or timing['turn_id'] != raw['turn_id']):
                raise ValueError('输入时间、可用时间或轮次不合法')
            if any(v['time_ms'][-1] > (through + 999) // 1000 for v in raw['evidence'].values()):
                raise ValueError('证据超出已接收片段')
            n = int(raw['turn_id'][5:])
            if partial:
                kind = 'partial' if cut is not None else 'incomplete'
            elif raw['endpoint'] in {'predicted_end', 'uncertain_timeout', 'fixed_silence_end', 'manual'}:
                kind = 'final'
            else:
                raise ValueError('未知端点状态')
            stream.append(Event(ready, kind, through, n, raw))
    # Three consecutive audible 20 ms blocks. This is an online withdrawal
    # guard only, never a substitute for Part1's final decision.
    count = 0
    for available, end, level in data['levels']:
        if available + .5 < end:  # end_ms is rounded to the nearest millisecond
            raise ValueError('声音尚未到达')
        count = count + 1 if level >= -50 else 0
        if count >= 3:
            stream.append(Event(available, 'voice', int(end * 1000)))
    return sorted(stream, key=lambda e: (e.at, e.through, e.kind))


def merge(parts):
    """Each evaluation clip represents ONE utterance. Preserve separate provenance
    for Part1 splits in the trace; reindex validated evidence only inside Part3."""
    evidence = {}
    sources = {}
    for part in parts:
        refs = {}
        for old, value in part['evidence'].items():
            segment, sep, suffix = old.partition('#')
            if segment not in refs:
                refs[segment] = f'turn-0001-s{len(sources) + 1:02d}'
                sources[refs[segment]] = segment
            evidence[refs[segment] + sep + suffix] = value
    # Endpoint is a release condition outside of inference. Both precomputation
    # and final inference consume the same evidence-only input.
    return dict(turn_id='turn-0001', evidence=evidence), sources


def quote(current):
    return ''.join(e['detail'] for e in current['evidence'].values() if e['modality'] == 'text')


def fingerprint(current):
    return hashlib.sha256(json.dumps(current, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sufficient(text):
    """Fixed, auditable S2 heuristic. ASR punctuation alone can be unstable."""
    end = text.strip()
    s = re.sub(r'[\s。！？?!，,…]+$', '', end)
    if len(s) < 4 or re.search(r'(可是|但是|虽然|因为|不过|其实|然后|所以|还有|我觉得|我想|算了|而且|只是|就是|还是|要不|想要|怎么|如果|我叫|帮我|和|可|我)$', s):
        return False
    last = re.split('[，。！？,!?]', s)[-1].strip()
    if len(last) < 2:
        return False
    return bool(re.search(ASK + '|' + DECLINE + '|' + CORRECTION, last)
                or re.search(r'难过|伤心|想念|失落|担心|放不下|害怕|开心|谢谢|很累|好累', last)
                or (len(last) >= 4 and end.endswith(('。', '？', '！', '!', '?'))))


def describe(current):
    return {'text': quote(current), 'cues': [v['detail'] for v in current['evidence'].values()
                                             if v['modality'] != 'text']}
