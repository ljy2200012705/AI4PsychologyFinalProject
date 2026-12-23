"""Stateless Part2 updates and Part3 inference for an isolated replay trial."""
from concurrent.futures import CancelledError
from time import perf_counter
from ..bridge import finish, safety
from ..pipeline import upstream, validated_update
from ..official import respond_packet, inspect_packet
from .events import fingerprint, quote


class Meter:
    def __init__(self, worker, calls, cancel):
        self.worker = worker
        self.calls = calls
        self.cancel = cancel
        self.compact_part2 = getattr(worker, 'compact_part2', False)

    def request(self, mode, **kwargs):
        if self.cancel.is_set():
            raise CancelledError()
        start = perf_counter()
        info = dict(kind=mode)
        self.calls.append(info)
        try:
            response = self.worker.request(mode, **kwargs)
            for k in ('tokens', 'input_tokens', 'cached_tokens', 'adapter', 'sha256', 'seconds',
                      'provider', 'model', 'served_model', 'reasoning_tokens'):
                if k in response:
                    info[k] = response[k]
        except Exception as exc:
            info['error'] = type(exc).__name__
            raise
        finally:
            info['elapsed_ms'] = round((perf_counter() - start) * 1000, 1)
        if self.cancel.is_set():
            raise CancelledError()
        return response


def infer(worker, current, prior, cancel, calls):
    """Never invoke Part2's file publisher for a tentative state."""
    text = quote(current)
    if not text:
        raise ValueError('没有可核实原话')
    key = fingerprint(current)
    if safety(text):
        return dict(key=key, packet=None, decision=dict(
            action='safety', reply_source='safety', reply=finish(dict(current_text=text), False)['reply']))
    run = upstream()
    proxy = Meter(worker, calls, cancel)
    history = [dict(role='user', content=prior)] if prior else []
    ctx = dict(history=history, previous={}, previous_reply=None, current=current)
    begin = perf_counter()
    update = validated_update(proxy, ctx, [])
    packet = run.for_part3(run.apply_update({}, current, update))
    handoff = perf_counter()
    decision = respond_packet(packet, current['turn_id'], 'timed', dict(history=history), proxy, current)
    return dict(key=key, packet=packet, decision=decision, stage_ms=dict(
        part2=round((handoff-begin)*1000, 1), part3=round((perf_counter()-handoff)*1000, 1)))


def validate(result, current):
    if result['key'] != fingerprint(current):
        raise ValueError('依据版本已改变')
    decision = result['decision']
    if safety(quote(current)) != (decision['action'] == 'safety'):
        raise ValueError('安全检查不一致')
    if decision['action'] != 'safety':
        text, *_ = inspect_packet(result['packet'], current['turn_id'], current)
        if text != quote(current) or decision['current_text'] != text:
            raise ValueError('回复依据与完整原话不符')
    if not decision['reply'].strip():
        raise ValueError('空回复')
