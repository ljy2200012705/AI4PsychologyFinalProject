"""One inference lane, at most one replaceable pending request. No ground truth here."""
from concurrent.futures import CancelledError
from threading import Event as Signal

from .events import describe, fingerprint, merge, quote, sufficient
from .inference import infer, validate

GROUPS = ('S0', 'S1', 'S2')


class Trial:
    def __init__(self, group, worker, pool, prior='', predictor=infer):
        if group not in GROUPS:
            raise ValueError(group)
        self.group, self.worker, self.pool = group, worker, pool
        self.prior, self.predictor = prior, predictor
        self.log, self.jobs, self.parts = [], [], {}
        self.now = self.voice = 0
        self.tick = 2000
        self.current = self.key = self.active = self.pending = self.draft = None
        self.sources = {}
        self.ready = self.closed = False
        self.revision = 0
        self.message = '正在听取发言'
        self.failure = None

    def mark(self, name, **details):
        self.log.append(dict(at=round(self.now, 1), kind=name, **details))

    def invalidate(self, reason):
        if self.pending is not None or self.draft or (self.active and not self.active[1].is_set()):
            self.mark('discard', reason=reason, rev=self.revision)
        if self.active:
            self.active[1].set()
        self.pending = self.draft = None
        self.message = '等待新版本'

    def receive(self, e):
        if self.closed:
            return
        if e.kind == 'voice':
            self.voice = max(self.voice, e.through)
            if self.ready and self.voice > self.parts[max(self.parts)].through:
                self.ready = False
                self.invalidate('重新开口')
                self.mark('resumed')
            return
        old = self.parts.get(e.part)
        if old and (old.kind == 'final' or (e.kind != 'final' and e.through <= old.through)):
            self.mark('late_input', part=e.part, through=e.through)
            return
        self.parts[e.part] = e
        self.mark(e.kind, part=e.part, through=e.through, available=e.at)
        last = max(self.parts)
        if len(self.parts) != last:
            self.ready = False
            self.invalidate('缺少前序片段')
            return
        complete = all(p.kind == 'final' for p in self.parts.values())
        self.ready = complete and self.voice <= self.parts[last].through
        current, sources = merge([self.parts[n].current for n in range(1, last + 1)])
        key = fingerprint(current)
        changed = self.key != key
        if changed:
            self.invalidate('原话或线索修订')
            self.revision += 1
            self.current, self.key, self.sources = current, key, sources
            self.mark('version', rev=self.revision, key=key, **describe(current))
        if e.kind == 'incomplete':
            self.invalidate('文件结束时仍未判停')
            return
        if complete and not self.ready:
            self.invalidate('判停后已有续说')
            self.mark('resumed')
            return
        if not quote(current):
            return
        if self.ready:
            self.mark('verified_input', key=key)
            self.request('final')
        elif self.group == 'S2' and changed and sufficient(quote(current)):
            self.request('meaning')

    def request(self, reason):
        if not self.key or self.draft or not quote(self.current):
            return
        if self.active and self.active[2]['key'] == self.key and not self.active[1].is_set():
            return
        if self.pending is None or reason == 'final':
            self.pending = reason
            self.mark('requested', trigger=reason, rev=self.revision)

    def advance(self, now, events):
        """Process every arrived revision BEFORE resolving a late completion."""
        if self.closed:
            return None
        self.now = now
        for e in events:
            if e.at > now:
                raise ValueError('禁止提前投递输入')
            self.receive(e)
        if now >= self.tick:
            self.tick = (int(now // 2000) + 1) * 2000
            if (self.group == 'S1' and not self.ready and self.parts and len(self.parts) == max(self.parts)
                    and self.parts[max(self.parts)].kind == 'partial'):
                self.request('timer')
        if self.active and self.active[0].done():
            future, cancel, job = self.active
            self.active = None
            job['ended'] = round(now, 1)
            try:
                result = future.result()
                if cancel.is_set() or job['key'] != self.key or job['rev'] != self.revision:
                    raise CancelledError()
                validate(result, self.current)
                job['status'] = 'valid'
                self.draft = result, job
                self.message = '草稿已备好，等待核验'
                self.mark('prepared', rev=self.revision)
            except CancelledError:
                job['status'] = 'discarded'
            except Exception as exc:
                job.update(status='failed', error=type(exc).__name__, detail=str(exc)[:180])
                self.mark('failed', error=type(exc).__name__)
                if not cancel.is_set() and self.ready:
                    if job['trigger'] == 'final':
                        self.failure = '终稿推理失败'
                    else:
                        self.request('final')
        if self.pending and self.active is None:
            reason = self.pending
            self.pending = None
            if self.ready:
                reason = 'final'
            job = dict(key=self.key, rev=self.revision, started=round(now, 1), trigger=reason,
                       calls=[], status='running')
            self.jobs.append(job)
            cancel = Signal()
            self.active = (self.pool.submit(self.predictor, self.worker, self.current, self.prior,
                                            cancel, job['calls']), cancel, job)
            self.message = '正在核验终稿' if reason == 'final' else '后台正在起草'
            self.mark('started', trigger=reason, rev=self.revision)
        if self.ready and self.draft:
            result, job = self.draft
            validate(result, self.current)
            self.closed = True
            job['status'] = 'published'
            self.mark('publish', key=self.key, reused=job['trigger'] != 'final')
            return result
        return None
