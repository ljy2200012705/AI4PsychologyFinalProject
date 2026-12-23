"""Executed via stdin by capture.py in the unmodified Part1 environment."""
import contextlib
import json
import sys
import tempfile
from pathlib import Path

import av
import media as source_media
import numpy as np
from align import Aligner
from endpoint import AudioBlock, block_dbfs, HOP, RATE
from media import read_media


def _after_eof(*args, **kwargs):
    """Paced quiet input after the final decoded packet, never extra pictures or words."""
    end = None
    for item in read_media(*args, **kwargs):
        if isinstance(item, AudioBlock):
            end = item.end_sample
        yield item
    if end is None:
        raise ValueError('No audio blocks')
    for i in range(3 * RATE // HOP):
        yield AudioBlock(end + i * HOP, np.zeros(HOP, dtype='<i2'))


def collect(media, root, interval, tail_only=False):
    with av.open(str(media)) as container:
        duration = int(container.duration / 1000)
    if duration <= 0 or duration > 120_000:
        raise ValueError('Expected one short clip of at most 120s')
    aligner = Aligner(threads=2)
    result = dict(duration_ms=duration, interval_ms=interval, passes=[])
    # Independent 1x prefix runs. Never assign a transcript the timestamp of
    # its last word. Each run's measured ready_ms includes ASR and processing.
    for cut in ([None] if tail_only else [*range(interval, duration, interval), None]):
        out = root / str(cut)
        # The source adapter exists only in this short-lived SSH process. The
        # original Part1 endpoint policy, clock and handoff code run unmodified.
        if tail_only:
            source_media.read_media = _after_eof
            result['tail_ms'] = 3000
        try:
            session = aligner.run(str(media), media, out, mode='replay', until_ms=cut)
        finally:
            source_media.read_media = read_media
        batch = dict(cut_ms=cut, through_us=session['input_through_us'], records=[])
        if cut and batch['through_us'] > cut * 1000:
            raise ValueError('Future input')
        for timing in session['turns']:
            row = json.loads((out / (timing['turn_id'] + '.json')).read_text(encoding='utf8'))
            batch['records'].append(dict(timing=timing, record=row))
        result['passes'].append(batch)
        print(f'Part1   {cut or "full"} ms    {len(batch["records"])} records', file=sys.stderr)
    # Causal audio activity for withdrawing a pending reply if speech resumes.
    # No reference speech-end label is fed into the scheduler.
    result['levels'] = [[round(x.available_us / 1000, 2), x.end_ms, round(block_dbfs(x.pcm), 1)]
                        for x in read_media(str(media), video=True) if isinstance(x, AudioBlock)]
    return result


with tempfile.TemporaryDirectory(prefix='p3_replay_') as work:
    root = Path(work)
    media = root / 'source.mp4'
    with media.open('wb') as target:
        import shutil
        shutil.copyfileobj(sys.stdin.buffer, target)
    with contextlib.redirect_stdout(sys.stderr):
        data = collect(media, root, int(sys.argv[1]), sys.argv[2:] == ['tail'])
    print(json.dumps(data, ensure_ascii=False), flush=True)
