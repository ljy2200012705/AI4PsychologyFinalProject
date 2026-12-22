"""Pinned single-GPU worker, identical random draws for each reply in all arms."""
import shlex
import subprocess
from ..relay import Worker

BOOT = """
import torch
from part3 import relay_gpu
call = relay_gpu.Relay.call
def seeded(self, job):
    if job['mode'] == 'reply':
        torch.manual_seed(42)
    return call(self, job)
relay_gpu.Relay.call = seeded
relay_gpu.main()
"""


class ReplayWorker(Worker):
    model = 'Qwen3-8B'

    def open(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            if self.gpu < 0:
                raise ValueError('GPU 卡号必须非负')
            cmd = (
                'cd ~/AI4PsychologyFinalProject-Part3 && '
                f'test "$(nvidia-smi -i {self.gpu} --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 30000 && '
                f'exec env CUDA_VISIBLE_DEVICES={self.gpu} OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false '
                'HF_HUB_OFFLINE=1 .venv/bin/python -B -u -c ' + shlex.quote(BOOT)
            )
            self.proc = subprocess.Popen(
                ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=20',
                 '-o', 'ServerAliveCountMax=3', self.host, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding='utf-8')
