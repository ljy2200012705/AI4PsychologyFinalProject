"""One private SSH connection for a Part2 model callback and Part3 decisions."""
import atexit
import json
import os
from pathlib import Path
import re
import subprocess
import threading
from .common import dumps


def ssh_host():
    """Use the local alias for the integrated Qwen worker and replay collector."""
    setting = Path(__file__).resolve().parents[1] / 'private' / 'ssh_host.txt'
    host = os.getenv('PART3_SSH_HOST') or (
        setting.read_text(encoding='utf-8-sig').strip() if setting.is_file() else 'psych-gpu'
    )
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', host):
        raise ValueError('请指定有效的 SSH 主机别名')
    return host


class Worker:
    compact_part2 = True

    def __init__(self, gpu, host=None):
        self.gpu = int(gpu)
        self.host = host or ssh_host()
        self.lock = threading.RLock()
        self.proc = None
        atexit.register(self.close)

    def open(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            gpu = self.gpu
            cmd = (
                f'cd ~/AI4PsychologyFinalProject-Part3 && '
                f'if [ "$(nvidia-smi -i {gpu} --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 30000 ]; then '
                f'  exec env CUDA_VISIBLE_DEVICES={gpu} OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 .venv/bin/python -u -m part3.relay_gpu; '
                f'else '
                f'  TOP2=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n 2 | cut -d, -f1 | paste -sd, -); '
                f'  test -n "$TOP2" && exec env CUDA_VISIBLE_DEVICES="$TOP2" PART3_DEVICE_MAP=auto OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 .venv/bin/python -u -m part3.relay_gpu; '
                f'fi'
            )
            self.proc = subprocess.Popen(
                ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=20',
                 '-o', 'ServerAliveCountMax=3', self.host, cmd],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8'
            )

    def request(self, mode, **kwargs):
        with self.lock:
            self.open()
            self.proc.stdin.write(dumps(dict(mode=mode, **kwargs)) + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'{self.host} 的 GPU {self.gpu} 未返回结果。请检查空闲显存、推理脚本与 SSH。')
            result = json.loads(line)
            if 'error' in result:
                raise RuntimeError(result['error'])
            return result

    def close(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.close()
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
            self.proc = None
