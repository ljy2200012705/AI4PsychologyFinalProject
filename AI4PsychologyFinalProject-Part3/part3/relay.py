"""One private SSH connection for a Part2 model callback and Part3 decisions."""
import atexit
import json
import subprocess
import threading
from .common import dumps

class Worker:
    def __init__(self,gpu):
        self.gpu=int(gpu)
        self.lock=threading.RLock()
        self.proc=None
        atexit.register(self.close)

    def open(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            gpu=self.gpu
            cmd=(f'cd ~/AI4PsychologyFinalProject-Part3 && '
                 f'test "$(nvidia-smi -i {gpu} --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 30000 && '
                 f'exec env CUDA_VISIBLE_DEVICES={gpu} OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false '
                 '.venv/bin/python -u -m part3.relay_gpu')
            self.proc=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ServerAliveInterval=20',
                                       '-o','ServerAliveCountMax=3','psych-gpu',cmd],
                                       stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8')

    def request(self,mode,**kwargs):
        with self.lock:
            self.open()
            self.proc.stdin.write(dumps(dict(mode=mode,**kwargs))+'\n')
            self.proc.stdin.flush()
            line=self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'psych-gpu 的 GPU {self.gpu} 未返回结果。请检查空闲显存、推理脚本与 SSH。')
            result=json.loads(line)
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
            self.proc=None
