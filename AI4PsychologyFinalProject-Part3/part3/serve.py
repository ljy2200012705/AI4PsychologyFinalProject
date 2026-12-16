"""An optional stdin/stdout model worker. No network listener or request storage."""
import sys, json
from .common import dumps
from .model import Engine
from .evaluate import infer
from contextlib import redirect_stdout

def main():
    with redirect_stdout(sys.stderr):
        engine=Engine('results/train/best')
    for line in sys.stdin:
        try:
            job=json.loads(line)
            x=job['input']
            with redirect_stdout(sys.stderr):
                if job['mode']=='choose':
                    answer={'strategy':engine.propose(x)}
                elif job['mode']=='write':
                    answer={'reply':engine.write(x,job['action'],job['memory'],job['gap'])}
                else:
                    answer=infer(engine,[x])[0]
            print(dumps(answer),flush=True)
        except Exception as e:
            print(dumps({'error':type(e).__name__}),flush=True)
if __name__=='__main__':
    main()
