"""One session per inbox. React only to a new, completed pair of Part1 and Part2 files."""
import argparse, json, time
from .common import read,save,Path
from .loop import respond
from .bridge import from_part1

def process(root,backend=None):
    root=Path(root)
    statefile=root/'state.json'
    state=read(statefile) if statefile.exists() else {}
    count=0
    for directory in sorted(root.glob('turn-[0-9][0-9][0-9][0-9]')):
        sink=directory/'part3.json'
        if sink.exists():
            if directory.name not in state.get('seen',{}):
                raise ValueError('历史与已发布结果不一致，请从新会话开始')
            continue
        if state.get('closed'):
            break
        if directory.name in state.get('seen',{}):
            save(sink,state['seen'][directory.name]['output'])
            count+=1
            continue
        if not (directory/'part1.json').exists() or not (directory/'part2.json').exists():
            break
        meta=read(directory/'part2.json')
        if meta.get('turn_id')!=directory.name or not meta.get('session_id'):
            raise ValueError(f'{directory.name} 的会话或轮次编号缺失或不匹配')
        if state and meta.get('based_on_turn')!=state.get('last_turn'):
            raise ValueError('请等待第二部分读取上一轮 to_part2，再发送新快照')
        x=from_part1(read(directory/'part1.json'),meta)
        state,out=respond(state,x,meta,backend)
        if out['action']=='wait':
            break
        # Persist first so a crash between writes cannot generate a second answer.
        save(statefile,state)
        save(sink,out)
        print('published',directory.name,out['action'],flush=True)
        count+=1
    return count

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('inbox',type=Path)
    from .openai_backend import add_openai,openai_from_args
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--live-gpu',type=int)
    add_openai(ap,mode)
    ap.add_argument('--once',action='store_true')
    args=ap.parse_args()
    args.inbox.mkdir(parents=True,exist_ok=True)
    backend=openai_from_args(ap,args)
    if args.live_gpu is not None:
        from .demo import Worker
        backend=Worker(args.live_gpu)
    try:
        while True:
            try:
                process(args.inbox,backend)
            except json.JSONDecodeError:
                if args.once:
                    raise
            if args.once:
                break
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        if backend:
            backend.close()
