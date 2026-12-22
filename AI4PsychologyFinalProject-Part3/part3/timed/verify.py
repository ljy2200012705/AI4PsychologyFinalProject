"""Independently audit saved trials against the immutable model inputs."""
import argparse
from hashlib import sha256
from pathlib import Path

from ..common import read
from .events import events, merge, fingerprint
from .inference import validate
from .report import analyse


def require(ok, label):
    if not ok:
        raise ValueError('回放核验失败 · ' + label)


def audit(folder, inputs):
    cfg = read(folder/'config.json')
    rows = read(folder/'summary.json')
    require(analyse(rows) == read(folder/'metrics.json'), '汇总不一致')
    hashes = {sha256(p.read_bytes()).hexdigest(): p for p in inputs.glob('*.json')}
    adapter = next((x.get('sha256') for x in cfg['warmup'] if x['kind']=='policy'),None)
    for clip, cfg_clip in cfg['clips'].items():
        path = hashes.get(cfg_clip['trace_sha256'])
        require(path is not None, clip + ' 输入文件已改变或缺失')
        data = read(path)
        require(data['sha256']==cfg_clip['video_sha256'], clip+' 视频标识')
        stream = events(data)
        official = sorted([e for e in stream if e.kind=='final'], key=lambda x:x.part)
        current, refs = merge([e.current for e in official])
        for row in (r for r in rows if r['clip']==clip):
            name = clip+'-'+row['group']
            t = read(folder/(name+'.json'))
            require(all(t['score'][k]==v for k,v in row.items() if k!='saved_ms'),name+' 逐次结果')
            require(all(e['at']+.05>=e['available'] for e in t['events'] if 'available' in e),name+' 提前投递')
            require(all(a['ended']<=b['started'] for a,b in zip(t['jobs'],t['jobs'][1:])),name+' 任务重叠')
            calls=[c for j in t['jobs'] for c in j['calls']]
            require(len(calls)==row['requests'], name+' 请求计数')
            require(all(c.get('sha256')==adapter for c in calls if c['kind']=='policy' and not c.get('error')),
                    name+' 策略适配器变化')
            published = [e for e in t['events'] if e['kind']=='publish']
            require(len(published)<=1,name+' 重复提交')
            if row['valid']:
                require(official and len(published)==1 and t['sources']==refs,name+' 最终依据')
                require(published[0]['key']==fingerprint(current),name+' 使用过期版本')
                require(published[0]['at']+.05>=max(e.at for e in official),name+' 提前提交')
                require(t['published']['decision']['reply']==row['reply'],name+' 回复不匹配')
                validate(t['published'],current)
                require(t['clock']['visible'] and abs(t['clock']['after']-row['ref_clock_ms']
                                                     -row['latency_ms'])<=.11,name+' 显示时钟')
            print(name, '已核对' if row['valid'] else '失败记录已保留')
    require(set(cfg['clips'])=={r['clip'] for r in rows},'视频清单')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--inputs',type=Path,default=Path('private/timed/inputs'))
    opt=parser.parse_args()
    audit(opt.folder,opt.inputs)
