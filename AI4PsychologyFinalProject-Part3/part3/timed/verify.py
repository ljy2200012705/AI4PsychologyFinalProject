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
    synced = cfg.get('protocol') == 'synced'
    hybrid = cfg.get('engine')=='qwen_openai'
    if hybrid:
        require(cfg['part3_model']==cfg['model'] and cfg['part2_model']=='Qwen3-8B','混合模型配置')
    if synced:
        from .run import original_cases
        original = inputs.parent
        cases = original_cases(original, inputs)
        require({n:s for n,_,s,_ in cases} == cfg['stop_ms'] and len(rows)==len(cases)*3, '原声实验样本或停声时间')
        require(cfg['tail_ms']==3000 and all(r['kind']=='synced' for r in rows), '实验设置')
        for key, source, _, _ in cases:
            detail = cfg['clips'][key]
            require(sha256(source.read_bytes()).hexdigest()==detail['video_sha256'], key+' 原片字节')
            prefix=original/'inputs'/(key+'.json')
            require(sha256(prefix.read_bytes()).hexdigest()==detail['source_sha256'], key+' 原始转写')
    hashes = {sha256(p.read_bytes()).hexdigest(): p for p in inputs.glob('*.json')}
    adapter = next((x.get('sha256') for x in cfg['warmup'] if x['kind']=='policy'),None)
    for clip, cfg_clip in cfg['clips'].items():
        path = hashes.get(cfg_clip['trace_sha256'])
        require(path is not None, clip + ' 输入文件已改变或缺失')
        data = read(path)
        require(data['sha256']==cfg_clip['video_sha256'], clip+' 视频标识')
        stream = events(data)
        official = sorted([e for e in stream if e.kind=='final'], key=lambda x:x.part)
        if synced:
            require(all(e.current['endpoint'] in ('predicted_end','uncertain_timeout','fixed_silence_end')
                        for e in official),clip+' 判停来源')
            require(all(e.kind!='incomplete' for e in stream) and official,clip+' 缺少判停')
        current, refs = merge([e.current for e in official])
        for row in (r for r in rows if r['clip']==clip):
            name = clip+'-'+row['group']
            t = read(folder/(name+'.json'))
            require(all(t['score'][k]==v for k,v in row.items() if k!='saved_ms'),name+' 逐次结果')
            require(all(e['at']+.05>=e['available'] for e in t['events'] if 'available' in e),name+' 提前投递')
            require(all(a['ended']<=b['started'] for a,b in zip(t['jobs'],t['jobs'][1:])),name+' 任务重叠')
            calls=[c for j in t['jobs'] for c in j['calls']]
            require(len(calls)==row['requests'], name+' 请求计数')
            if hybrid:
                for c in calls:
                    if c['kind'] in ('policy','reply') and 'error' not in c:
                        require(c.get('provider')=='openai' and c.get('model')==cfg['part3_model']
                                and c.get('served_model')==cfg['part3_model'] and not c.get('adapter'),
                                name+' 第三部分 API 模型不匹配')
                    elif c['kind'] in ('part2','part2_compact'):
                        require(c.get('provider')!='openai',name+' 第二部分使用了 API')
                if row['valid'] and row['action']!='safety':
                    decision=t['published']['decision']
                    used,=[j for j in t['jobs'] if j['status']=='published']
                    require(any(c['kind'] in ('part2','part2_compact') for c in used['calls']),name+' 缺少状态更新')
                    if decision.get('policy'):
                        require(decision['policy'].get('served_model')==cfg['part3_model'],name+' 策略来源')
                    if row['origin']=='model':
                        require(any(c['kind']=='reply' and c.get('served_model')==cfg['part3_model']
                                    for c in used['calls']), name+' 回复来源')
            require(all(c.get('sha256')==adapter for c in calls if c['kind']=='policy' and not c.get('error')),
                    name+' 策略适配器变化')
            published = [e for e in t['events'] if e['kind']=='publish']
            require(len(published)<=1,name+' 重复提交')
            if row['valid']:
                if synced:
                    require(row['stop_ms']==cfg['stop_ms'][clip] and row['clock_drift_ms']<=120,name+' 计时参照')
                    require(not row['early'] and not row['stale'] and not row['missing'],name+' 上屏状态')
                    d=t['published']['decision']
                    if d.get('next')=='part1':
                        require(d['to_part2']['assistant_reply']==row['reply'],name+' 反馈字段')
                    jobs=[j for j in t['jobs'] if j['status']=='published']
                    require(len(jobs)==1 and (jobs[0]['trigger']!='final')==row['reused'],name+' 复用状态')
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
