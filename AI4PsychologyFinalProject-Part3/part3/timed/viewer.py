"""Self-contained local report; user content is always HTML escaped."""
import html
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from ..common import read, dumps
from .report import CLIP, TITLES


def esc(s):
    return html.escape(str(s), quote=True)


def seconds(ms):
    return '—' if ms is None else f'{ms / 1000:.2f}'


def replay_file(folder, cfg):
    """Embed only the two bundled stress controls, never a private recording."""
    from .capture import SAMPLES
    items = {}
    notes = ['低头版 · 第一部分在停顿后继续等候，整段保留为一轮。',
             '平视版 · 第一部分于 5.376 秒提前切轮。续说保护会阻止已过时的回复。']
    for key, path, note in zip(('down','flat'), SAMPLES, notes):
        if not path.exists():
            return False
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != cfg['clips'][path.stem]['video_sha256']:
            return False
        runs = []
        for g in TITLES:
            trace = read(folder / f'{path.stem}-{g}.json')
            runs.append({k: trace[k] for k in ('events','score','jobs')})
        items[key] = dict(mp4=b64encode(raw).decode('ascii'), note=note, runs=runs)
    template = Path(__file__).with_name('review.html').read_text(encoding='utf8')
    safe = dumps(items).replace('<', r'\u003c')
    (folder/'review.html').write_text(template.replace('__REPLAY_DATA__', safe), encoding='utf8')
    return True


def synced_file(folder, cfg):
    """The five fixed CH-SIMS sources only. Never follow a media path from a log."""
    from .showcase import CASES
    if cfg.get('protocol') != 'synced' or set(cfg['clips']) != {k for k,_,_ in CASES}:
        return False
    items = []
    for key,title,note in CASES:
        path = folder.parent / 'media' / (key+'.mp4')
        if not path.is_file():
            return False
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != cfg['clips'][key]['video_sha256']:
            raise ValueError('回放原片与实验视频不符')
        runs = []
        for g in TITLES:
            trial = read(folder / f'{key}-{g}.json')
            if trial['score']['group'] != g or trial['score']['clip'] != key:
                raise ValueError('片段或方案标识不一致')
            runs.append({k:trial[k] for k in ('score','events','jobs','published','sources')})
        items.append(dict(id=key,title=title,note=note,mp4=b64encode(raw).decode('ascii'),runs=runs))
    template = Path(__file__).with_name('synced_review.html').read_text(encoding='utf8')
    convo = feedback_path(cfg)
    link = (f'<a href="../{convo}/index.html">五轮对话回传 ↗</a>　'
            if convo and (folder.parent/convo/'index.html').is_file() else '')
    if cfg.get('engine')=='qwen_openai' and (folder/'compare.html').is_file():
        link = '<a href="compare.html">与 Qwen 对比 ↗</a>　'+link
    if folder.name=='experiment' and (folder.parent/'astra/review.html').is_file():
        link = '<a href="../astra/review.html">切换到 Astra ↗</a>　'+link
    model = ('第二部分 Qwen3-8B　/　第三部分 '+esc(cfg['model']) if cfg.get('engine')=='qwen_openai'
             else esc(cfg['model']))
    template = template.replace('__FEEDBACK_LINK__',link).replace('__BACKEND__',model)
    safe = dumps(items).replace('<', r'\u003c')
    (folder/'review.html').write_text(template.replace('__REPLAY_DATA__',safe),encoding='utf8')
    return True


def feedback_path(cfg):
    if cfg.get('engine') == 'qwen_openai':
        return 'astra-conversation' if cfg['model']=='gpt-6.3-astra' else None
    return 'conversation' if cfg['model']=='Qwen3-8B' else None


def write_html(folder, rows, summary):
    cfg = read(folder/'config.json')
    model = esc(cfg['model'])
    adapter = next((c.get('adapter') for c in cfg['warmup'] if c.get('adapter')), None)
    if adapter:
        model += ' · ' + esc(adapter)
    if cfg.get('engine')=='qwen_openai':
        model = '第二部分 Qwen3-8B　/　第三部分 '+model
    max_ms = max([1] + [r['latency_ms'] for r in rows if r['valid']])
    n = len(summary['clips'])
    stress = rows[0]['kind'] == 'stress'
    title = '停顿压力测试' if stress else ('正式配对实验' if summary['formal'] else '自录片段试跑')
    subtitle = ('同一音轨，两个画面条件。停声参照取音轨最后一个达到 −50 dBFS 的 20 毫秒帧末尾（8.80 秒）。'
                '这两段只验证管线，不能代替 12 段正式样本。' if stress else '停声参照使用每段单独标注的最后发声时刻。')
    synced = rows[0]['kind'] == 'synced'
    names = dict(CLIP)
    if synced:
        from .showcase import CASES
        title = 'CH-SIMS 原声片段联调'
        names.update({key:label for key,label,_ in CASES})
        subtitle = ('停声取原片最后一段 Silero 语音的末端，最多取片长。片尾另向感知程序输入 3 秒模拟静默，'
                    '由第一部分自动判停。五段分别独立处理，仅作联调。')
    parts = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>提前推理实验 · {title}</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f7f7f2;color:#193631;font:15px/1.65 "Microsoft YaHei",sans-serif}}
main{{max-width:1090px;margin:auto;padding:40px 26px}}h1,h2,h3,p{{margin:0}}h1{{font-size:33px;letter-spacing:-.5px;margin:8px 0}}
h2{{font-size:22px;margin:30px 0 10px}}p,small{{color:#547069}}header{{color:#176a54;display:flex;justify-content:space-between;font-size:14px}}
article{{background:white;border-radius:14px;margin:12px 0 18px;padding:18px 24px;border:1px solid #dfe6de}}
table{{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:9px 8px;border-bottom:1px solid #e6ebe6}}th:first-child,td:first-child{{text-align:left}}
th{{font-size:13px;color:#52665e;font-weight:500}}.flow{{overflow-x:auto}}
.line{{display:grid;grid-template-columns:140px 1fr 82px 110px;gap:12px;align-items:center;margin:10px 0}}
.bar{{background:#f2f3ef;height:19px;border-radius:4px;overflow:hidden;display:flex}}
i{{background:#cad8d4}}b{{background:#177c67}}.S0 b{{background:#657a87}}.S1 b{{background:#d59840}}
.num{{text-align:right;font-variant-numeric:tabular-nums}}details{{border-top:1px solid #e7eae7;padding-top:8px;margin-top:12px}}
summary{{cursor:pointer;color:#285c50}}a{{color:#156750}}.leg{{display:inline-block;height:12px;width:20px;margin:0 6px 0 10px}}
@media(max-width:680px){{main{{padding:20px 10px}}article{{padding:14px}}.line{{grid-template-columns:76px 1fr 60px 72px;gap:5px;font-size:12px}}h1{{font-size:25px}}}}
</style><main><header><span>多模态助人对话　/　{title}</span><span>{model}</span></header>
<h1>提前起草，能让首句更快出现吗？</h1>
<p>原速回放 · {n} 段视频 · {len(rows)} 次运行　{subtitle}</p>""",
"""<h2>从停声到首句显示</h2>
<p><i class="leg"></i>等待终稿可用 <b class="leg"></b>终稿就绪至首句显示　右侧为总耗时及相对 S0 节省的秒数。负数表示更慢。</p>"""]
    if stress and all(r['valid'] for r in rows) and replay_file(folder, cfg):
        parts.insert(1, '<p><a href="review.html">▶ 打开三组同步视频回放</a></p>')
    if synced and synced_file(folder,cfg):
        parts.insert(1,'<p><a href="review.html">▶ 打开原声视频，回看感知、理解与接话</a></p>')
        convo = feedback_path(cfg)
        if convo and (folder.parent/convo/'index.html').is_file():
            parts.insert(2,f'<p><a href="../{convo}/index.html">查看独立五轮对话的四次回传</a></p>')
        if cfg.get('engine')=='qwen_openai' and (folder/'compare.html').is_file():
            parts.insert(2,'<p><a href="compare.html">对比两次实测的回复与分段耗时</a></p>')
        baseline = [read(folder/(r['clip']+'-S0.json')) for r in rows if r['group']=='S0' and r['valid']]
        if baseline:
            from statistics import median
            early = sum(any(e['kind']=='version' and e['at']<t['score']['ref_clock_ms']
                            for e in t['events']) for t in baseline)
            waited = median(t['score']['input_ready_ms']-t['score']['ref_clock_ms'] for t in baseline)
            n_reuse = sum(r['reused'] for r in rows if r['group']!='S0')
            n_model = sum(r['origin']=='model' for r in rows)
            n_template = sum(r['origin']=='template' for r in rows)
            parts.insert(-1,f'<article><h3>原话什么时候可用？</h3><p>串行组有 {early}/{len(baseline)} 段在停声前收到过转写。'
                            f'停声后等到终稿的中位时间为 {seconds(waited)} 秒。两种提前起草方案共复用 {n_reuse} 次。'
                            f'全部运行中，{n_model} 条回复由模型生成，{n_template} 条来自模板。时序有效只表示上屏符合要求，仍须核对理解与回复内容。</p></article>')
    for clip in summary['clips']:
        parts.append(f'<article><h3>{esc(names.get(clip,clip))}</h3>')
        details = []
        for r in sorted((x for x in rows if x['clip']==clip), key=lambda x:x['group']):
            g = r['group']
            valid = r['valid']
            total = r['latency_ms'] if valid else 0
            wait = max(0,min(total,(r['input_ready_ms'] or 0)-r['ref_clock_ms']))
            change = '基线' if g=='S0' else ('—' if r['saved_ms'] is None else f"{r['saved_ms']/1000:+.2f} s")
            elapsed = seconds(total)+' s' if valid else '未通过'
            parts.append(f"""<div class="line {g}"><span>{g} {TITLES[g]}</span>
<div class="bar"><i style="width:{100*wait/max_ms}%"></i><b style="width:{100*(total-wait)/max_ms}%"></b></div>
<span class="num">{elapsed}</span><span class="num">{change}</span></div>""")
            link = esc(clip+'-'+g)
            details.append(f"""<p><strong>{g}</strong>　{esc(r['reply'] or r['error'])}　
<small>{'复用草稿' if r['reused'] else '未复用'} · {r['requests']} 次调用 · 作废 {r['discarded']} 次
· {esc(r['origin'])}</small>　<a href="{link}.png">上屏截图</a>　<a href="{link}.json">时间记录</a></p>""")
        parts.append('<details><summary>查看三组回复、截图与调用记录</summary>'+''.join(details)+'</details></article>')
    parts.append("""<h2>各组结果</h2><div class="flow"><table><tr><th>方案</th><th>有效</th><th>中位数 / 秒</th><th>P90 / 秒</th>
<th>2 秒内</th><th>复用</th><th>提前切轮</th><th>抢答</th><th>旧稿误用</th><th>未显示</th><th>模型请求</th><th>API 美元</th><th>验收</th></tr>""")
    for g, a in summary['groups'].items():
        verdict = {None:'—', True:'通过', False:'未通过'}[a['passed']]
        values = [g+' '+TITLES[g],f"{a['valid']}/{n}",seconds(a['p50_ms']),seconds(a['p90_ms']),
                  *[a[k] for k in ['within_2s','reused','early_cut','early','stale','missing','requests']],
                  a['api_usd'] if a['api_usd'] is not None else '待核算',verdict]
        parts.append('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in values)+'</tr>')
    parts.append("""</table></div><p>每组以全部片段统计事故和达标数。延迟只统计有效显示，P90 取排序后第 ⌈0.9n⌉ 个值。正式验收要求 12 段均有效且中位数低于 S0。</p>
<h2>怎样读这些时间</h2><p>按原速释放已测的输入记录，在浏览器播放期间实际推理。时间从音轨停声算到完整回复写入后下一帧确认可见，包含等待终稿和核验时间。每次整句呈现。第一部分提前切轮与回复提前显示分别统计。计费列不含本机或服务器算力和预热，外部 API 缺单价时不估算。</p>
<br><a href="paired.csv">逐段 CSV</a>　<a href="metrics.json">汇总指标</a>　<a href="config.json">运行配置</a></main></html>""")
    (folder/'index.html').write_text(''.join(parts), encoding='utf8')
