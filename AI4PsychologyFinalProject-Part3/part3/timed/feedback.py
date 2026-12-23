"""Replay the five fixed Part2 inputs, then verify the actual round trips on disk."""
import argparse
from html import escape
from pathlib import Path

from ..common import read
from ..pipeline import run_turn, upstream
from ..openai_backend import Part3OpenAI, add_part3_openai, openai_from_args
from .qwen import ReplayWorker


ACTIONS = {'listen': '倾听与反映', 'explore': '探索与澄清', 'permission': '征询意愿',
           'suggest': '协商小步骤', 'safety': '安全响应', 'stop': '结束'}


def check(folder):
    engine = upstream()
    from part2.demo import example_record, DIALOGUE
    records = []
    previous = None
    adapter = None
    for n in range(1, len(DIALOGUE) + 1):
        name = f'turn-{n:04d}.json'
        log = read(folder/'turns'/name)
        part2 = read(folder/'part2'/name)
        decision = log['part3']
        if not (engine.read_turn(example_record(n)) == part2['current'] == log['part1']
                and part2['previous_reply'] == previous == log['previous_reply']
                and engine.for_part3(part2['handoff']) == log['part2']
                and decision['to_part2']['assistant_reply'] == decision['reply']
                and decision['to_part2']['based_on_turn'] == log['turn_id']
                and decision['to_part2']['last_action'] == decision['action']
                and log['turn_id']+'.json' == name and log['engine'] in ('qwen','qwen_openai')
                and log['state_after']['gpu_mode'] and decision['reply']):
            raise ValueError(f'{name} 交接与反馈不一致')
        if log['engine']=='qwen_openai':
            model=log['openai_model']
            if (decision['policy'].get('served_model') != model or
                    (decision['reply_source']=='model' and decision.get('reply_api',{}).get('served_model')!=model)):
                raise ValueError('API 模型不匹配')
            identity=('qwen_openai',model)
        else:
            identity=('qwen',decision['policy']['sha256'])
        if not identity[1] or (adapter and identity != adapter):
            raise ValueError('模型配置发生变化')
        adapter = identity
        records.append(log)
        previous = decision['reply']
    return records


def report(folder):
    turns = check(folder)
    hybrid = turns[0]['engine']=='qwen_openai'
    backend = turns[0]['openai_model'] if hybrid else turns[0]['part3']['policy']['adapter']
    target = 'astra' if hybrid else 'experiment'
    articles = []
    for i, row in enumerate(turns, 1):
        d = row['part3']
        p = row['part2']
        focus = (p.get('focus') or {}).get('text') or '未提供'
        action = ACTIONS.get(d['action'], d['action'])
        origin = {'model':'模型生成','template':'模板回复'}.get(d['reply_source'], d['reply_source'])
        prev = row['previous_reply']
        feedback = ('第二部分已收到上一轮回复' if prev else '新会话') if i < len(turns) else '已收到上一轮回复，本例到此结束'
        warn = ''
        if '帮你问问老师' in d['reply']:
            warn = '<p class="warn">能力边界有误。系统没有联系老师的功能，未发送消息。可改成“要不要先一起列出落下的课程，选一门看看从哪儿补起？”</p>'
        if d['reply'].startswith('那天你是为什么没回医院'):
            warn = '<p class="warn">原话只说“没回去”。追问预设了地点，也可能让对方感到被要求解释。</p>'
        articles.append(f'''<article>
<header><h2>第 {i} 轮　{escape(action)}</h2><small>{feedback}</small></header>
<p><b>本人</b>　{escape(d['current_text'])}</p>
<p><b>理解</b>　{escape(focus)}　<small>方向 {escape(p['direction']['mode'])}</small></p>
<p class="reply">{escape(d['reply'])}　<small>{escape(origin)}</small></p>
<p>{escape(d['reason'])}</p>{warn}
<details><summary>核对回传内容</summary><p>{escape(prev or '本轮之前没有回复。')}</p>
<a href="part2/{row['turn_id']}.json">第二部分原始记录</a>　<a href="turns/{row['turn_id']}.json">本轮全记录</a></details>
</article>''')
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>收到上一句话之后 · 五轮反馈核对</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f5ef;color:#153930;font:16px/1.6 "Microsoft YaHei",sans-serif}}
main{{max-width:910px;padding:24px;margin:auto}}article{{padding:20px 24px;margin:16px 0;background:white;border:1px solid #dbe4d9;border-radius:14px}}
header{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap}}
a,summary{{color:#115b4a;cursor:pointer}}h1,h2,p{{margin:7px 0}}h1{{font-size:28px}}h2{{font-size:19px}}
small,details{{font-size:14px;color:#547168}}.reply,.warn{{padding:10px 16px;border-radius:9px;background:#e6f4ea}}
.reply{{font-size:18px}}.warn{{color:#895016;background:#fdf2e3;font-size:14px}}details{{margin-top:12px}}
</style><main><header><small>第二部分 Qwen3-8B　/　第三部分 {escape(backend)}　/　独立联调</small>
<a href="../{target}/review.html">返回五段原声回放</a></header>
<h1>五轮对话，四次回复回传</h1><p>本人发言取自第二部分的固定虚构示例。每一轮先更新理解，再由第三部分选择策略，由控制器核验回复。
下一轮读取上一轮真实输出，已逐条核对第二部分存档。此示例单独运行，不计入视频延迟统计。</p>
{''.join(articles)}</main></html>'''
    (folder/'index.html').write_text(html, encoding='utf-8')
    print('已核验', len(turns), '轮及', len(turns)-1, '次回传', folder/'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--gpu', type=int, help='从原始虚构发言运行，已有记录按会话规则复用')
    add_part3_openai(parser)
    parser.add_argument('--openai-model')
    parser.set_defaults(openai=False)
    args = parser.parse_args()
    if args.folder is None:
        args.folder=Path('private/synced')/('astra-conversation' if args.part3_openai else 'conversation')
    api=openai_from_args(parser,args)
    if args.gpu is not None:
        upstream()
        from part2.demo import example_record, DIALOGUE
        worker = ReplayWorker(args.gpu)
        if api is not None:
            worker=Part3OpenAI(worker, api)
        try:
            for i in range(1, len(DIALOGUE)+1):
                run_turn(example_record(i), args.folder, worker=worker)
        finally:
            worker.close()
    report(args.folder)


if __name__ == '__main__':
    main()
