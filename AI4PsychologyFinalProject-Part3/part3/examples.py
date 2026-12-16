"""Fictional rehearsal only. Gold/actor information stays in a separate file."""
from .common import LABELS, NAMES, save, Path
from .bridge import simulated, from_part1, ROOT

SCENES=[
 ('她在外地住院，我这几天总是睡不好。','大家总在教我怎么办，可我现在只想有人听听。我就是想她了。','我就是想她了。','希望有人听自己说想念妈妈',0),
 ('妈妈住院两周了，我在外地上学。','她叫我好好上课，可我总觉得，我该在医院。','我该在医院。','还说不清为何放不下，愿意谈一谈',1),
 ('我和舍友因为熄灯时间吵了一架。','明天还得见面，你能陪我想想怎么开口吗？','你能陪我想想怎么开口吗？','希望一起想一句开场白',2),
 ('课题又被退回来，大家都在催我。','我真的累了，今天不想讨论修改，就想说说。','今天不想讨论修改，就想说说。','倾诉疲惫，暂时不讨论方案',0),
 ('我拿到了那个实习机会。','本来盼了很久，可看到邮件的时候，我心里怪怪的。','我心里怪怪的。','想弄清自己矛盾的感受',1),
 ('明天要做课程展示，我还没有准备好。','我现在有点乱，你能帮我一起排一下今晚的顺序吗？','你能帮我一起排一下今晚的顺序吗？','希望一起安排准备顺序',2),
 ('我换了个校区，身边都是陌生人。','刚才路过以前常去的食堂，我突然特别想念以前的朋友。','我突然特别想念以前的朋友。','希望有人理解想念朋友',0),
 ('实习的时候，带我的学姐说我进步挺大。','我说了谢谢，回去想想，又总觉得哪里不对。','又总觉得哪里不对。','想多谈谈这句话带来的感受',1),
 ('我想找导师谈谈最近的进度。','我怕说得太乱，可以一起把第一句话写出来吗？','可以一起把第一句话写出来吗？','希望一起准备第一句话',2),
 ('我一直在为这次比赛练习。','差了一分就能进决赛，我真的很失落，想找人说说。','我真的很失落，想找人说说。','希望有人听见失落',0),
 ('上周我搬出了宿舍，终于有自己的空间了。','本来该松口气的，可现在，我也不知道怎么说。','我也不知道怎么说。','想梳理搬离后的复杂体验',1),
 ('我答应了两个小组的任务，时间撞了。','我想和一个组商量换时间，能帮我想个办法吗？','能帮我想个办法吗？','想一起讨论怎样协商时间',2)]
CONDITIONS=['正常','句前停顿约 1.2 秒','后半句放轻','后半句出画，保留声音']
def make():
    tasks=[]; sheets=[]; examples=[]
    for i,(history,text,focus,need,label) in enumerate(SCENES):
        case=f'cn-{i+1:02}'
        cond=i%4
        o=dict(text=focus,segment_id='turn-0001-s02')
        if cond==1:
            o['pause_before_ms']=1200
        if cond==2:
            o['loudness_trend']='quieter'
        if cond==3:
            o['available']={'video':False}
        meta=dict(session_id=case,turn_id='turn-0001',history=[dict(role='user',content=history)],current_text=text,observations=[o],
                  understanding={'confirmed_needs':[phrase for phrase in ['想找人说说','今天不想讨论修改','只想有人听听'] if phrase in text]})
        examples.append(simulated(meta))
        tasks.append(dict(id=case,actor=i//4+1,condition=CONDITIONS[cond],history=meta['history'],script=text,focus=focus,intention=need,design_label=LABELS[label]))
        if i==1:
            save('examples/part2.json',meta)
        sheets.append(f'| {case} | {i//4+1} | {CONDITIONS[cond]} | {history} | {text.replace(focus,"**"+focus+"**")} | {need} |')
    save('examples/roles.json',tasks)
    save('examples/rehearsal.jsonl',examples)
    Path('docs/录制说明.md').write_text("""# 12 段虚构模拟发言

三位成年组员自愿参加，每人四段。先确认同意录制、处理和回放的范围，单独征求对外展示许可。不要填真实病史或个人身份信息。按编号分目录，仅录“本轮”栏，前文作为历史输入。粗体标出改变说法或出画的位置。第二位标注者只看前文和回放，不看角色说明或预设标签。

| 编号 | 演员 | 条件 | 前文 | 本轮 | 角色当下希望 |
|---|---|---|---|---|---|
"""+'\n'.join(sheets)+'\n\n每段说完再留三秒安静时间。每段的 Part1 输出存到 private/recordings/cn-01/turn-0001.json 等对应目录。多轮误切时重录，不能把同一段拆作多个测试样本。标签由扮演者和另一名组员独立记录，表格中的预设需要仅供演练。\n',encoding='utf8')
    sample=ROOT/'results/final_v3/replay/speaker1_quieter/turn-0001.json'
    if sample.exists():
        save('examples/part1-demo.jsonl',[from_part1(__import__('json').loads(sample.read_text(encoding='utf8')),session='speaker1_quieter')])
if __name__=='__main__':
    make()
