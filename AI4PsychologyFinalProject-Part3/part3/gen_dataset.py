"""Construct the generative training set and independent topic splits."""
import re,random
from collections import Counter
from .gen_base import chat
from .gen_state import understanding
from .common import rows,save,dumps,read
from .rl_env import TRAIN,DEV,TEST,CUES
from .simulator import starts,observe

STEPS=['写下你能接受的月租上限','发一句“练习结束后能单独聊两分钟吗”','查一下最近能补考的日期',
       '把摊位最想卖的一样东西写在纸上','看看明天有没有少换乘一次的路线','写一句“相亲这件事我想自己决定”',
       '给老师发条消息，约个方便通话的时间','给同事发两个你方便交接的时间','查一下附近一家宠物医院的联系电话',
       '把开题反馈里最不清楚的一条圈出来','发一句“好久没单独聊了，周末散散步吗”','把订单号和送错的地方写成一句留言',
       '选一天留十分钟试跑，感受一下节奏','写下你最想道歉的那件小事','问问评委哪一处最值得改进','挑一次最容易请假的活动',
       '找个窗边给一件作品拍张近照','问家里人哪一天出发最方便','记下这周一定要花的一笔钱',
       '用“老师好，今天迟到耽误了上课，很抱歉”开个头','问团长哪一项准备工作最需要帮忙',
       '问问泳馆能不能试听一节慢节奏的课','写一句“您好，这几次收到的餐和订单不一样”',
       '问附近一家车行今天能不能检查一下']
DEV_STEPS=['发两个候选时间给一位同学','约一位同学试着聊五分钟','记下最近一次加班的原因','问一家训练班能否试听','记下上次没做好的环节','写下最想向客户确认的一个需求']
ACTIONS=['listen','explore','permission','suggest']

def authored(split):
    topics=TRAIN if split=='train' else DEV
    steps=STEPS if split=='train' else DEV_STEPS
    assert len(steps)==len(topics)
    for i,((t,g),step) in enumerate(zip(topics,steps)):
        versions=[
          [('我有些烦，只想有人听我说一会儿。','嗯，'+t+'，这事让你烦了好一阵。我在听。'),
           ('不是在怪自己，只是有些失落。','谢谢你纠正我。你说的是失落，我听到了。'),
           ('今天先别给我建议了，我想慢慢说。','好，先把办法放一放。你慢慢说，我在。')],
          [('心里有好几件事挤在一起，不知道该从哪里说。','说到“'+t+'”，哪一件事最占你的心思？'),
           ('之前那个做法不太适合我，还有个难处。','刚才的办法对你来说，最难做到的是哪一点？'),
           ('想解决，可我连卡在哪里都没弄清楚。','最近哪一个具体的时刻让你觉得卡住了？')],
          [('我在想要不要'+g+'。','你提到了'+g+'。愿意和我一起想想具体怎么做吗？'),
           ('我也许会试着'+g+'，还没决定。','想一起商量一下，还是先把你的顾虑说完？'),
           ('我想'+g+'，但有些犹豫。','关于'+g+'，你想听听我的想法吗？')],
          [('能帮我想想怎么'+g+'吗？','要不要先'+step+'？'),
           ('我想'+g+'，能给我个具体的建议吗？','可以先'+step+'，你觉得合适吗？'),
           ('好啊，一起想一个今天能试的小步骤吧。','我们可以先'+step+'。这个起点怎么样？')]]
        for a,forms in enumerate(versions):
            for j,(text,reply) in enumerate(forms):
                if split=='dev' and j==2:
                    continue
                history=['用户：'+t+'。']
                if a==3 and j==2:
                    history+=['用户：我想'+g+'。','我：愿意一起商量第一步吗？']
                elif a==1 and j==1:
                    history+=['用户：我想'+g+'。','我：要不要先试试安排一个固定时间？']
                elif a==0 and j==1:
                    history+=['我：你是在怪自己吗？']
                elif (i+j)%2:
                    history+=['我：嗯，我在听。']
                yield dict(id=f'{split}-{i}-{a}-{j}',source='authored',x=dict(history=history,text=text,cue=CUES[(i+j)%6]),
                           target=dict(action=ACTIONS[a],reply=reply))

def scenarios(split):
    # Hidden fields never enter state or policy messages.
    result=[]
    for i,u in enumerate(starts(split)):
        result.append(dict(id=f'rl-{split}-{i}',x=observe(u),
                           private=dict(topic=u.topic,goal=u.goal,preference=u.wants_plan,mode=u.mode)))
    return result

def main():
    from .model import load
    teacher=rows('data/teacher.jsonl')
    assert len(teacher)==read('data/teacher.json')['n']
    teacher=[r for r in teacher if not re.search(r'自杀|强奸|光着|裸|毒品|死|杀了|死亡|性侵|性行为|自残|抑郁症|绝食|吸毒|他妈的|精神病|药物|治疗|诊断|你好，你怎么样|希望你一切安好',dumps(r['x']))]
    # Preserve literal targets and cap overrepresented action frequencies in rewritten material.
    random.Random(40).shuffle(teacher)
    teacher.sort(key=lambda r:r['source']!='literal')
    public=[r for a in ACTIONS for r in [v for v in teacher if v['target']['action']==a][:75]]
    sets={'sft':public+list(authored('train')),'dev':list(authored('dev'))}
    for split in ('train','dev','test'):
        sets['rl_'+split]=scenarios(split)
    assert not (set(TRAIN)&(set(DEV)|set(TEST)) or set(DEV)&set(TEST))
    train={dumps(r['x']) for r in sets['sft']+sets['rl_train']}
    assert not train.intersection(dumps(r['x']) for r in sets['dev']+sets['rl_dev']+sets['rl_test'])
    tok,net=load()
    stats={}
    cache={}
    for name,group in sets.items():
        pending={dumps(r['x']):r['x'] for r in group if dumps(r['x']) not in cache}
        xs=list(pending.values())
        for i in range(0,len(xs),24):
            part=xs[i:i+24]
            states=understanding(net,tok,part)
            cache.update({dumps(x):p for x,p in zip(part,states)})
            print('part2',name,min(i+24,len(xs)),len(xs),flush=True)
        for r in group:
            p=cache[dumps(r['x'])]
            r['p2']=p
        stats[name]=dict(n=len(group),fallback=sum(r['p2']['fallback'] for r in group),
            actions=Counter(r['target']['action'] for r in group if 'target' in r),
            sources=Counter(r['source'] for r in group if 'source' in r),cues=sum(bool(r['x']['cue']) for r in group))
        save('data/'+name+'.jsonl',group)
    save('data/prepared.json',stats)
    print(dumps(stats))
if __name__=='__main__':
    main()
