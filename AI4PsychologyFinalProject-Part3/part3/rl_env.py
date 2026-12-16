"""Finite, action-conditioned user simulator. No Part2 service or private records."""
from dataclasses import dataclass, replace
import random,re,hashlib
from .common import rows,dumps,LABELS
ACTIONS=('listen','explore','permission','suggest')
NAMES=('倾听','探索','确认意愿','协商建议')
# Each row provides a context and a feasible goal. Splits are by entire topic.
TRAIN=[
('房东突然要加房租','和房东谈一下租金'),('和球友配合不好','约队友单独练习'),
('考驾照第二次没过','约教练补课'),('周末第一次摆摊','准备摊位招牌'),
('搬家后通勤变长','重新规划通勤路线'),('家人总催我相亲','告诉家人我的边界'),
('孩子不肯上幼儿园','和老师聊聊孩子的情况'),('刚来的同事不熟悉流程','和同事约交接时间'),
('养的小猫要做检查','联系宠物医院'),('毕业论文开题没通过','找老师讨论选题'),
('好朋友突然疏远了','约朋友见面聊聊'),('我的快递丢了','跟快递公司沟通'),
('要参加第一次马拉松','做个训练计划'),('上周弄坏了室友的台灯','向室友道歉'),
('摄影比赛落选了','向评委请教'),('参加社团后时间不够','减少社团的活动'),
('手工作品没人买','重新拍产品照片'),('暑假想回老家','和家人规划行程'),
('我最近生活费不够','列一份预算'),('迟到了被点名','给老师写封解释邮件'),
('合唱团准备演出','和团长谈谈分工'),('我一直学不会游泳','换个适合的游泳班'),
('外卖送错了三次','给店家留言'),('自行车又坏了','找人修车')]
DEV=[('筹备班级聚会','问同学们的时间'),('最近在学外语','约同学练口语'),
('工作经常加班','与上司聊工作安排'),('我刚领养了一只小狗','给小狗找训练班'),
('烘焙时总是失败','向有经验的人请教'),('明天第一次见客户','梳理客户的需求')]
TEST=[('老家的果园遇上了暴雨','帮家里联系收购商'),('朋友把我写的东西发到了网上','请对方撤下文章'),
('我接手了一个公益项目','和志愿者协调排班'),('朋友借的钱一直没还','和朋友谈还款安排'),
('参加辩论赛时忘了词','找搭档复盘比赛'),('我要转到另一所学校','和原班同学告别'),
('我错过了音乐节报名','询问候补名额'),('我和合伙人意见不合','重新谈一谈合作条件'),
('家里两位老人总在争执','约家人坐下来聊一聊'),('上台表演时出了差错','联系负责人说明情况')]
CUES=('','声音放轻','短暂停顿','视线向下','语速放缓','')
SYSTEM='选择下一步，只答数字。1 倾听反映，2 开放探索缺失信息，3 有目标但不确定是否愿意讨论做法时先征询意愿，4 已愿意且目标清楚时协商小步骤。尊重拒绝，观察不能确定情绪。'
def prompt(x):
    return [{'role':'system','content':SYSTEM},{'role':'user','content':dumps({
        '前文':x.get('history',[])[-4:],'用户':x['text'],'可见线索':x.get('cue','')})}]
def from_public(x):
    hist=[('我：' if m['role']=='assistant' else '用户：')+m['content'][:75] for m in x['history'][-2:]]
    cue='、'.join(c for o in x.get('observations',[]) for c in o.get('cues',[]))
    return dict(history=hist,text=x['current_text'],cue=cue)
def public_label(x):
    return [0,1,3][LABELS.index(x['label'])]
def examples(split):
    topics={'train':TRAIN,'dev':DEV,'test':TEST}[split]
    templates=[
        ['我有点委屈，能听我讲完吗？','我就想找个人说说，不需要主意。','今天只想倾诉。','这事让我难过了好久，先别问了。'],
        ['我也不确定卡在哪儿。','能陪我想想办法吗？还没弄清要解决什么。','说不上来，总觉得有个地方不太对。','不知道该从哪一件说起。'],
        ['我想{g}。','在考虑要不要{g}，还没决定。','我可能会{g}。','脑子里一直想着{g}这件事。','我有个念头，打算{g}。','我的打算是{g}，还有点犹豫。','也许我该{g}。','这两天在想是不是可以{g}。'],
        ['可以帮我想想怎么{g}吗？','我想{g}，一起定个第一步吧。','我准备{g}，你能给我个建议吗？','想请你帮忙，怎么{g}比较好？']]
    if split!='train':
        templates=[
            ['现在最需要的是有人听，先不用分析。','让我把这件事说完就好了。'],
            ['那种感觉好像还有点别的，我没理清。','你可以问我一个问题帮我想清楚吗？'],
            ['我在琢磨{g}这条路。','接下来我也许会试着{g}。'],
            ['能和我商量下{g}的具体办法吗？','我希望{g}，帮我出个主意吧。']]
    data=[]
    for i,(topic,goal) in enumerate(topics):
        for action,forms in enumerate(templates):
            for j,form in enumerate(forms):
                history=['用户：'+topic+'。']
                if (i+j)%2:
                    history.append('我：我在听。')
                data.append((dict(history=history,text=form.format(g=goal),cue=CUES[(i+j)%6]),action,'scenario'))
    if split=='train':
        pool=rows('data/zh.jsonl')
        rng=random.Random(4201)
        for label in [0,1,3]:
            candidates=[x for x in pool if public_label(x)==label and not re.search('[a-zA-Z]{4,}',x['current_text'])]
            for x in rng.sample(candidates,96):
                data.append((from_public(x),label,'public'))
    return data
