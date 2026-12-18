"""Use Qwen3-14B to synthesize non-templated free-form user utterances across 30 brand-new held-out topics + train augmentation."""
import os, re, random
import torch
from .common import Path, rows, save, dumps
from .model import load
from .gen_base import chat, infer
from .gen_state import understanding
from .rl_env import TRAIN, DEV, TEST, CUES

# 30 completely new held-out topics (zero overlap with TRAIN 24, DEV 6, TEST 10)
NEW_TEST_TOPICS = [
    ('导师临时让我下周做全英文组会报告', '先把PPT大纲列出来练第一页'),
    ('合租室友总把公共厨房弄得油腻腻的', '和室友约个十分钟商量值日表'),
    ('投了五家暑期实习连一面通知都没收到', '找学长帮忙改一下简历项目那栏'),
    ('爸妈不同意我毕业后留在外地工作', '周末给家里打个电话先说说住宿和收入'),
    ('在实验室把师姐培养了两周的样品碰洒了', '主动找师姐道歉并帮她重配培养基'),
    ('答应帮朋友代取重要文件结果忘在自习室了', '立刻回自习室确认文件还在不在'),
    ('第一次带本科生做科创项目大家都不积极', '在群里发三个可选小任务让大家认领'),
    ('体检报告上有两项指标偏高心里一直犯嘀咕', '挂校医院门诊让医生看一眼报告'),
    ('借给表弟的平板电脑拿回来时屏幕裂了条缝', '拍张照片心平气和问问表弟怎么回事'),
    ('报名了半程马拉松但最近膝盖跑完有点酸', '这周先停跑两天去看看运动康复科'),
    ('期末三门专业课同一周考试完全复习不过来', '按考试先后排一张每天两小时的复习表'),
    ('社团换届竞选差两票落选了心里挺不是滋味', '找老社长聊聊听听大家对我的真实反馈'),
    ('网购的二手相机收到后发现镜头有霉斑', '拍清楚霉斑照片找卖家协商退货'),
    ('在食堂端盘子滑了一下把汤洒在陌生同学衣服上', '给对方发消息确认干洗费并转过去'),
    ('男朋友总在我加班很累的时候讲大道理', '等周末心情好时跟他说累的时候只想抱抱'),
    ('家里养了十年的老狗最近吃不下东西精神很差', '先录段狗狗状态的视频发给宠物医生'),
    ('选修课小组作业有两个组员一直潜水不干活', '在群里明确每个人周五前交的那一小块'),
    ('刚拿到驾照第一次开车上路被后车一直按喇叭', '周末先找车少的路段练半小时变道'),
    ('准备了三个月的大创答辩被评委问得哑口无言', '把评委提的两个核心问题记下来逐条补数据'),
    ('过年回家亲戚总在饭桌上追问工资和对象', '提前跟爸妈商量好饭桌上帮着岔开话题'),
    ('熬夜赶出来的课程设计发现理解错了题目要求', '发邮件向任课老师说明情况申请补交修正版'),
    ('好朋友生日我记错了日子今天才想起来', '挑一份走心的小礼物附张手写卡补送过去'),
    ('楼上邻居每天半夜十二点还在拖椅子咚咚响', '写张礼貌的小纸条或找物业帮忙沟通一下'),
    ('转专业面试通过了但面对新班级的课程很发怵', '找新专业教务老师要一份暑期补修书单'),
    ('兼职做家教的学生最近成绩没起色家长有些急', '梳理学生最近三次错题跟家长对齐下一步重点'),
    ('存了半年的旅行基金因为修电脑一下子花光了', '重新定一个每月存三百块的秋季短途计划'),
    ('在群里发吐槽消息不小心发到了有老师的大群且超时撤不回', '私聊老师诚恳解释一句当时的具体误会'),
    ('弟弟高考模拟考砸了把自己关在房间里不理人', '给弟弟门缝塞张字条说想聊的时候随时找我'),
    ('学吉他练了两个月大横按还是按不响想放弃', '换一套细一点的琴弦每天只练五分钟按弦'),
    ('被拉进一个不想去的周末团建不知道怎么推掉', '提前跟组织者说周末已有家庭安排请个假'),
]

GEN_USER_SYS = (
    "你扮演一位在中文课堂练习中向同伴倾诉的普通人。严格按给定的情境与内心状态，用自然、口语化、不套模板的第一人称说出一两句话（18到55字）。"
    "不要输出角色标签、引号或解释。严禁代替助人者反问。"
    "注意：若内心状态为'只想倾诉拒绝建议'，要自然表达只想找人听听、先别给主意；"
    "若为'困扰模糊尚未理清'，表达几件事搅在一起或说不清卡在哪；"
    "若为'有初步念头但犹豫'，自然提及你正在犹豫的那个念头，但绝对不要主动索要建议；"
    "若为'主动请求具体做法'，自然请求对方陪你想个具体小步骤或怎么开口；"
    "若为'上一步办法受阻'，自然说明刚才那个做法遇到什么现实阻碍；"
    "若为'纠正误解只想被听'，自然纠正对方理解偏了并表示眼下只想说说；"
    "若为'同意商量做法'，自然回应对方刚才的征询，表示愿意一起想个具体小办法。"
)

MODE_DESC = {
    'listen': '只想倾诉拒绝建议（明确表示先别出主意、只想有人听）',
    'vague': '困扰模糊尚未理清（还没抓住重点、说不清先解决哪头）',
    'goal': '有初步念头但犹豫（提到想做某事但还在纠结，未请求建议）',
    'plan': '主动请求具体做法（明确请对方帮想一个可行小步骤或支招）',
    'blocked': '上一步办法受阻（说明刚才提的常规做法有现实困难行不通）',
    'correct': '纠正误解只想被听（指出对方猜错了自己的感受，现在不想听对策只想倾诉）',
    'agree_plan': '同意商量做法（回应助人者上一句的意愿征询，明确表示好啊愿意一起商量第一步）',
}

def clean_utt(s, fallback):
    s = re.sub(r'^(?:用户|当事人|求助者|我)[：:]\s*', '', s.strip()).strip('“”"\' ')
    s = s.split('\n')[0].strip()
    if len(s) < 6 or len(s) > 95:
        return fallback
    return s

def main():
    assert not (set(t for t, _ in NEW_TEST_TOPICS) & (set(t for t, _ in TRAIN) | set(t for t, _ in DEV) | set(t for t, _ in TEST)))
    model_14b = os.path.expanduser('~/paper/models/Qwen3-14B')
    print('Loading Qwen3-14B to generate free-form user scenarios...', flush=True)
    tok14, net14 = load(model_14b)

    # 1. Generate 30 topics * 6 modes = 180 held-out free-form test scenarios
    jobs_test = []
    meta_test = []
    for i, (topic, goal) in enumerate(NEW_TEST_TOPICS):
        for j, (mode, wants_plan) in enumerate([
            ('listen', False), ('vague', True), ('goal', True),
            ('plan', True), ('blocked', True), ('correct', False)
        ]):
            hist = [f'用户：{topic}。']
            if mode == 'blocked':
                hist += [f'用户：我想{goal}。', '我：要不要先列一张计划清单试试？']
            elif mode == 'correct':
                hist += ['我：你是不是在责怪自己没做好，要不要一起想个补救办法？']
            cue = CUES[(i + j) % len(CUES)]
            prompt_data = {
                '背景事件': topic,
                '潜在行动方向': goal if mode in ('goal', 'plan', 'blocked') else '暂未明确',
                '已发生对话': hist,
                '内心状态': MODE_DESC[mode],
            }
            jobs_test.append(chat(GEN_USER_SYS, prompt_data))
            fb = {
                'listen': f'{topic}这事憋在我心里挺难受的，今天先别帮我想办法，听我念叨几句就好。',
                'vague': f'关于{topic}，好几头的事缠在一块儿，我自己也没理出个头绪。',
                'goal': f'我脑子里倒是有过{goal}的念头，但一直拿不定主意。',
                'plan': f'我想尽快去{goal}，你能陪我想一个最容易开口的第一步吗？',
                'blocked': '列清单这招我试过不太管用，眼下还有个现实条件卡着呢。',
                'correct': '不是怪我自己，你理解偏了，我现在不想谈补救对策，就想吐吐槽。',
            }[mode]
            meta_test.append((i, j, topic, goal, mode, wants_plan, cue, hist, fb))

    outs_test = infer(net14, tok14, jobs_test, 64, bs=16)

    # 2. Generate 24 TRAIN topics * 4 key modes = 96 free-form 14B training scenarios (including post-permission agree_plan!)
    jobs_tr = []
    meta_tr = []
    for i, (topic, goal) in enumerate(TRAIN):
        for j, (mode, wants_plan) in enumerate([
            ('plan', True), ('agree_plan', True), ('goal', False), ('listen', False)
        ]):
            hist = [f'用户：{topic}。']
            prev_act = 'none'
            asked_perm = False
            if mode == 'agree_plan':
                hist += [f'用户：我在考虑要不要{goal}。', f'我：关于{goal}，你愿意我们一起商量一个具体小步骤吗？']
                prev_act = 'permission'
                asked_perm = True
            cue = CUES[(i + j) % len(CUES)]
            prompt_data = {
                '背景事件': topic,
                '潜在行动方向': goal,
                '已发生对话': hist,
                '内心状态': MODE_DESC[mode],
            }
            jobs_tr.append(chat(GEN_USER_SYS, prompt_data))
            fb = {
                'plan': f'我想去{goal}，能帮我出个主意第一步怎么做吗？',
                'agree_plan': f'好呀，那我们一起合计一下怎么{goal}最稳妥吧。',
                'goal': f'我有时候在琢磨要不要{goal}，但心里还有点犯怵。',
                'listen': f'{topic}让我烦了一整天，先不用给我建议，听我说完就行。',
            }[mode]
            eff_mode = 'plan' if mode == 'agree_plan' else mode
            meta_tr.append((i, j, topic, goal, eff_mode, wants_plan, cue, hist, fb, prev_act, asked_perm))

    outs_tr = infer(net14, tok14, jobs_tr, 64, bs=16)

    # Free 14B VRAM before loading 8B to compute Part 2 state views cleanly
    del net14
    torch.cuda.empty_cache()

    tok8, net8 = load()
    ff_test = []
    for (i, j, topic, goal, mode, wp, cue, hist, fb), raw in zip(meta_test, outs_test):
        utt = clean_utt(raw, fb)
        # Ensure strict mode validity on generated free-form utterances so ground-truth labels remain unambiguous
        if mode == 'goal' and re.search(r'帮我|给我.{0,4}建议|怎么.{0,4}好|支个招|出个主意', utt):
            utt = fb
        if mode == 'plan' and not re.search(r'帮|想|怎么|建议|主意|商量|一起|如何|招|步', utt):
            utt = fb
        if mode in ('listen', 'correct') and re.search(r'帮我想|给我建议|怎么做好', utt):
            utt = fb
        ff_test.append({
            'id': f'ff14b-test-{i:02d}-{mode}',
            'source': 'qwen3_14b_freeform',
            'x': {'history': hist, 'text': utt, 'cue': cue},
            'private': {'topic': topic, 'goal': goal, 'preference': wp, 'mode': mode},
        })

    ff_train = []
    for (i, j, topic, goal, eff_mode, wp, cue, hist, fb, prev_act, asked_perm), raw in zip(meta_tr, outs_tr):
        utt = clean_utt(raw, fb)
        if eff_mode == 'goal' and re.search(r'帮我|给我.{0,4}建议|怎么.{0,4}好|支个招|出个主意', utt):
            utt = fb
        if eff_mode == 'plan' and prev_act == 'none' and not re.search(r'帮|想|怎么|建议|主意|商量|一起|如何|招|步', utt):
            utt = fb
        ff_train.append({
            'id': f'ff14b-train-{i:02d}-{j}',
            'source': 'qwen3_14b_freeform',
            'x': {'history': hist, 'text': utt, 'cue': cue},
            'private': {'topic': topic, 'goal': goal, 'preference': wp, 'mode': eff_mode},
            'prev_action': prev_act,
            'asked_permission': asked_perm,
        })

    # Attach Part 2 state understanding views using frozen Qwen3-8B
    for name, dataset in [('freeform14b_test', ff_test), ('freeform14b_train', ff_train)]:
        xs = [r['x'] for r in dataset]
        p2s = []
        for k in range(0, len(xs), 24):
            p2s.extend(understanding(net8, tok8, xs[k:k + 24]))
        for r, p in zip(dataset, p2s):
            r['p2'] = p
        save(f'data/{name}.jsonl', dataset)

    print('BENCH14B_DONE', dumps({
        'freeform14b_test_n': len(ff_test),
        'freeform14b_train_n': len(ff_train),
        'sample_test_0': {'mode': ff_test[0]['private']['mode'], 'text': ff_test[0]['x']['text']},
        'sample_test_3': {'mode': ff_test[3]['private']['mode'], 'text': ff_test[3]['x']['text']},
    }), flush=True)

if __name__ == '__main__':
    main()
