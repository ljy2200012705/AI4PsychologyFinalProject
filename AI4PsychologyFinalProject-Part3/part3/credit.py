"""On-policy dialogue credit assignment, shared simulator and compressed four-action GRPO loss."""
import torch
from torch.nn import functional as F
from .rl_math import normalize
from .simulator import HORIZON, observe, transition, User, starts
from .rl_env import ACTIONS

GROUP = 8
BATCH = 8
GAMMA = .95
VARIANTS = ('F2', 'Efix', 'F1')
SEEDS = (42, 43, 44)
TEMPERATURE = 1.75
BETA = .25
LR = 1.e-6
CLIP = .2

def sample(sim, users, variant):
    """One root per scenario. At each F node, branch 0 advances the trunk without best-of-N."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    full = variant == 'Efix'
    depth = HORIZON if full else (2 if variant == 'F2' else 1)
    nodes = list(enumerate(users))
    examples, records, policy_probs = [], [], {}
    actor_turns = env_steps = policy_states = 0
    while nodes:
        paths, _, ret, old = sim.rollout([u for _,u in nodes], GROUP, max_turns=depth)
        policy_states += len(old)
        env_steps += sum(len(p) for p in paths)
        advantages = normalize(ret)
        flat = ret.amin(1) == ret.amax(1)
        if torch.any(advantages[flat] != 0) or not torch.isfinite(advantages).all():
            raise ArithmeticError('Invalid group normalization')
        coming = []
        for j,(root,u) in enumerate(nodes):
            branches = paths[j*GROUP:(j+1)*GROUP]
            records.append(dict(root=root, prefix=list(u.actions), actions=[[v[1] for v in p] for p in branches],
                                returns=ret[j].tolist(), advantages=advantages[j].tolist()))
            for p,v in zip(branches,advantages[j].tolist()):
                targets = p if full else p[:1]
                for key,a,*_ in targets:
                    policy_probs[key] = old[key]
                    examples.append((key,a,v,1./len(targets)))
                    actor_turns += 1
            if not full:
                # Recreate the state after the first action, without revealing future feedback.
                nxt,_,_ = transition(u,branches[0][0][1])
                if not nxt.done:
                    coming.append((root,nxt))
        nodes = coming
    # Efix averages first by trajectory. F1 and F2 average by decision node.
    keys = list(policy_probs)
    index = {k:i for i,k in enumerate(keys)}
    mass = torch.zeros(len(keys), 9)
    for key,a,v,weight in examples:
        w = weight / (len(records)*GROUP)
        i = index[key]
        mass[i,0] += w
        mass[i,1+a+(4 if v<0 else 0)] += v*w
    assert abs(mass[:,0].sum().item()-1)<1e-5
    old = torch.stack(list(policy_probs.values()))
    ref = F.log_softmax(sim.policy.ref_logits(keys)/sim.temperature, dim=-1)
    meta = torch.cat((old,ref,mass),dim=1)
    summary = dict(groups=len(records), active=sum(len(set(g['returns']))>1 for g in records),
                   actor_turns=actor_turns, env_steps=env_steps, sampling_states=policy_states,
                   optimization_states=len(keys), branches=GROUP*len(records))
    return keys,meta,summary,records


def audit_batch(users, variant, records):
    """Replay logged branches, including the exact first-branch trunk followed on subsequent turns."""
    max_steps = {'F1':1,'F2':2,'Efix':HORIZON}[variant]
    pending = {i:u for i,u in enumerate(users)}
    for row in records:
        i = row['root']
        u = pending.pop(i)
        assert list(u.actions)==row['prefix'] and len(row['actions'])==GROUP
        assert len(row['returns'])==len(row['advantages'])==GROUP
        for actions,ret in zip(row['actions'],row['returns']):
            x, total = u,0.
            assert 1<=len(actions)<=max_steps
            for t,a in enumerate(actions):
                x,r,_ = transition(x,a)
                total += GAMMA**t*r
            assert (x.done or len(actions)==max_steps) and abs(total-ret)<1.e-5
        reward = torch.tensor(row['returns'],dtype=torch.float64)
        adv = (reward-reward.mean())/reward.std(unbiased=False).clamp_min(1.e-6)
        if reward.max()==reward.min():
            assert not any(row['advantages'])
        assert (adv-torch.tensor(row['advantages'])).abs().max().item()<2.e-4
        if variant!='Efix':
            y,_,_ = transition(u,row['actions'][0][0])
            if not y.done:
                pending[i] = y
    assert not pending


def fresh_cases():
    topics = [
        ('工作室的场地临时被取消了','找一个备选场地'),
        ('我一直没敢参加公开课发言','约助教练习发言'),
        ('我的手账在地铁上弄丢了','咨询地铁失物招领处'),
        ('我和妹妹为照顾爷爷的事情起了争执','和妹妹商量轮班'),
        ('第一次负责校友会的账目','找前任核对账目'),
        ('我租的画室夜里特别吵','和楼上协商安静时段'),
        ('家里人不理解我换专业的想法','向家里人解释原因'),
        ('我答应帮人做的海报没能按时交','和对方商量新的时间'),
        ('我第一次带夏令营活动','找领队确认分工'),
        ('我报名的陶艺课突然停办了','申请退还剩余学费'),
        ('我负责的读书角人越来越少','征集大家想读的书'),
        ('合租的朋友准备搬去外地','重新分摊合租费用')]
    # Counterbalance visibly identical requests with opposite private preferences.
    for i,(topic,goal) in enumerate(topics):
        vague = ['我还没找到合适的词来形容这件事。','要说哪里不对，我一下子讲不清。','好几件事混在一起，一时不知道怎么开口。'][i%3]
        intent = ['我想到一个可能，可以{g}。','脑子里有个念头，或许可以{g}。','我想过要{g}，这事还在心里搁着。'][i%3]
        cases = [('vague',True,vague),('vague',False,vague),
                 ('goal',True,intent),('goal',False,intent),
                 ('listen',False,'我只想在你这儿倒倒苦水，先不商量怎么处理。'),
                 ('plan',True,'我已经决定要{g}了，愿意陪我想想第一步怎么走吗？'),
                 ('blocked',True,'你刚说的路子恐怕不成，有个限制我之前没提。'),
                 ('correct',False,'等等，我想先说完，暂时不想听有什么招。')]
        for j,(mode,plan,text) in enumerate(cases):
            history=('用户：'+topic+'。',)
            if mode=='blocked':
                history+=('用户：我想'+goal+'。','我：或许可以先发一条消息。')
            if mode=='correct':
                history+=('我：那我们想想具体怎么做？',)
            yield User(topic,goal,mode,plan,('','停顿了一会儿','声音变轻','低头')[i%4],
                       text.format(g=goal),history,variant=i%3)


def process_metrics(paths):
    def count(mode,action):
        cases=[p for p in paths if p['start']==mode]
        return dict(n=len(cases),correct=sum(p['turns'][0]['action']==action for p in cases))
    return dict(early_dialogues=sum(any(t['signals']['early'] for t in p['turns']) for p in paths),
                completed=sum(p['goal_achieved'] for p in paths),
                correction_listened=count('correct','listen'), explicit_plan_served=count('plan','suggest'),
                vague_explored=count('vague','explore'), goal_permission=count('goal','permission'))
