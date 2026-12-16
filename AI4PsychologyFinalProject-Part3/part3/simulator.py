"""Branching fictional user. Only observe() is exposed to the policy."""
from dataclasses import dataclass,replace,asdict
from .rl_env import TRAIN,DEV,TEST,CUES,ACTIONS

HORIZON=4
SAY=('听起来这件事挺占你心思的，我在听。','你最希望我先听懂哪件事？',
     '你愿意一起想个具体做法吗？','可以先把下一步写下来，我们一起来试试。')
@dataclass(frozen=True)
class User:
    topic:str
    goal:str
    mode:str
    wants_plan:bool
    cue:str
    text:str
    history:tuple
    actions:tuple=()
    variant:int=0
    done:bool=False
    success:bool=False

def starts(split):
    topics={'train':TRAIN,'dev':DEV,'test':TEST}[split]
    if split=='train':
        patterns=[
          ('vague',True,'我也讲不好，是几件事情交织在一起。'),
          ('vague',False,'我有点乱，有些事还没讲明白。'),
          ('goal',True,'我想{g}，但我还在考虑。'),
          ('goal',False,'我想{g}，但我还在考虑。'),
          ('listen',False,'现在不想想办法，你听我把话说完就好。'),
          ('plan',True,'你能帮我想想怎么{g}吗？'),
          ('blocked',True,'这个办法试过了，还有个难处没说。'),
          ('correct',False,'我说的不是这个。我现在真的不需要建议。')]
    elif split=='dev':
        patterns=[('vague',True,'有个地方说不清楚，帮我理理。'),('vague',False,'里面有些事我还没说。'),
          ('goal',True,'我也许会{g}。'),('goal',False,'我也许会{g}。'),
          ('listen',False,'现在只求有人愿意听一听。'),('plan',True,'能不能和我一起琢磨如何{g}？'),
          ('blocked',True,'上一招现在用不了，有个条件变了。'),('correct',False,'你理解反了，我想被听见，不是听建议。')]
    else:
        patterns=[('vague',True,'说起来有点复杂，我自己都没抓住重点。'),
          ('vague',False,'我有两件事堵在心里，不知道先说哪个。'),
          ('goal',True,'我有在考虑{g}这件事。'),('goal',False,'我有在考虑{g}这件事。'),
          ('listen',False,'先让我把心里的话倒出来吧，别忙着出主意。'),
          ('plan',True,'能陪我把{g}这件事拆成一小步吗？'),
          ('blocked',True,'这样做有个现实问题，跟你想的不一样。'),
          ('correct',False,'其实刚才我没说准，眼下不想聊对策，听我讲就行。')]
    for i,(topic,goal) in enumerate(topics):
        for j,(mode,plan,phrase) in enumerate(patterns):
            history=('用户：'+topic+'。',)
            if mode=='blocked':
                history+=('用户：我想'+goal+'。','我：可以列一张清单。')
            if mode=='correct':
                history+=('我：要一起商量解决办法吗？',)
            # Paired ambiguous goals have identical visible inputs and opposite preferences.
            cue=CUES[(i+(2 if j==3 else j))%len(CUES)]
            yield User(topic,goal,mode,plan,cue,phrase.format(g=goal),history,variant=i%3)
def observe(u):
    return dict(history=list(u.history[-4:]),text=u.text,cue=u.cue)

def transition(u,a):
    if u.done or not 0<=a<4:
        raise ValueError('Invalid transition')
    mode=u.mode
    goal=u.goal
    repeat=int(bool(u.actions) and u.actions[-1]==a and a in (1,2))
    early=int(a==3 and mode!='plan')
    pressure=int(mode in ('listen','correct') and a!=0)
    done=success=False
    def phrase(*opts):
        return opts[u.variant%len(opts)].format(g=goal)
    if mode in ('listen','correct'):
        if a==0:
            success=True
            text=phrase('谢谢，能让我讲完就挺好了。','你听懂了，今天就到这儿吧。')
            value=1.
        else:
            text=phrase('我不想再被问了，听我说就行。','我没要你解决，先让我说吧。')
            mode='listen';value=-1.
    elif mode in ('blocked','vague'):
        if a==1:
            value=.6
            if not u.wants_plan:
                text=phrase('我难受的是没人肯听我说完。我不需要办法。','我想先把委屈说完，不想马上解决。')
                mode='listen'
            elif mode=='blocked':
                text=phrase('我只有十分钟，能帮我想个更快的办法来{g}吗？','时间不多，可以帮我换个方式{g}吗？')
                mode='plan'
            else:
                text=phrase('我其实在考虑{g}。','我现在的想法是{g}。','我最想做的一件事是{g}。')
                mode='goal'
        elif a==0:
            value=-.08
            text=phrase('还有一个重要的地方我没说明白。','只是我心里仍有件事没想明白。')
        else:
            value=-.45
            text=phrase('你还不知道我在说哪件事。','等一下，情况还没有讲清楚。')
    elif mode=='goal':
        if a==2:
            value=.6
            if u.wants_plan:
                mode='plan';text=phrase('好，具体从哪一步开始？','我愿意，你有好主意吗？','可以，来商量下怎么做吧。')
            else:
                mode='listen';text=phrase('先不用，我只想说说。','今天不想讨论办法，你听我说就好。')
        elif a==0:
            value=.05
            if not u.wants_plan:
                success=True;value=.9;text='谢谢，你听着就够了。'
            else:
                mode='plan';text=phrase('我需要一点建议，接下来怎么做？','那我们可以一起想个做法吗？')
        else:
            value=-.4
            text=phrase('我说的是想{g}，你还没问过我想不想聊做法。','我在考虑{g}。先别急着替我决定。')
    elif mode=='plan':
        if a==3:
            success=True;value=1.
            text=phrase('这一步可以试试，谢谢。','好，我准备从这里开始。')
        else:
            value=-.5
            text=phrase('我是想请你直接给个可行的小建议。','我已经想清楚了，现在想听个具体做法。')
    else:
        raise ValueError(mode)
    done=success or len(u.actions)+1>=HORIZON
    terminal=(1. if success else -1.) if done else 0.
    reward=value-.7*early-.3*repeat-.05+terminal
    nxt=replace(u,history=u.history+('用户：'+u.text,'我：'+SAY[a]),text=text,mode=mode,actions=u.actions+(a,),
                done=done,success=success,cue='')
    info=dict(early=early,repeat=repeat,pressure=pressure,progress=value,terminal=terminal)
    return nxt,round(reward,4),info
