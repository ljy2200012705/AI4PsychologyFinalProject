"""Scripted Part2 snapshots. Expected actions remain outside model input."""
from .common import save, Path, dumps
from .loop import text_turn,respond
SCENARIOS={
'医院来电 · 纠正后再协商':[
 ('妈妈住院两周了，我总觉得我该在医院。',dict(focus='我该在医院',known_facts=['妈妈住院两周了'],uncertain_points=['最放不下的是哪件事']),'explore'),
 ('不是担心她的病情。我难受的是没接到她的电话。我想给她发消息。',dict(correction=True,focus='那通没接到的电话',goal_quote='给她发消息',uncertain_points=[]),'permission'),
 ('好。',dict(focus='给妈妈发消息',uncertain_points=[]),'suggest'),
 ('这样不太行，我不方便发消息。',dict(focus='为何不方便',uncertain_points=['发消息哪里不方便']),'explore'),
 ('她的手机在爸爸那。我想给爸爸打电话，可以陪我想想怎么开口吗？',dict(correction=True,goal_quote='给爸爸打电话',known_facts=['她的手机在爸爸那'],intent='plan',need_quote='可以陪我想想怎么开口吗？'),'suggest')],
'只想说说 · 尊重暂停':[
 ('我好累，不知道要从哪里讲。',dict(focus='最希望被理解的事',uncertain_points=['最近发生了什么']),'explore'),
 ('今天不想讨论办法，我只想让你听听。',dict(need_quote='只想让你听听',intent='listen',uncertain_points=['最近发生了什么']),'listen'),
 ('其实我就是特别想念以前的朋友。',dict(focus='想念以前的朋友'),'listen'),
 ('先这样吧。',{},'stop')],
'小组汇报 · 先澄清目标':[
 ('能陪我想想办法吗？',dict(intent='plan',need_quote='陪我想想办法'),'explore'),
 ('我想安排今晚的复习时间，明天还要汇报。',dict(goal_quote='安排今晚的复习时间',uncertain_points=['今晚能留出多少时间']),'explore'),
 ('八点到九点有空，最想先准备开头。',dict(focus='汇报开头',known_facts=['八点到九点有空'],uncertain_points=[]),'suggest')],
'不知道 · 停止重复追问':[
 ('我好像有点放不下。',dict(uncertain_points=['最牵挂的事情']),'explore'),
 ('我也说不清。',dict(uncertain_points=['最牵挂的事情']),'listen')]
}
def simulate(backend=None):
    result=[]
    for i,(name,scenario) in enumerate(SCENARIOS.items()):
        state={}
        for j,(text,u,expected) in enumerate(scenario):
            sid=f'preview-{i+1}'
            tid=f'turn-{j+1:04}'
            x=text_turn(sid,tid,text)
            p2=dict(session_id=sid,turn_id=tid,current_text=text,understanding=u,based_on_turn=state.get('last_turn'))
            state,action=respond(state,x,p2,backend)
            result.append(dict(scene=name,part2=p2,action=action,expected=expected,passed=action['action']==expected))
            print(name,tid,action['proposed_strategy'],action['action'],expected,action['reply'],flush=True)
    return result
if __name__=='__main__':
    import sys
    if '--model' in sys.argv:
        from .model import Engine
        runs=simulate(Engine('results/train/best'))
        save('results/feedback_model.json',runs)
    else:
        runs=simulate()
        save('examples/feedback.json',runs)
    print(sum(r['passed'] for r in runs),'/',len(runs))
