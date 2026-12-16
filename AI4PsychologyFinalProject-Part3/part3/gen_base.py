"""Shared generation settings for the frozen understanding model, simulator and judge."""
from contextlib import nullcontext
from .common import dumps

def chat(sys,data):
    return [dict(role='system',content=sys),dict(role='user',content=dumps(data))]

def tokenize(tok,messages):
    return tok.apply_chat_template(messages,enable_thinking=False,tokenize=True,add_generation_prompt=True)

def infer(net,tok,chats,limit,*,base=True,bs=20):
    import torch
    from .model import batch
    if not chats:
        return []
    ids=[tokenize(tok,m) for m in chats]
    if max(map(len,ids))>2048:
        raise ValueError('输入过长，拒绝截断上下文')
    result=['']*len(ids)
    order=sorted(range(len(ids)),key=lambda i:len(ids[i]))
    net.eval()
    with torch.no_grad(),(net.disable_adapter() if base and hasattr(net,'disable_adapter') else nullcontext()):
        for j in range(0,len(ids),bs):
            ii=order[j:j+bs]
            inp=batch(tok,[ids[i] for i in ii])
            ans=net.generate(**inp,max_new_tokens=limit,do_sample=False,pad_token_id=tok.pad_token_id,
                             use_cache=True,temperature=None,top_k=None,top_p=None)
            for i,s in zip(ii,tok.batch_decode(ans[:,inp.input_ids.shape[1]:],skip_special_tokens=True)):
                result[i]=s.strip()
    return result
