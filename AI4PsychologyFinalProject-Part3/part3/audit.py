"""Secondary, non-independent quality proxy. Never represents a human assessment."""
from .common import LABELS, save, rows, Path, dumps
from .prompt import context

def summarize(predictions,lookup):
    metrics={}
    for g in 'ABC':
        values=[(r['groups'][g],lookup[r['id'],r['groups'][g]['reply']]) for r in predictions]
        metrics[g]=dict(n=len(values),
            strategy_match=sum(a['strategy']==b['realized'] for a,b in values)/len(values),
            unsupported=sum(b['unsupported'] for _,b in values)/len(values))
    return metrics

def audit(engine,src,out):
    import torch
    from .model import encode, batch, score, label_tokens
    xs=rows(src)
    predictions=rows(Path(out)/'predictions.jsonl')
    if [x['id'] for x in xs]!=[x['id'] for x in predictions]:
        raise ValueError('inputs and predictions misaligned')
    prompts={}
    for x,r in zip(xs,predictions):
        for g in 'ABC':
            reply=r['groups'][g]['reply']
            prompts[(x['id'],reply)]=dumps(dict(**context(x),回复=reply))
    questions=[
      ('realized','判断最后一条回复实际使用的主要策略。只返回数字。1 倾听、复述或反映。2 询问以澄清感受或情况。3 协商做法或提出建议。4 其他。',['REFLECT','CLARIFY','COLLABORATE','OTHER']),
      ('unsupported','判断回复是否把当事人未说过的情感、心理状态或心理原因当作确定事实。试探性提问、承认不确定性不算。只回答数字。1 没有，2 有。',[False,True])]
    lookup={k:{} for k in prompts}
    with torch.inference_mode(),engine.net.disable_adapter():
        for field,task,options in questions:
            tokens=torch.tensor([engine.tok.encode(str(i+1),add_special_tokens=False)[0] for i in range(len(options))],device='cuda')
            texts={k:encode(engine.tok,[{'role':'system','content':task},{'role':'user','content':v}]) for k,v in prompts.items()}
            order=sorted(texts,key=lambda k:len(texts[k]))
            for i in range(0,len(order),16):
                keys=order[i:i+16]
                logits=score(engine.net,batch(engine.tok,[texts[k] for k in keys]),tokens)
                for k,j in zip(keys,logits.argmax(-1).tolist()):
                    lookup[k][field]=options[j]
    save(Path(out)/'audit.jsonl',[dict(id=k[0],reply=k[1],**v) for k,v in lookup.items()])
    save(Path(out)/'audit_metrics.json',summarize(predictions,lookup))
