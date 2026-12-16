"""Translate only training inputs. Never expose labels or future utterances."""
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .common import MODEL, Path, rows, save, dumps

def messages(x):
    return [m['content'] for m in x['history']]+[x['current_text']]

@torch.inference_mode()
def translate():
    src=rows('data/translate.jsonl')
    tok=AutoTokenizer.from_pretrained(MODEL,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map=None).to('cuda').eval()
    path=Path('data/zh.jsonl')
    done={x['source_id']:x for x in rows(path)} if path.exists() else {}
    items=[x for x in src if x['id'] not in done]
    items.sort(key=lambda x:len(dumps(messages(x))))
    for i in range(0,len(items),32):
        batch=items[i:i+32]
        prompts=[tok.apply_chat_template([
            {'role':'system','content':'将 JSON 数组中的英文对话逐句翻译为自然简体中文。保留数组元素个数和顺序，保留原意与含糊处。只输出合法的 JSON 字符串数组，不解释，不回答问题。'},
            {'role':'user','content':dumps(messages(x))}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in batch]
        ids=tok(prompts,padding=True,return_tensors='pt').to('cuda')
        ans=model.generate(**ids,max_new_tokens=256,do_sample=False,pad_token_id=tok.pad_token_id)
        import json
        for x,txt in zip(batch,tok.batch_decode(ans[:,ids.input_ids.shape[1]:],skip_special_tokens=True)):
            try:
                parts=json.loads(txt[txt.index('['):txt.rindex(']')+1])
                if not isinstance(parts,list) or len(parts)!=len(messages(x)) or not all(isinstance(t,str) and t.strip() for t in parts) or not re.search('[一-龥]',parts[-1]):
                    continue
                done[x['id']]=dict(x,id=x['id']+'-zh',source_id=x['id'],history=[dict(m,content=t) for m,t in zip(x['history'],parts)],current_text=parts[-1])
            except (TypeError,ValueError,IndexError):
                continue
        save(path,list(done.values()))
        print('batch',i,'accepted',len(done),flush=True)
if __name__=='__main__':
    translate()
