from contextlib import nullcontext
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .common import MODEL, LABELS
from .prompt import selector, generator

def load():
    tok=AutoTokenizer.from_pretrained(MODEL,padding_side='left',truncation_side='left')
    net=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map=None,attn_implementation='sdpa')
    assert all(len(tok.encode(str(i),add_special_tokens=False))==1 for i in (1,2,3))
    return tok,net.to('cuda').eval()

def encode(tok,chat):
    return tok.apply_chat_template(chat,add_generation_prompt=True,enable_thinking=False,tokenize=True)[-2048:]

def batch(tok,ids):
    return tok.pad([{'input_ids':i,'attention_mask':[1]*len(i)} for i in ids],padding=True,return_tensors='pt').to('cuda')

def label_tokens(tok):
    return torch.tensor([tok.encode(t,add_special_tokens=False)[0] for t in '123'],device='cuda')

def score(model,inputs,labels):
    out=model(**inputs,use_cache=False,logits_to_keep=1)
    return out.logits[:,-1,:].index_select(-1,labels).float()

class Engine:
    def __init__(self,adapter):
        from peft import PeftModel
        self.tok,base=load()
        self.net=PeftModel.from_pretrained(base,str(adapter)).to('cuda').eval()
        self.digits=label_tokens(self.tok)

    @torch.inference_mode()
    def predict(self,xs,group):
        ids=batch(self.tok,[encode(self.tok,selector(x,group!='A')) for x in xs])
        with (nullcontext() if group=='C' else self.net.disable_adapter()):
            return score(self.net,ids,self.digits).softmax(-1).cpu().tolist()

    @torch.inference_mode()
    def replies(self,pairs):
        return self.generate([generator(x,l) for x,l in pairs])

    @torch.inference_mode()
    def generate(self,chats):
        ids=batch(self.tok,[encode(self.tok,chat) for chat in chats])
        with self.net.disable_adapter():
            outputs=self.net.generate(**ids,do_sample=False,max_new_tokens=112,pad_token_id=self.tok.pad_token_id)
        return [s.strip() for s in self.tok.batch_decode(outputs[:,ids.input_ids.shape[1]:],skip_special_tokens=True)]

    def propose(self,x):
        p=self.predict([x],'C')[0]
        return LABELS[p.index(max(p))]

    def write(self,x,action,memory,gap):
        from .loop import ACTIONS
        from .common import dumps
        chat=generator(x,ACTIONS[action])
        chat[0]['content']+='补充信息只用于聚焦本轮任务。不要把待核实内容说成事实，不要重复已问问题。'
        chat[1]['content']+='\n'+dumps({'本轮只探索':gap,'当事人目标':memory['goal'],'关注点':memory['focus'],
                                         '已经说过的事实':memory['known_facts'],'已拒绝上一步':memory['rejected']})
        return self.generate([chat])[0]
