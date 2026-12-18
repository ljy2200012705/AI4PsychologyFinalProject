import math
from contextlib import nullcontext
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import dispatch_model, infer_auto_device_map
from .common import MODEL, LABELS
from .prompt import selector, generator

def input_device(net):
    return torch.device('cuda:0')

def sync_peft_devices(net):
    """Ensure dynamically attached LoRA parameters reside on the same GPU as their base_layer."""
    for mod in net.modules():
        base = getattr(mod, 'base_layer', None)
        if base is not None and hasattr(base, 'weight'):
            dev = base.weight.device
            for attr in ('lora_A', 'lora_B', 'lora_embedding_A', 'lora_embedding_B'):
                sub = getattr(mod, attr, None)
                if sub is not None:
                    sub.to(dev)
    return net

def load(model_path=None):
    path = model_path or os.getenv('PART3_MODEL') or MODEL
    tok = AutoTokenizer.from_pretrained(path, padding_side='left', truncation_side='left')
    n_gpu = torch.cuda.device_count()
    free0_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)
    is_14b = '14B' in str(path)
    need_gib = 31.0 if is_14b else 22.0
    net = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map=None, attn_implementation='sdpa'
    )
    if n_gpu > 1 and (os.getenv('PART3_DEVICE_MAP', '') == 'auto' or free0_gib < need_gib):
        total_need = 30.0 if is_14b else 17.2
        per_card = math.ceil(total_need / n_gpu) + 1
        max_mem = {}
        for i in range(n_gpu):
            free_i = int(torch.cuda.mem_get_info(i)[0] / (1024**3))
            max_mem[i] = f"{min(per_card, max(7, free_i - 4))}GiB"
        dmap = infer_auto_device_map(net, max_memory=max_mem, no_split_module_classes=['Qwen3DecoderLayer'])
        assert 'cpu' not in dmap.values() and 'disk' not in dmap.values(), f"Unexpected CPU offload: {dmap}"
        net = dispatch_model(net, device_map=dmap)
        net.eval()
    else:
        net = net.to('cuda:0').eval()
    assert all(len(tok.encode(str(i), add_special_tokens=False)) == 1 for i in (1, 2, 3))
    return tok, net

def encode(tok, chat):
    return tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False, tokenize=True)[-2048:]

def batch(tok, ids, device='cuda:0'):
    return tok.pad([{'input_ids': i, 'attention_mask': [1]*len(i)} for i in ids], padding=True, return_tensors='pt').to(device)

def label_tokens(tok, device='cuda:0'):
    return torch.tensor([tok.encode(t, add_special_tokens=False)[0] for t in '123'], device=device)

def score(model, inputs, labels):
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    return out.logits[:, -1, :].index_select(-1, labels.to(out.logits.device)).float()

class Engine:
    def __init__(self, adapter):
        from peft import PeftModel
        self.tok, base = load()
        self.net = sync_peft_devices(PeftModel.from_pretrained(base, str(adapter))).eval()
        self.digits = label_tokens(self.tok, input_device(self.net))

    @torch.inference_mode()
    def predict(self, xs, group):
        ids = batch(self.tok, [encode(self.tok, selector(x, group != 'A')) for x in xs], input_device(self.net))
        with (nullcontext() if group == 'C' else self.net.disable_adapter()):
            return score(self.net, ids, self.digits).softmax(-1).cpu().tolist()

    @torch.inference_mode()
    def replies(self, pairs):
        return self.generate([generator(x, l) for x, l in pairs])

    @torch.inference_mode()
    def generate(self, chats):
        ids = batch(self.tok, [encode(self.tok, chat) for chat in chats], input_device(self.net))
        with self.net.disable_adapter():
            outputs = self.net.generate(**ids, do_sample=False, max_new_tokens=112, pad_token_id=self.tok.pad_token_id)
        return [s.strip() for s in self.tok.batch_decode(outputs[:, ids.input_ids.shape[1]:], skip_special_tokens=True)]

    def propose(self, x):
        p = self.predict([x], 'C')[0]
        return LABELS[p.index(max(p))]

    def write(self, x, action, memory, gap):
        from .loop import ACTIONS
        from .common import dumps
        chat = generator(x, ACTIONS[action])
        chat[0]['content'] += '补充信息只用于聚焦本轮任务。不要把待核实内容说成事实，不要重复已问问题。'
        chat[1]['content'] += '\n' + dumps({'本轮只探索': gap, '当事人目标': memory['goal'], '关注点': memory['focus'],
                                             '已经说过的事实': memory['known_facts'], '已拒绝上一步': memory['rejected']})
        return self.generate([chat])[0]
