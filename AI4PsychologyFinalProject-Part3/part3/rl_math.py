"""Four-action trajectory GRPO, with exact categorical KL to the frozen SFT policy."""
import torch
from torch.nn import functional as F

def normalize(returns):
    # Subtract a row baseline first. Even eight identical float32 values
    # (e.g. 1.95) need not equal their rounded sum divided by eight.
    shifted=returns-returns[...,:1]
    spread=shifted.std(dim=-1,keepdim=True,unbiased=False)
    centered=shifted-shifted.mean(dim=-1,keepdim=True)
    varying=returns.amax(dim=-1,keepdim=True)>returns.amin(dim=-1,keepdim=True)
    return torch.where(varying,centered/spread.clamp_min(1.e-6),0.)

def objective(logits,old,ref,weights,positive,negative,temperature=1.25,eps=.2,beta=.04):
    # Each row is one unique prefix. The two masses are sums of normalized
    # advantages for positive/negative samples of each action at that prefix.
    lp=F.log_softmax(logits.float()/temperature,dim=-1)
    ratio=(lp-old).exp()
    capped=ratio.clamp(1-eps,1+eps)
    gain=(positive*torch.minimum(ratio,capped)+negative*torch.maximum(ratio,capped)).sum()
    kl=((lp-ref)*lp.exp()).sum(-1).clamp_min(0).mul(weights).sum()
    return -gain+beta*kl,kl

class GraphPolicy:
    def __init__(self,net,params,digits,pad,temp,eps,beta):
        self.net,self.params,self.temp=net,params,temp
        self.pad=pad
        self.bs=4
        self.width=224
        self.ref=[p.detach().clone() for p in params]
        self.reference={}
        self.head=net.get_base_model().lm_head.weight.detach().index_select(0,digits)
        self.index=torch.arange(self.bs,device='cuda')
        self.ids=torch.zeros(self.bs,self.width,device='cuda',dtype=torch.long)
        self.pos=torch.full((self.bs,),self.width-1,device='cuda',dtype=torch.long)
        self.meta=torch.zeros(self.bs,17,device='cuda')
        for p in params:
            p.grad=torch.zeros_like(p)
        def forward():
            h=net.get_base_model().model(input_ids=self.ids,use_cache=False).last_hidden_state
            return F.linear(h[self.index,self.pos],self.head).float()
        def backward():
            data=self.meta
            loss,kl=objective(forward(),data[:,:4],data[:,4:8],data[:,8],data[:,9:13],data[:,13:17],
                              temperature=temp,eps=eps,beta=beta)
            loss.backward()
            return torch.stack((loss.detach(),kl.detach()))
        self.predict_graph=torch.cuda.CUDAGraph()
        self.update_graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                backward()
            with torch.no_grad(),torch.cuda.graph(self.predict_graph,stream=stream):
                self.pred=forward()
            with torch.cuda.graph(self.update_graph,stream=stream):
                self.loss=backward()
        torch.cuda.current_stream().wait_stream(stream)
        for p in params:
            p.grad.zero_()

    def pack(self,ids):
        padded=[list(s)+[self.pad]*(self.width-len(s))+[len(s)-1] for s in ids]
        padded.extend([[self.pad]*self.width+[0]]*((-len(ids))%self.bs))
        return torch.tensor(padded,device='cuda',dtype=torch.long).split(self.bs)

    @torch.no_grad()
    def logits(self,ids):
        out=[]
        for b in self.pack(ids):
            self.ids.copy_(b[:,:-1]); self.pos.copy_(b[:,-1])
            self.predict_graph.replay()
            out.append(self.pred.clone())
        return torch.cat(out)[:len(ids)].cpu()

    @torch.no_grad()
    def ref_logits(self,ids):
        needed=[k for k in ids if k not in self.reference]
        if needed:
            current=[p.detach().clone() for p in self.params]
            try:
                torch._foreach_copy_(self.params,self.ref)
                self.reference.update(zip(needed,self.logits(needed)))
            finally:
                torch._foreach_copy_(self.params,current)
        return torch.stack([self.reference[k] for k in ids])

    def update(self,keys,meta,opt):
        opt.zero_grad(set_to_none=False)
        pad=F.pad(meta,(0,0,0,(-len(keys))%self.bs)).cuda()
        val=0
        for b,m in zip(self.pack(keys),pad.split(self.bs)):
            self.ids.copy_(b[:,:-1]);self.pos.copy_(b[:,-1]);self.meta.copy_(m)
            self.update_graph.replay()
            val=val+self.loss
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        opt.step()
        return val.tolist()+[norm.item()]
