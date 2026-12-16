"""Static-shape CUDA graphs for CPU-constrained hosts (single GPU, no offload)."""
import torch
from torch.nn import functional as F

class GraphSteps:
    def __init__(self,net,params,digits,bs,pad,trainset):
        self.net=net
        self.bs=bs
        self.pad=pad
        self.head=net.get_base_model().lm_head.weight.detach().index_select(0,digits)
        self.params=params
        for p in params:
            p.grad=torch.zeros_like(p)
        # No other graph replays between fwd and bwd. Reuse pool across length buckets.
        self.pool=torch.cuda.graph_pool_handle()
        self.graphs={}
        self.indices=torch.arange(bs,device='cuda')
        top=len(trainset[-1][0])
        self.limits=sorted(set([((len(trainset[int(len(trainset)*q)][0])+15)//16)*16 for q in (.45,.92)]+[((top+15)//16)*16]),reverse=True)
        print('graph buckets',self.limits,flush=True)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in self.limits:
                ids=torch.zeros(bs,n,device='cuda',dtype=torch.long)
                pos=torch.full((bs,),n-1,device='cuda',dtype=torch.long)
                target=torch.zeros(bs,device='cuda',dtype=torch.long)
                def run():
                    # Right padding is invisible to the selected causal position.
                    hidden=net.get_base_model().model(input_ids=ids,use_cache=False).last_hidden_state
                    logits=F.linear(hidden[self.indices,pos],self.head).float()
                    loss=F.cross_entropy(logits,target,reduction='sum')
                    loss.backward()
                    return loss
                if not self.graphs:
                    for _ in range(2):
                        run()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream,pool=self.pool):
                    output=run()
                self.graphs[n]=(graph,ids,pos,target,output)
                print('captured',n,flush=True)
        torch.cuda.current_stream().wait_stream(stream)
        for p in params:
            p.grad.zero_()

    def update(self,group):
        length=max(len(s) for s,_ in group)
        width=min(k for k in self.limits if k>=length)
        graph,ids,pos,target,loss=self.graphs[width]
        n=len(group)
        # Each update uses one host-to-device copy, including partially filled batches.
        pad_count=(-n)%self.bs
        pack=torch.tensor([s+[self.pad]*(width-len(s))+[len(s)-1,label] for s,label in group]+
                          [[self.pad]*width+[0,-100]]*pad_count,dtype=torch.long,device='cuda')
        total=0
        for x in pack.split(self.bs):
            ids.copy_(x[:,:width])
            pos.copy_(x[:,width])
            target.copy_(x[:,width+1])
            graph.replay()
            total=total+loss
        torch._foreach_mul_([p.grad for p in self.params],1/n)
        return total/n
