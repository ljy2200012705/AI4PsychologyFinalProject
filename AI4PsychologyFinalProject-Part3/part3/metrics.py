from .common import LABELS
import math

def ratio(a,b):
    return a/b if b else 0.0
def classify(truth,pred):
    if len(truth)!=len(pred):
        raise ValueError("预测数量不符")
    matrix=[[0]*3 for _ in LABELS]
    for a,b in zip(truth,pred):
        matrix[LABELS.index(a)][LABELS.index(b)]+=1
    scores={}
    for i,label in enumerate(LABELS):
        tp=matrix[i][i]
        support=sum(matrix[i])
        precision=ratio(tp,sum(row[i] for row in matrix))
        recall=ratio(tp,support)
        scores[label]=dict(precision=precision,recall=recall,f1=ratio(2*precision*recall,precision+recall),support=support)
    return dict(n=len(truth),accuracy=ratio(sum(matrix[i][i] for i in range(3)),len(truth)),
                macro_f1=sum(v['f1'] for v in scores.values())/3,classes=scores,matrix=matrix)

def latency(ms):
    v=sorted(t for t in ms if t is not None)
    return {'n':len(v),**{f'p{p}':round(v[math.ceil(p*len(v)/100)-1],2) if v else None for p in [50,90]}}
