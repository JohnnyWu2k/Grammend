import sys
from sklearn.ensemble import HistGradientBoostingClassifier
from rank import *
root=Path(sys.argv[1])
train=json.loads((root/'train.bert').read_text())
dev=json.loads((root/'dev.bert').read_text())
X,y,_=examples(train)
V,_,pos=examples(dev)
print(X.shape,y.sum(),flush=True)
best=None
history=[]
for n in [35,65,95]:
    m=HistGradientBoostingClassifier(max_iter=n,max_leaf_nodes=9,min_samples_leaf=60,
        learning_rate=.10,l2_regularization=3,early_stopping=False,random_state=481).fit(X,y)
    raw=m.decision_function(V)
    preds=pick(dev,pos,raw)
    for tenth in range(-20,51):
        t=tenth/10
        r=evaluate(dev,preds,t)
        if any(z['flags']>.013*z['clean'] or z['extra']>.025*z['corrupt'] for z in r.values()):continue
        rates=[z['hits']/z['corrupt'] for z in r.values()]
        quality=(min(rates),sum(rates),-sum(z['flags']+z['extra'] for z in r.values()))
        history.append([n,float(t),r])
        if best is None or quality>best[0]:best=quality,m,float(t),r
    print(n,history[-len([z for z in history if z[0]==n])] if history and history[-1][0]==n else 'none',flush=True)
assert best
_,m,t,r=best
model=dict(bias=m._baseline_prediction.item(),threshold=t,trees=[])
for stage in m._predictors:
    nodes=stage[0].nodes
    model['trees'].append([[float(v['value'])] if v['is_leaf'] else [int(v['feature_idx']),float(v['num_threshold']),int(v['left']),int(v['right'])] for v in nodes])
assert np.allclose(infer(model,V),m.decision_function(V))
Path('ranker.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
Path('dev.json').write_text(json.dumps(dict(train=len(train),examples=len(y),positive=int(y.sum()),iterations=m.n_iter_,threshold=t,results=r),indent=2)+'\n')
print(len(model['trees']),t,r)
