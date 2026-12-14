from rank import *
import sys, math, hashlib

def summarize(data,model):
    X,_,pos=examples(data)
    preds=pick(data,pos,infer(model,X))
    stats={s:evaluate(data,preds,0,s) for s in ['general','spoken']}
    stats['balanced']=evaluate(data,preds,model['threshold'])
    for r in stats['balanced'].values():
        n=r['corrupt'];p=r['hits']/n;z=1.96
        margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
        r['rate']=p
        r['wilson95']=[(p+z*z/(2*n)+sign*margin)/(1+z*z/n) for sign in [-1,1]]
    return stats

if __name__=='__main__':
    root=Path(sys.argv[1])
    model=json.load(open('ranker.json'))
    result={'rankerSha256':hashlib.sha256(Path('ranker.json').read_bytes()).hexdigest()}
    for split in sys.argv[2:]:
        rows=json.loads((root/(split+'.bert')).read_text())
        result[split]=summarize(rows,model)
        print(split,result[split]['balanced'])
    Path('evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
