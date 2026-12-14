"""Read one draft per line on stdin and emit review-only suggestions. No network access."""
import sys,subprocess
from rank import *
from encode import encode
model=json.load(open('ranker.json'))
for line in sys.stdin:
    text=line.rstrip('\n')
    result=subprocess.run(['bun','extract.ts',sys.argv[1],'predict'],input=text.encode(),capture_output=True,check=True)
    row=json.loads(result.stdout)
    rows=encode([row])
    X,_,where=examples(rows)
    preds=pick(rows,where,infer(model,X))[0]
    edits=[]
    for i,(score,c) in sorted(preds.items()):
        if score>=model['threshold']:
            start=len(text[:i].encode('utf-16-le'))//2
            edits.append(dict(start=start,end=start+1,original=text[i],replacement=c,reviewOnly=True))
    print(json.dumps(edits,ensure_ascii=False),flush=True)
