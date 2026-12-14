from rank import *
import sys,gzip
root=Path(sys.argv[1])
topics={}
for row in gzip.open(root/'data.gz','rt'):
    split,id,text=row.rstrip('\n').split('\t')
    if split=='test':topics[text]=id.split(':')[1]
rows=json.loads((root/'test.bert').read_text())
for row in rows:
    if row['domain']=='formal':row['domain']=topics[row['target']]
m=json.load(open('ranker.json'))
X,_,where=examples(rows)
results=evaluate(rows,pick(rows,where,infer(m,X)),m['threshold'])
Path('topics.json').write_text(json.dumps(results,indent=2)+'\n')
print(results)
