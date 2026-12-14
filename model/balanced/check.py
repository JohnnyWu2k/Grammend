"""Verify frozen scores, label isolation, UTF-16 offsets and protected spans."""
import hashlib,subprocess,sys
from rank import *
cache=Path(sys.argv[1])
model=json.load(open('ranker.json'))
report=json.load(open('evaluation.json'))
assert hashlib.sha256(Path('ranker.json').read_bytes()).hexdigest()==report['rankerSha256']
for name,stats in report['test']['balanced'].items():
    assert stats['clean']==1500 and stats['corrupt']>1400
    assert stats['hits']+stats['extra']>=stats['only']
    assert abs(stats['rate']-stats['hits']/stats['corrupt'])<1e-8
    print(name,stats)
rows=json.loads((cache/'test.bert').read_text())[:200]
X,y,where=examples(rows)
for row in rows:
    row['target']=row['text']
    row['domain']='other'
new,labels,pos=examples(rows)
assert np.array_equal(X,new) and where==pos and y.sum()>0 and labels.sum()==0
result=subprocess.run([sys.executable,'predict.py',str(cache)],input=Path('smoke.txt').read_bytes(),capture_output=True,check=True)
edits=[json.loads(line) for line in result.stdout.splitlines()]
assert edits[1]==[dict(start=9,end=10,original='戰',replacement='站',reviewOnly=True)]
assert not any(edits[i] for i in [0,2,3,6])
assert edits[5][0]['replacement']=='新'
print('Checks passed')
