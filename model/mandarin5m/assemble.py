"""Unique training sentences. Keep evaluation text and full corpus outside git."""
from collections import Counter
from pathlib import Path
import gzip,hashlib,json,re,sys,unicodedata
root=Path(sys.argv[1])
seen=set()
counts=Counter()
target=5_000_000
han=re.compile('[^一-鿿]+')
def unique(s):
    key=hashlib.blake2b(han.sub('',unicodedata.normalize('NFKC',s)).encode(),digest_size=16).digest()
    if key in seen:return False
    seen.add(key)
    return True
for line in Path('../holdout.tsv').read_text().splitlines():
    for s in line.split('\t'):unique(s)
test=(root/'evaluation.tsv').open('w')
train=(root/'train.tsv').open('w')
n=0
def accept(part,sid,s):
    global n
    origin=sid.split(':')[0]
    if part!='train' and counts[part+':'+origin]>=3000:return
    if not unique(s):return
    counts[part+':'+origin]+=1
    if part=='train':
        n+=1
        print(sid,s,sep='\t',file=train)
    else:print(part,sid,s,sep='\t',file=test)
for part in ['dev','test','train']:
    for row in (root/'extra.tsv').open():
        p,sid,s=row.rstrip('\n').split('\t')
        if p==part:accept(p,sid,s)
def wikipedia():
    for i in [3,5,2,4,1,0]:
        with (root/f'{i}.tsv').open() as f:
            for line in f:
                page,*ss=line.rstrip('\n').split('\t')
                bucket=int.from_bytes(hashlib.blake2s(page.encode(),digest_size=4).digest(),'big')%1000
                if i in [1,2,4] and bucket%20<2:continue
                part='test' if i in [3,5] and bucket<5 else 'dev' if i in [3,5] and bucket<10 else 'train'
                for s in ss:
                    if re.search(r'[：、，][，、）」]|（[：，、)]|^[、，：；）]|[一-鿿]：。',s):continue
                    accept(part,'wikipedia:'+page,s)
                    if n==target:return
        print(i,n,flush=True)
wikipedia()
print(n,counts,flush=True)
train.close()
test.close()
assert n==target
def digest(name):
    with (root/name).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
Path('corpus.json').write_text(json.dumps(dict(counts=counts,train=digest('train.tsv'),evaluation=digest('evaluation.tsv')),indent=2)+'\n')
