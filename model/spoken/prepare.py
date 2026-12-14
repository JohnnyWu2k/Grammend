"""Build an oral-style training set. Preserve the earlier evaluation rows unchanged."""
from collections import Counter
import gzip,hashlib,json,re,sys,unicodedata,zipfile
from pathlib import Path
from opencc import OpenCC
cache,previous=map(Path,sys.argv[1:])
convert=OpenCC('s2twp').convert
archives={'train':'b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8',
          'val':'b2b717990f6f0a1c98daaf5dc465e61d42f7de69c0d31e88e674275b1f34c94c',
          'test':'e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310'}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def key(s):return re.sub('[^一-鿿]','',unicodedata.normalize('NFKC',s))
old=json.load(open('../mandarin5m/corpus.json'))
seen=set()
counts=Counter()
assert digest(previous/'evaluation.tsv')==old['evaluation']
for line in (previous/'evaluation.tsv').open():
    seen.add(key(line.split('\t')[-1]))
for line in Path('../holdout.tsv').read_text().splitlines():
    seen.update(map(key,line.split('\t')))
cross={}
for split,sha in archives.items():
    path=cache/(split+'.zip')
    assert digest(path)==sha
    with zipfile.ZipFile(path) as z:
        dialogues=json.loads(z.read(split+'.json'))
    for did,dialog in dialogues.items():
        for j,msg in enumerate(dialog['messages']):
            s=msg['content'].strip()
            if not 5<=len(s)<=72 or re.search(r'[a-zA-Z@#<>\[\]{}\t\n]|\d{5}|電話號碼|电话号码|车牌|車牌|手机号码',s):continue
            s=convert(s)
            k=key(s)
            if len(k)<max(5,.7*len(s)) or k in seen:continue
            seen.add(k)
            cross[k]=('dev' if split=='val' else split, f"crosswoz:{did}:{j}:{msg['role']}",s)
    del dialogues
assert digest(previous/'train.tsv')==old['train']
with (cache/'spoken.tsv').open('w') as out:
    for line in (previous/'train.tsv').open():
        sid,s=line.rstrip('\n').split('\t')
        cross.pop(key(s),None)
        if sid.startswith('tatoeba:'):
            print('train',sid,s,sep='\t',file=out)
            counts['reused:tatoeba']+=1
    for part,sid,s in cross.values():
        counts[part+':crosswoz:'+sid.split(':')[-1]]+=1
        print(part,sid,s,sep='\t',file=out)
print(counts)
Path('corpus.json').write_text(json.dumps(dict(counts=counts,sha256=digest(cache/'spoken.tsv')),indent=2)+'\n')
