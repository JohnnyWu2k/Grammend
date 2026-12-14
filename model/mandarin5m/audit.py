"""Audit IDs, split isolation and normalized duplicates separately from assembly."""
from pathlib import Path
from collections import Counter
import sys,json,gzip,hashlib,re,unicodedata
root=Path(sys.argv[1])
seen=set()
held=set()
counts=Counter()
topics=Counter()
patterns={
 '教育':'學生|學習|學校|教學|教育','醫療':'醫院|醫療|疾病|治療|健康','自然':'生物|動物|植物|生態|保育',
 '科技':'軟體|電腦|網路|科技|程式','文化':'音樂|藝術|電影|文學|文化','歷史':'歷史|朝代|戰爭|遺址',
 '交通':'鐵路|道路|公路|交通|車站','財經':'銀行|金融|經濟|市場|投資','運動':'比賽|球隊|賽季|運動',
 '法律':'法律|法院|判決|法規|條例','生活':'朋友|吃飯|家人|咖啡|超市|週末','地理':'海拔|位於|河流|山脈|氣候'}
labels={term:k for k,p in patterns.items() for term in p.split("|")}
matcher=re.compile("|".join(labels))
groups=Counter()
for filename in ['evaluation.tsv','train.tsv']:
    with (root/filename).open() as f:
        for row in f:
            part,sid,s=(('train\t' if filename=='train.tsv' else '')+row.rstrip('\n')).split('\t')
            source,ident=sid.split(':',1)
            key=(source,ident.split(':',1)[1] if source=='tatoeba' else ident)
            if part=='train':
                assert key not in held
                groups[sid]+=1
                topics.update(set(labels[m] for m in matcher.findall(s)))
            else:held.add(key)
            fingerprint=hashlib.sha256(re.sub('[^一-鿿]','',unicodedata.normalize('NFKC',s)).encode()).digest()[:16]
            assert fingerprint not in seen
            seen.add(fingerprint)
            counts[part+':'+source]+=1
assert counts==json.load(open('corpus.json'))['counts']
assert sum(groups.values())==5000000
with gzip.GzipFile('sources.tsv.gz','wb',mtime=0) as f:
    for name,n in sorted(groups.items()):f.write(f'{name}\t{n}\n'.encode())
print(topics)
Path('audit.json').write_text(json.dumps(dict(sourceIDs=len(groups),keywordSentenceCounts=topics,trainingRows=sum(groups.values()),duplicates=0,heldGroupOverlap=0),ensure_ascii=False,indent=2)+'\n')
