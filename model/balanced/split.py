import sys,random,re,hashlib,unicodedata,json,gzip
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
root,old,spoken=map(Path,sys.argv[1:])
def key(s):return re.sub('[^一-鿿]','',unicodedata.normalize('NFKC',s))
topics={"medicine":"醫學|疾病|治療|醫療|感染|臨床|細胞|藥物|病毒|症狀","science":"化學|物理|量子|元素|分子|基因|原子|能量|蛋白質|數學","technology":"電腦|軟體|網路|技術|程式|電子|系統|工程|半導體","finance":"投資|財政|銀行|經濟|金融|市場|貿易|股票|貨幣","law":"法規|法律|法院|法官|憲法|條例|判決|刑事|司法|立法"}
pat=re.compile('|'.join(f'(?P<{k}>{v})' for k,v in topics.items()))
rng=random.Random(73419)
allrows=[]
for part,name in [('test','test'),('dev','validation'),('train','train')]:
    rows=pq.read_table(root/(name+'.parquet')).to_pylist()
    rng.shuffle(rows)
    for row in rows:
        s=row['utt'].strip()
        if 5<=len(key(s)) and re.fullmatch('[一-鿿，。！？，、0-9 ]{5,64}',s) and re.search('[一-鿿]{3}',s):
            allrows.append((part,'daily',str(row['scenario']),row['id'],s))
with (old/'0.tsv').open() as f:
    for line in f:
        if line.startswith('372798\t'):break
    else:raise ValueError('unexpected source')
    for line in f:
        page,*ss=line.rstrip().split('\t')
        bucket=int(hashlib.sha256(page.encode()).hexdigest()[:8],16)%10
        part='test' if bucket<3 else 'dev' if bucket<5 else 'train'
        for s in ss:
            m=pat.search(s)
            if m and not re.search(r'[：、，][，、）」]|（[：，、)]|^[、，：；）]|[一-鿿]：。',s):
                allrows.append((part,'formal',m.lastgroup,page,s))
                break
rng.shuffle(allrows)
pool={key(s) for *_,s in allrows}
for path in [old/'train.tsv',old/'evaluation.tsv',spoken/'spoken.tsv']:
    with path.open() as f:
        for line in f:pool.discard(key(line.rsplit('\t',1)[-1]))
counts=Counter()
types=Counter()
with gzip.open(root/'data.gz','wt') as out:
    for part,domain,topic,id,s in allrows:
        if key(s) not in pool:continue
        limit={'train':2200,'dev':950,'test':1500}[part]
        if counts[part,domain]>=limit or (domain=='formal' and types[part,domain,topic]>=limit//5):continue
        pool.remove(key(s))
        counts[part,domain]+=1
        types[part,domain,topic]+=1
        print(part,domain+':'+topic+':'+id,s,sep='\t',file=out)
print(counts,types.most_common(12))
