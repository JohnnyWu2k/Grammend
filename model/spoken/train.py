"""Fit a compact ZH01 conversational language model without changing tone groups."""
from collections import Counter
from pathlib import Path
import hashlib,json,math,re,struct,sys
path=Path(sys.argv[1])/'spoken.tsv'
assert hashlib.sha256(path.read_bytes()).hexdigest()==json.load(open('corpus.json'))['sha256']
base=Path('../../src/data/wiki-context.bin').read_bytes()
size=struct.unpack('>I',base[4:8])[0]
tables=[]
for n in (2,3):
    counts=Counter()
    for line in path.open():
        part,sid,s=line.split('\t')
        if part!='train':continue
        for run in re.findall('[一-鿿]+',s):
            counts.update(run[i:i+n] for i in range(len(run)-n+1))
    rows=[(word,c) for word,c in sorted(counts.items()) if c>=3]
    tables.append(b''.join(word.encode('utf-16be')+bytes([min(255,round(16*math.log2(c+1)))]) for word,c in rows))
    print(n,len(rows))
Path('spoken.bin').write_bytes(base[:8]+struct.pack('>II',len(tables[0])//5,len(tables[1])//7)+base[16:16+size]+b''.join(tables))
