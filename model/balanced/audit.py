"""Verify unique Han text and disjoint document IDs across training, development and final tests."""
from collections import Counter
from pathlib import Path
import gzip,sys,json,hashlib,re,unicodedata
data=gzip.decompress((Path(sys.argv[1])/'data.gz').read_bytes())
keys=set()
ids=set()
counts=Counter()
for line in data.decode().splitlines():
    split,label,text=line.split('\t')
    domain,topic,sid=label.split(':')
    key=re.sub('[^一-鿿]','',unicodedata.normalize('NFKC',text))
    assert key not in keys and (domain,sid) not in ids
    keys.add(key);ids.add((domain,sid))
    counts[split+':'+domain+':'+topic]+=1
for split,n in [('train',2200),('dev',950),('test',1500)]:
    for domain in ['formal','daily']:
        assert sum(v for k,v in counts.items() if k.startswith(split+':'+domain+':'))==n
Path('audit.json').write_text(json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(),distinct=len(keys),topics=dict(sorted(counts.items()))),indent=2)+'\n')
