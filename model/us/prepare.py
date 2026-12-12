"""Use only English civics question stems. Retain the old-only prompts for testing."""
from pathlib import Path
import json, hashlib, random, re, subprocess, sys, unicodedata
here = Path(__file__).resolve().parent
cache = here.parent / '.corpus/us'
cache.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(here.parent/'english'))
from training_data import inputs, segments, corruption

def fetch(file,url,digest):
    path=cache/file
    if not path.exists():
        path.write_bytes(subprocess.check_output(['curl','-fsSL',url]))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return path

si=fetch('si.json','https://americanhistory.si.edu/citizenship/data/questionData.json',
         '4b2a02cf812c7b2405b2f52e0ed8db510b59dbe763e9121835b66467a2f3842a')
pdf=fetch('128.pdf','https://usahello.org/wp-content/uploads/2026/07/128_Civics_Questions_and_Answers_-_English_FINAL.pdf',
          '2ebf6d269f9a029ba2625cde62cf9924259dffb43b4efc6394158c766173afbd')
old={q['questionId']:q['questionQuestion'] for q in json.loads(si.read_bytes())[1:]}
text=subprocess.check_output(['pdftotext','-layout',pdf,'-']).decode()
matches=re.findall(r'(?m)^\s*(\d+)\. (.*?)(?=\s*•)',text,re.S)
new={int(i):' '.join(q.split('USAHello.org')[0].replace('*','').split()) for i,q in matches}
assert list(old)==list(range(1,101)) and list(new)==list(range(1,129))
assert all(s.endswith(('.','?')) and len(s)<160 for s in new.values())
def key(s):
    return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKC',s).lower())

vocab, forms=inputs()
seen=set()
for path in [*here.parent.glob('.corpus/**/cases-*.jsonl'),here.parent/'english/handwritten.jsonl',
             *(cache.parent/'global'/name for name in ['train.jsonl','test.jsonl','other.jsonl'])]:
    seen.update(key(json.loads(line)[2]) for line in path.open())
seen.update(key(json.loads(line)[1]) for line in (cache.parent/'expanded/english/confidence.jsonl').open())
report={'overlap':len(set(map(key,new.values())) & set(map(key,old.values())))}
for split,questions in [('train',new),('test',old)]:
    rng=random.Random(353)
    used=[]
    with (cache/(split+'.jsonl')).open('w') as out:
        for i,s in questions.items():
            if key(s) in seen:
                continue
            seen.add(key(s))
            tokens=segments(s)
            if not any(t[1] in forms for chunk in tokens for t in chunk):
                continue
            used.append(i)
            variants=set()
            for _ in range(20 if split=='train' else 1):
                _,_,raw,wrong,start=corruption(tokens,vocab,forms,'verb',rng)
                error=s[:start]+wrong+s[start+len(raw):]
                if error not in variants:
                    variants.add(error)
                    out.write(json.dumps(['verb',error,s,i])+'\n')
    data=(cache/(split+'.jsonl')).read_bytes()
    report[split]=dict(ids=used,questions=len(used),cases=data.count(b'\n'),sha256=hashlib.sha256(data).hexdigest())
    print(split,len(used),report[split]['cases'],report[split]['sha256'])
print('overlap',report['overlap'])
(here/'split.json').write_text(json.dumps(report,indent=2)+'\n')
