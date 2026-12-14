"""Read the six pinned Wikimedia Chinese shards. Cache quality-filtered prose."""
from pathlib import Path
import hashlib,json,re,sys
import pyarrow.parquet as pq
from opencc import OpenCC
root=Path(sys.argv[1])
cc=OpenCC('s2twp')
han=re.compile('[一-鿿]')
for i in sys.argv[2:]:
    path=root/(i+'.parquet')
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==json.load(open('shards.json'))[int(i)]['lfs']['oid']
    n=0
    with (root/(i+'.tsv')).open('w') as out:
        for batch in pq.ParquetFile(path).iter_batches(2048,columns=['id','text']):
            for row in batch.to_pylist():
                sid=row['id']
                if int(hashlib.sha256(('wikipedia:'+sid).encode()).hexdigest()[:8],16)%100<16:continue
                selected=[]
                for match in re.finditer(r'[^。！？\n]+[。！？]',row['text']):
                    s=match[0].strip()
                    if not 10<=len(s)<=110 or re.search(r'[\t@#=<>|{}\\]|https?|參考資料|外部連結|参考资料|外部链接|\d{7}|\(\)|（[，、； ]*）|\[|\]|�',s):continue
                    if len(han.findall(s))<max(9,len(s)*.68) or not re.search('[一-鿿]{4}',s):continue
                    if any(s.count(a)!=s.count(b) for a,b in ['（）','()','「」','《》']):continue
                    selected.append(s)
                    if len(selected)==24:break
                if selected:
                    out.write(sid+'\t'+cc.convert('\t'.join(selected))+'\n')
                    n+=len(selected)
    print(i,n,flush=True)
