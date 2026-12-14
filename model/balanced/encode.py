"""Score all members of a tone group at each proposed position, without seeing labels."""
import numpy as np,onnx,onnxruntime as ort,json,sys,time
from pathlib import Path
from opencc import OpenCC
root=Path(sys.argv[1])
# Run the large final vocabulary projection only at masked positions.
m=onnx.load(root/'model_quantized.onnx')
node=m.graph.node[-2]
assert node.name=='/cls/predictions/decoder/MatMul'
m.graph.input.append(onnx.helper.make_tensor_value_info('indices',onnx.TensorProto.INT64,['batch_size',2]))
m.graph.node.insert(len(m.graph.node)-2,onnx.helper.make_node('GatherND',[node.input[0],'indices'],['masked']))
m.graph.node[-2].input[0]='masked'
del m.graph.output[0].type.tensor_type.shape.dim[1]
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
model=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
del m
cc=OpenCC('t2s')
vocab={s:i for i,s in enumerate((root/'vocab.txt').read_text().rstrip('\n').split('\n'))}
assert len(vocab)==21128 and vocab['我']==2769 and vocab['[MASK]']==103
from functools import lru_cache
@lru_cache(None)
def token(c):return vocab.get(cc.convert(c),vocab.get(c,100))
def encode(data):
    batch=[]
    for row in data:
        s=row['text']
        for p in row['positions']:
            i=p['i']
            left=[token(c) for c in s[max(0,i-8):i] if not c.isspace()]
            right=[token(c) for c in s[i+1:i+9] if not c.isspace()]
            batch.append(([101]+left+[103]+right+[102],1+len(left),p))
    start=time.time()
    for j in range(0,len(batch),32):
        group=batch[j:j+32]
        x=np.zeros((len(group),max(len(g[0]) for g in group)),np.int64)
        for k,(ids,idx,p) in enumerate(group):x[k,:len(ids)]=ids
        logits=model.run(None,dict(input_ids=x,token_type_ids=np.zeros_like(x),
            attention_mask=(x!=0).astype(np.int64),indices=np.array([[k,g[1]] for k,g in enumerate(group)],np.int64)))[0]
        for v,(_,_,p) in zip(logits,group):
            p['bert']=[float(v[token(o[0])]-v.max()) if token(o[0])!=100 else -18 for o in p['options']]
        if j%1024==0:print(j,len(batch),round(time.time()-start,1),flush=True,file=sys.stderr)
    return data
if __name__=="__main__":
    for part in sys.argv[2:]:
        result=encode([json.loads(line) for line in (root/(part+'.jsonl')).open()])
        (root/(part+'.bert')).write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')))
