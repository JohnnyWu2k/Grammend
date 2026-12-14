"""Context-only ranker. No source, topic, glyph ID, generator rank or label-derived features."""
import json
from pathlib import Path
import numpy as np
def examples(rows):
    X=[];labels=[];where=[]
    for idx,row in enumerate(rows):
        for p in row['positions']:
            opts=p['options']; logits=p['bert']
            original=opts[0][1:]
            for j,option in enumerate(opts[1:],1):
                x=option[1:]
                rival=max([b for k,b in enumerate(logits) if k and k!=j],default=-20)
                v=[logits[j],logits[0],logits[j]-logits[0],logits[j]-rival,
                   max(logits)-logits[0],x[0],x[1]-original[1],x[2]-original[2],
                   x[3]-original[3],x[4]-original[4],x[6]-original[6],*original[1:10],*x[1:10],
                   x[16],x[17]]
                X.append(v)
                labels.append(row['target'][p['i']]==option[0])
                where.append((idx,p['i'],option[0]))
    return np.array(X,dtype='float32').reshape(-1,31),np.array(labels,dtype=int),where

def pick(rows,where,scores):
    predictions=[{} for row in rows]
    for (idx,i,c),s in zip(where,scores):
        if s>predictions[idx].get(i,(-np.inf,''))[0]:predictions[idx][i]=(float(s),c)
    return predictions

def evaluate(rows,preds,threshold,source=None):
    result={}
    for row,edits in zip(rows,preds):
        domain=row['domain']
        r=result.setdefault(domain,dict(clean=0,flags=0,corrupt=0,hits=0,extra=0,only=0))
        if source:hit,count=row[source]
        else:
            chosen=[(i,c) for i,(s,c) in edits.items() if s>=threshold]
            count=len(chosen)
            hit=int(any(row['target'][i]==c for i,c in chosen))
        if row['text']==row['target']:
            r['clean']+=1;r['flags']+=int(count>0)
        else:
            r['corrupt']+=1;r['hits']+=hit;r['extra']+=count-hit;r['only']+=int(hit and count==1)
    return result

def infer(model,X):
    score=np.full(len(X),model['bias'],float)
    for tree in model['trees']:
        def walk(j,idx):
            node=tree[j]
            if len(node)==1:score[idx]+=node[0];return
            k,t,l,r=node
            cond=X[idx,k].astype(float)<=t
            walk(l,idx[cond]);walk(r,idx[~cond])
        walk(0,np.arange(len(X)))
    return score
