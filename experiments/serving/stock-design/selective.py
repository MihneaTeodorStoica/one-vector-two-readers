"""Reduce opposite-source score requests at the fixed 100-entry legal prefix."""
from collections import Counter
from hashlib import file_digest
from heapq import heapify,heappop,heappush
from itertools import product
from math import gcd
from pathlib import Path
import resource
import runpy
import sys
import time

P=Path('/pin')
PIN={'parent.py':'672a2cc549578493e08c4c199cf6cbdf68cb9f241efe0aea7f0b59cbaa6a05b9',
     'scores.py':'2e0eefac79559b4ca2a6ef882e63cdfeeb3c4a8cb5c5255feb5e97d70e087ec8',
     'scores.json':'f07a000d630615a9a93bc0914a6908db88d9c66e3c215da5029a4e70370e74cf',
     'prefix.json':'0029217df2aa9e33c92fabdd7efa0086ba8512548f307e7a9fe5db71b1abfb2b'}
DEPTH=100
K=10
MODES=('eager','one_batch','lazy')


def one_batch(bounds,tie,probe,k):
    floor=sorted(((lo,tie[i]) for i,(lo,_,_) in bounds.items()),reverse=True)[k-1]
    seen={}
    for i,(lo,hi,missing) in bounds.items():
        if (hi,tie[i])>=floor:
            seen[i]=lo if hi==lo else lo+probe(i,missing)
            assert lo<=seen[i]<=hi
    order=sorted(seen,key=lambda i:(seen[i],tie[i]),reverse=True)[:k]
    assert len(order)==k
    return order,seen[order[-1]]


def lazy(bounds,tie,probe,k):
    heap=[(-hi,-tie[i],i,lo,missing) for i,(lo,hi,missing) in bounds.items()]
    heapify(heap); order=[]
    while True:
        minus,t,i,lo,missing=heappop(heap)
        if -minus==lo:
            order.append(i)
            if len(order)==k: return order,lo
        else:
            exact=lo+probe(i,missing)
            assert lo<=exact<=-minus
            heappush(heap,(-exact,t,i,exact,missing))


def fixtures():
    n=0; tie=[3,0,2,1]
    for bounds in ({0:(0,3,0),1:(3,3,0),2:(1,4,1),3:(2,4,1)},
                   {0:(7,7,0),1:(5,6,0),2:(6,6,1),3:(0,0,1)}):
        for vals in product(*(range(lo,hi+1) for lo,hi,_ in bounds.values())):
            for k in (1,2,4):
                order=sorted(bounds,key=lambda i:(vals[i],tie[i]),reverse=True)[:k]
                for alg in (one_batch,lazy):
                    read=set()
                    def probe(i,s):
                        lo,hi,x=bounds[i]; assert s==x and lo<hi and i not in read
                        read.add(i); return vals[i]-lo
                    assert alg(bounds,tie,probe,k)==(order,vals[order[-1]])
                    n+=1
    return n


def word(value):
    n,d=float(value).as_integer_ratio()
    return n<<(149-(d.bit_length()-1))


def make_params(raw,other):
    floor=[word(s[-1]) for s in (raw,other)]
    head=[word(s[0])-f for s,f in zip((raw,other),floor,strict=True)]
    den=[word(s[9])-f or h for s,f,h in zip((raw,other),floor,head,strict=True)]
    g=gcd(*den) or 1
    scale=(int(bool(den[0]))*((den[1] or g)//g),int(bool(den[1]))*((den[0] or g)//g))
    return floor,scale


def summary(xs):
    s=sorted(xs); n=len(s)
    return dict(total=sum(s),p50=s[(n*50+99)//100-1],p95=s[(n*95+99)//100-1],maximum=s[-1],zero_rows=s.count(0))


def main():
    start=time.monotonic(); sys.path.insert(0,'/packages'); import numpy as np
    test=fixtures()
    for f,sha in PIN.items():
        with (P/f).open('rb') as s:
            assert file_digest(s,'sha256').hexdigest()==sha
    h=runpy.run_path(str(P/'parent.py')); sc=runpy.run_path(str(P/'scores.py'))
    assert all(h['digest'](P/f)==sha for f,sha in h['PIN'].items())
    sel,ref,cert=map(h['get'],('selection.json','scores.json','prefix.json'))
    N,D=h['N'],h['D']; ids=sel['selection']['query_ids']
    assert len(set(ids))==N and not sel['prospective_final_comparative_outcomes_opened']
    assert not set(ids)&set(sel['fresh_confirmation_primary']['query_ids'])
    with np.load(P/'axes.npz',allow_pickle=False) as z:
        docs=z['document_ids']; assert z['query_ids'].tolist()==ids and len(set(docs))==D
        allowed=np.unpackbits(z['admissible_masks_packed'],axis=1,count=D,bitorder='little')
    names=('bm25.npz','pool29.npz','pool43.npz'); data=[h['load_rank'](P/k,ids,docs,np) for k in names]
    (bm,g),(p29,_),(p43,_)=data
    assert sum(map(len,g))==27050 and all(np.take_along_axis(allowed,a,axis=1).all() for a,_ in data)
    raw=[sc['scores'](n,ids,a.shape,np) for n,(a,_) in zip(names,data,strict=True)]
    tie=np.argsort(np.argsort(docs,kind='stable'),kind='stable').tolist(); l,r=np.zeros((2,D),dtype=np.int64)
    np_tie=np.asarray(tie); pos=np.arange(1,1001,dtype=np.int64)
    by_mode={m:[] for m in MODES}; counts={m:Counter() for m in MODES}; per_seed={}
    real=0; ignored=Counter(); scores=[[],[]]
    for j,dense in enumerate((p29,p43),1):
        per_seed[str((29,43)[j-1])]={m:[] for m in MODES}
        local=per_seed[str((29,43)[j-1])]
        for q,(b,a,gold) in enumerate(zip(bm,dense,g,strict=True)):
            sa,sb=raw[0][q],raw[j][q]; src=(sa,sb)
            floor,scale=make_params(sa,sb)
            def value(arm,n): return (word(src[arm][n-1])-floor[arm])*scale[arm] if n else 0
            prefix=tuple({int(d):value(k,i) for i,d in enumerate(rank[:DEPTH],1)} for k,rank in enumerate((b,a)))
            fa,fb=(value(k,DEPTH) for k in range(2)); tail=(fa,fb)
            b_,a_=prefix
            bounds={d:(u+a_.get(d,0),u+a_.get(d,fb),1) for d,u in b_.items()}
            bounds.update((d,(u,u+fa,0)) for d,u in a_.items() if d not in b_)
            pool=np.union1d(b,a); l[b]=pos; r[a]=pos
            ia,ib=l[pool],r[pool]; observed=(l,r)
            calibrated=[np.insert(sc['gaps'](s,9)[0],0,0.) for s in src]
            exact=sc['ordered'](pool,pool[:0],sa,sb,*calibrated,np_tie,ia,ib,9,ignored,np)[:K].tolist()
            scores[j-1].append(h['metric'](exact,gold))
            exact_cover=all(d in bounds for d in exact)
            floor_exact=value(0,l[exact[-1]])+value(1,r[exact[-1]])
            proof=exact_cover and floor_exact>fa+fb
            eager={(d,1) for d in b_ if d not in a_}|{(d,0) for d in a_ if d not in b_}
            by_mode['eager'].append(len(eager)); local['eager'].append(len(eager)); counts['eager']['certified_rows']+=proof
            counts['eager']['source_rows_touched']+=len({x[1] for x in eager})
            for alg in (one_batch,lazy):
                name=alg.__name__; reads=set()
                def lookup(d,s):
                    key=d,s; assert key in eager and key not in reads
                    reads.add(key)
                    return value(s,observed[s][d])
                ranked,kth=alg(bounds,tie,lookup,K)
                success=kth>fa+fb
                assert success==proof and (not success or (ranked==exact and kth==floor_exact))
                by_mode[name].append(len(reads)); local[name].append(len(reads))
                counts[name].update(certified_rows=int(success),source_rows_touched=len({s for _,s in reads}),
                                    unlisted_returns=sum(1 for d,s in reads if observed[s][d]==0))
            assert local['lazy'][-1]<=local['one_batch'][-1]<=local['eager'][-1]
            if q%197==0:
                assert exact==sc['oracle']((b,a),src,9,tie)[:K]; real+=1
            l[b]=0; r[a]=0
    for s,a in per_seed.items():
        q=0 if s=='29' else 1
        assert abs(float(np.mean(scores[q]))-ref['per_seed'][s]['top10_scale']['ndcg10'])<1e-12
    assert counts['eager']['certified_rows']==cert['aggregate']['with_opposite_lookups']['at_probes']['100']
    result={name:summary(x)|dict(counts[name]) for name,x in by_mode.items()}
    bind=dict(pins=PIN|h['PIN'],queries=N,candidates=D,original_positive_pairs=27050,
              contrast='Fixed tenth-gap blend and 100 prefixes with all scale anchors. Eager asks all missing opposite contributions. One batched round asks only candidates whose upper key can match the tenth lower key. Lazy best-first asks from the upper-key heap until ten exact ranks are determined.',
              proof='Use exact arithmetic from binary32 originals. Unseen outside upper = sum of last seen normalized scores. Ordered visible top ten may be certified only if kth strictly exceeds this; otherwise count original full search as fallback, excluded from reported lookup totals.',
              accounting='Conceptual requests and distinct opposite source rows touched. Lazy can serialize many lookups; batching or resident index may change I/O/latency. No actual request transport or scoring endpoint measured.')
    h['save']('binding.json',bind)
    ru=resource.getrusage(resource.RUSAGE_SELF)
    h['save']('result.json',dict(binding_sha256=h['digest']('binding.json'),source_sha256=h['digest']('/code/design.py'),
             modes=result,per_seed={s:{m:summary(xs) for m,xs in modes.items()} for s,modes in per_seed.items()},
             rows=2*N,independent_full_fraction_checks=real,synthetic_cases=test,
             logical_inputs=sum((P/f).stat().st_size for f in bind['pins']),elapsed_s=time.monotonic()-start,
             user_s=ru.ru_utime,sys_s=ru.ru_stime,peak_rss_kib=ru.ru_maxrss))
    print(f'{2*N} matched proofs, {real} independent full Fraction orders, {test} synthetic request settlements and all lookup-count assertions passed.')


if __name__=='__main__':
    main()
