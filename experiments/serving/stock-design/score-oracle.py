"""Compare two fixed, query-local archived score normalizations with exact RRF."""
from collections import Counter
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
import resource
import runpy
import sys
import time

P=Path('/pin')
PIN={'parent.py':'672a2cc549578493e08c4c199cf6cbdf68cb9f241efe0aea7f0b59cbaa6a05b9',
     'parent.json':'b74e63e0e809734292524d7617183d4e67f7f1b0dc936504f1e13fa0249414aa',
     'families.jsonl':'1eb24e8b6441327b88c8fa01c625815f78734a3c97cface895fda740cee1eb4f'}
MODES=('native_rrf','top1_scale','top10_scale')
METRICS=('ndcg10','recall1000')


def gaps(s,anchor):
    g=s.astype('float64')-float(s[-1]); preferred=g[anchor]
    scale=preferred or g[0]
    return g/(scale or 1),int(preferred==0 and scale!=0),int(scale==0)


def rational(s,anchor):
    floor=Fraction(float(s[-1])); nominal=Fraction(float(s[anchor]))-floor
    scale=nominal or Fraction(float(s[0]))-floor
    if not scale: return lambda i: Fraction()
    return lambda i:(Fraction(float(s[i]))-floor)/scale


def oracle(arms,scores,anchor,tie):
    values={}
    for row,s in zip(arms,scores,strict=True):
        exact=rational(s,anchor)
        for i,k in enumerate(row):
            v=int(k); values[v]=values.get(v,0)+exact(i)
    return sorted(values,key=lambda d:(values[d],tie[d]),reverse=True)


def ordered(pool,top,sa,sb,xa,xb,tie,ia,ib,idx,stats,np):
    values=xa[ia]+xb[ib]
    order=np.lexsort((-tie[pool],-values))
    ranked=values[order]
    # Inputs are finite binary32. Gaps, ratios and their sum are far from
    # binary64 under/overflow. Four rounding operations per term/sum, with
    # nonnegative contributions, give a < 8 eps relative comparison guard.
    links=np.flatnonzero((ranked[:-1]>0)&(ranked[:-1]-ranked[1:]<=16*np.finfo(np.float64).eps*ranked[:-1]))
    if len(links):
        exact=(rational(sa,idx),rational(sb,idx)); split=np.flatnonzero(np.diff(links)!=1)+1
        for run in np.split(links,split):
            first,last=run[0],run[-1]+2
            def key(i):
                x,y=ia[i],ib[i]
                return (exact[0](x-1) if x else 0)+(exact[1](y-1) if y else 0),tie[pool[i]]
            order[first:last]=sorted(order[first:last],key=key,reverse=True)
            stats['exact_comparison_blocks']+=1; stats['exact_block_positions']+=int(last-first)
    stats['ordered_top10_changed']+=not np.array_equal(pool[order[:10]],top)
    return pool[order]


def calibrate(a,b,sa,sb,top,l,r,tie,pos,stats,np):
    pool=np.union1d(a,b); l[a]=pos[:len(a)]; r[b]=pos[:len(b)]
    ia=l[pool]; ib=r[pool]; l[a]=0; r[b]=0
    out=[]
    for i,anchor in enumerate((0,9)):
        x,f1,z1=gaps(sa,anchor); y,f2,z2=gaps(sb,anchor)
        c=stats[i]; c.update(scale_fallbacks=f1+f2,flat_score_sources=z1+z2)
        out.append(ordered(pool,top,sa,sb,np.insert(x,0,0.),np.insert(y,0,0.),tie,ia,ib,anchor,c,np))
    return out


def fixtures(np):
    scratch=np.zeros((2,32),dtype=np.int64); pos=np.arange(1,13); tie=np.arange(31,-1,-1)
    a=np.arange(12); b=np.arange(6,18); cases=0
    seq=np.arange(16,4,-1,dtype=np.float32)
    for sa,sb in ((seq,seq*.25),(seq,np.zeros(12,dtype=np.float32)),
                  (np.array([3]+[0]*11,dtype=np.float32),seq), (seq,seq+np.float32(0.000001))):
        stats=(Counter(),Counter()); rows=calibrate(a,b,sa,sb,a[:10],*scratch,tie,pos,stats,np)
        for row,anchor in zip(rows,(0,9),strict=True):
            assert row.tolist()==oracle((a,b),(sa,sb),anchor,tie); cases+=1
    for anchor in (0,9):
        assert np.array_equal(gaps(seq,anchor)[0],gaps(seq*2-3,anchor)[0]); cases+=1
    return cases


def scores(name,ids,shape,np):
    with np.load(P/name,allow_pickle=False) as z:
        q=z['query_ids'].tolist(); meta={qid:i for i,qid in enumerate(q)}
        o=z['rank_offsets']; s=z['rank_scores']
        assert len(o)==len(q)+1 and o[0]==0 and o[-1]==len(s) and s.dtype==np.dtype('<f4')
        ordered=np.stack([s[o[meta[i]]:o[meta[i]+1]] for i in ids])
    assert ordered.shape==shape and np.isfinite(ordered).all()
    assert np.all(ordered[:,:-1]>=ordered[:,1:])
    return ordered


def main():
    start=time.monotonic(); sys.path.insert(0,'/packages'); import numpy as np
    test=fixtures(np)
    for f,sha in PIN.items():
        with (P/f).open('rb') as s:
            assert file_digest(s,'sha256').hexdigest()==sha
    h=runpy.run_path(str(P/'parent.py'))
    assert all(h['digest'](P/f)==sha for f,sha in h['PIN'].items())
    old,previous,selection=map(h['get'],('parent.json','fusion.json','selection.json'))
    N,D=h['N'],h['D']; ids=selection['selection']['query_ids']
    assert len(set(ids))==N and not selection['prospective_final_comparative_outcomes_opened']
    assert not set(ids)&set(selection['fresh_confirmation_primary']['query_ids'])
    selected=set(ids); families={}
    with (P/'families.jsonl').open() as f:
        for line in f:
            row=json.loads(line); q=row['id']
            if q in selected:
                assert q not in families
                families[q]=row['group']
    assert families.keys()==selected
    uf,groups=np.unique([families[q] for q in ids],return_inverse=True); assert len(uf)==1865
    with np.load(P/'axes.npz',allow_pickle=False) as z:
        docs=z['document_ids']; assert z['query_ids'].tolist()==ids and len(set(docs))==D
        allowed=np.unpackbits(z['admissible_masks_packed'],axis=1,count=D,bitorder='little')
        off,gi,gg=(z[k] for k in ('qrel_offsets','qrel_indices','qrel_grades')); assert np.all(gg==1)
    names=('bm25.npz','pool29.npz','pool43.npz'); loaded=[h['load_rank'](P/k,ids,docs,np) for k in names]
    (bm,g),(p29,_),(p43,_)=loaded
    assert sum(map(len,g))==27050==old['original_positive_edges']
    assert all(gold==set(gi[off[q]:off[q+1]]) for q,gold in enumerate(g))
    assert all(np.take_along_axis(allowed,a,axis=1).all() for a,_ in loaded)
    sb,s29,s43=[scores(n,ids,a.shape,np) for n,(a,_) in zip(names,loaded,strict=True)]
    tie=np.argsort(np.argsort(docs,kind='stable'),kind='stable'); l,r=np.zeros((2,D),dtype=np.int64)
    canon=runpy.run_path(str(P/'fusion.py')); fuse=canon['rank_fusion']; weights=np.asarray(h['WEIGHT'])
    pos=np.arange(1,1001,dtype=np.int64); judged=np.zeros(D,dtype=bool)
    values=np.empty((2,N,3,2)); hits=np.zeros((2,3),dtype=np.int64)
    stats=[(Counter(),Counter()) for _ in range(2)]; union=[0,0]; real=0
    for q,(b,a,c,gold) in enumerate(zip(bm,p29,p43,g,strict=True)):
        gj=gi[off[q]:off[q+1]]; judged[gj]=True
        den=h['IDEAL'][min(10,len(gold))]
        for i,(dense,ds) in enumerate(((a,s29[q]),(c,s43[q]))):
            base=fuse(b,dense,l,r,tie); union[i]+=len(base)
            alternatives=calibrate(b,dense,sb[q],ds,base[:10],l,r,tie,pos,stats[i],np)
            for k,rank in enumerate((base,*alternatives)):
                assert len(rank)==len(base)
                if k and q%197==0:
                    assert rank.tolist()==oracle((b,dense),(sb[q],ds),(0,9)[k-1],tie); real+=1
                mask=judged[rank[:1000]]; m=mask[:10]
                values[i,q,k]=m@weights/den,mask.sum()/len(gold)
                hits[i,k]+=m.any()
        judged[gj]=False
    means=values.mean(1)
    for j,key in enumerate(('29','43')):
        ref=previous['per_seed'][key]
        np.testing.assert_allclose(means[j,0],np.asarray(ref['fused_mean'])[[0,2]],atol=1e-12,rtol=0)
        assert union[j]==ref['union_positions'] and hits[j,0]==ref['top10_any_hits'][-1]
    val=values.mean(axis=0)
    dif=np.column_stack([val[:,1]-val[:,0],val[:,2]-val[:,0],val[:,2]-val[:,1]])
    intervals=canon['intervals'](dif,groups,20000,48210047)
    contrast={}
    for i,key in enumerate(('top1_minus_rrf','top10_minus_rrf','top10_minus_top1')):
        contrast[key]={m:dict(mean=float(dif[:,2*i+j].mean()),adjusted_interval=intervals[2*i+j]) for j,m in enumerate(METRICS)}
    per_seed={str(seed):{name:dict(zip(METRICS,means[j,i].tolist(),strict=True))|dict(hit10_queries=int(hits[j,i]),
              **(stats[j][i-1] if i else {})) for i,name in enumerate(MODES)} for j,seed in enumerate((29,43))}
    score_bytes=int(sb.nbytes+s29.nbytes+s43.nbytes)
    bind=dict(pins=PIN|h['PIN'],queries=N,candidates=D,original_positive_pairs=27050,families=len(uf),
              contrast='For the same full 1000/1000 candidate union, blend equal weights of archived score gaps above the last score, scaled by the top score gap or the tenth. An unlisted candidate contributes zero, not an observed missing score. If tenth equals floor use top gap; if top equals floor use zero for that source.',
              checks='Binary32 score order checked, read only. Roundoff-ambiguous positive score groups ordered by exact rational score, then ID.',
              uncertainty='Same 20,000 paired family draws for six reported contrasts, PCG64 seed 48210047, two-sided Bonferroni percentile intervals. Descriptive post-hoc exposed DEV only.')
    h['save']('binding.json',bind)
    ru=resource.getrusage(resource.RUSAGE_SELF)
    h['save']('result.json',dict(binding_sha256=h['digest']('binding.json'),source_sha256=h['digest']('/code/design.py'),
              per_seed=per_seed,two_seed={m:dict(zip(METRICS,v,strict=True)) for m,v in zip(MODES,means.mean(0).tolist(),strict=True)},
              contrasts=contrast,draws=20000,rrf_rows=2*N,score_rows=4*N,independent_full_fraction_checks=real,synthetic_cases=test,
              archive_positions=old['archived_rank_positions'],archived_score_bytes=score_bytes,logical_inputs=sum((P/f).stat().st_size for f in bind['pins']),
              elapsed_s=time.monotonic()-start,user_s=ru.ru_utime,sys_s=ru.ru_stime,peak_rss_kib=ru.ru_maxrss))
    print(f'{4*N} score-fusion rows, {real} independent full Fraction orders, {test} synthetic cases and sealed RRF parity passed.')


if __name__=='__main__':
    main()
