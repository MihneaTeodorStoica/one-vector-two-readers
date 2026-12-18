"""Compare exact lexical selection contracts on the original MLDR BM25S index."""
import ast
from hashlib import file_digest
from heapq import nlargest
from importlib.metadata import version
from itertools import product
import json
from math import gcd
from pathlib import Path
import resource
import runpy
import sys
import time
P=Path('/inputs/data')
BM=P/'bm25'
PIN={
    'lexical.py':'690ee904552607258b3c195c4127ce3d139eb3bec994699e8836b145e81a2b57',
    'native.py':'ffae9e6fc422c808fb504d23329330a88b58e2da6b032aa421e1918a47da16a5',
    'evaluation.json':'da115874795678e6a3bc0ed61768a603d07585a60497c0fcdb7e5bf3106e4a44',
    'index.json':'37fdcdbb422a31a0f78dbea5e5d89d993c49636dd4016fc02f74220d1040d76e',
    'queries.jsonl':'981a2d15cafffa9e145fe41a8c4aed1c3736d67cbf20bdad0023654a99871940',
    'raw.npz':'10f1c70177b37d1a1224c26220bbfd64ea0bbf5c31f17fd886f2b552317eadae',
    'frozen.jsonl':'0da4c3f75c6d1f4d134f907642f2ab569d99639fa06af96a81f7920ce6211e1d',
    'last.jsonl':'0907a3a7b106b56af597b4d83deb823574250d7c8444ae87ceb6631cf122d022',
    'released.jsonl':'106e5c9a009e1e5c8ca96fdae6d3e3d7d0a927c4f9e54d37d0d59bcc5ec794df',
    'methods.py':'addf108d836db5193968c0a46867c754087b1f07b28a6143cacaa6c8d9af8564',
    'selective.py':'a68f6f7ae65f6d9e463b5a688b8daa6595f5fec61355881b859ec8664bf9b2e9',
    'score-oracle.py':'2e0eefac79559b4ca2a6ef882e63cdfeeb3c4a8cb5c5255feb5e97d70e087ec8',
    'local/deps/bm25s-0.3.16.dist-info/METADATA':'55f1cf1cff7ff14aa5437f2fdb8ee1960b53e9b65358183be0a80fe85055ef47',
    'local/deps/pystemmer-3.1.0.dist-info/METADATA':'60d89408e47c14b816b5cfbba4cede14081ce7ea65ec5aaeda4bc25c195bcbc6',
}
PROFILES=('frozen','last','released')
N,D,K,TOP=200,200000,1000,10
STRIDE,GROUP,REPEATS=5,5,2
MODES=('stock','ordered','membership')


def digest(path):
    with open(path,'rb') as f:
        return file_digest(f,'sha256').hexdigest()


def save(name,value):
    with open(name,'x') as out:
        json.dump(value,out,sort_keys=True,allow_nan=False)
        out.write('\n')


def load(name):
    with (P/name).open() as f:
        return json.load(f)


def validate(scores,mask,np):
    if scores.ndim!=1 or scores.shape!=mask.shape or not mask.any() or not np.isfinite(scores).all():
        raise ValueError('invalid native score or eligibility axis')


def selected(scores,mask,tie,k,np):
    validate(scores,mask,np)
    pos=np.flatnonzero(mask)
    if len(pos)<=k:
        return pos,0
    eligible=scores if len(pos)==len(scores) else scores[pos]
    cut=np.partition(eligible,len(eligible)-k)[-k]
    above=pos[eligible>cut]
    equal=pos[eligible==cut]
    need=k-len(above)
    width=len(equal)
    if width>need:
        subset=np.argpartition(tie[equal],width-need)[-need:]
        equal=equal[subset]
    return np.concatenate((above,equal)),width


def ordered(scores,mask,tie,k,np):
    pos,width=selected(scores,mask,tie,k,np)
    values=scores[pos]
    order=np.lexsort((-tie[pos],-values))
    return pos[order],values[order],width


def anchors(values,np):
    return float(values.max()),float(np.partition(values,len(values)-TOP)[-TOP]),float(values.min())


def exact_fusion(a,b,sa,sb,known,word):
    raw_anchors=tuple(tuple(map(word,r)) for r in (known,(sb[0],sb[9],sb[-1])))
    den=[t-low or h-low for h,t,low in raw_anchors]
    g=gcd(*den) or 1
    scale=(int(bool(den[0]))*((den[1] or g)//g),int(bool(den[1]))*((den[0] or g)//g))
    fused={}
    for docs,raw,(_,_,floor),weight in zip((a,b),(sa,sb),raw_anchors,scale,strict=True):
        for d,s in zip(docs,raw,strict=True):
            i=int(d)
            fused[i]=fused.get(i,0)+(word(s)-floor)*weight
    return tuple(nlargest(TOP,fused,key=lambda d:(fused[d],d)))


def verify_runtime(b,idx,lex,np):
    assert b['implementation']==idx['identity']['implementation']
    ident=b['implementation']
    bm25,scipy,stemmer=(lex[name] for name in ('bm25s','scipy','Stemmer'))
    root=Path(bm25.__file__).resolve().parent
    assert bm25.__version__==ident['bm25s']['version'],(bm25.__version__,root)
    assert version('PyStemmer')==ident['PyStemmer']['version']
    assert digest(stemmer.__file__)==ident['PyStemmer']['binary_sha256'],stemmer.__file__
    assert (np.__version__,scipy.__version__)==(ident['numpy']['version'],ident['scipy']['version'])
    assert sys.version==ident['python'] and lex['_tokenizer_identity']()==idx['identity']['tokenizer']
    bm_files={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob('*.py'))}
    assert lex['_object_sha256'](bm_files)==ident['bm25s']['python_code_sha256']
    extra=sum((root/k).stat().st_size for k in bm_files)+Path(stemmer.__file__).stat().st_size
    return extra


def stock_class(np):
    p=P/'native.py'
    spec=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='NativeRanker')
    glob={'np':np}
    exec(compile(ast.Module(body=[spec],type_ignores=[]),str(p),'exec'),glob)
    return glob['NativeRanker']


def fixtures(klass,np):
    docs=['d','a','c','e','b']
    where={d:i for i,d in enumerate(docs)}
    stock=klass(docs)
    cases=0
    for s,m,k in product(product(range(3),repeat=5),((1,1,1,1,1),(0,1,0,1,1),(0,0,1,0,0)),(1,2,4)):
        scores=np.array(s,dtype=np.float32)
        mask=np.array(m,dtype=bool)
        a,vs,_=ordered(scores,mask,stock.id_rank,k,np)
        ref=stock.top(scores,mask,cutoff=k)
        assert a.tolist()==[where[d] for d,_ in ref] and vs.tolist()==[v for _,v in ref]
        cases+=1
    for scores,mask in ((np.array([np.nan]*5),np.ones(5,dtype=bool)),(np.zeros(5),np.zeros(5,dtype=bool))):
        try:
            selected(scores,mask,stock.id_rank,2,np)
        except ValueError:
            cases+=1
        else:
            raise AssertionError('invalid selector input was accepted')
    s=np.array([19]+[4]*15,dtype=np.float32)
    # Tenth and floor tie; normalization must retain the max-score fallback.
    assert anchors(s[::-1],np)==(19,4,4)
    return cases+1


def dense_rows(mapping,queries,np):
    dense={}
    for profile in PROFILES:
        rows={}
        with (P/f'{profile}.jsonl').open() as f:
            for line in f:
                rec=json.loads(line)
                q=rec['query_id']; ids,values=zip(*rec['ranking'],strict=True)
                assert q not in rows and len(set(ids))==len(ids)==K
                x=np.fromiter((mapping[d] for d in ids),dtype=np.int32,count=K)
                s=np.array(values,dtype=np.float32)
                assert np.isfinite(s).all() and (s[:-1]>=s[1:]).all() and np.array_equal(s,np.asarray(values,dtype=np.float64))
                rows[q]=(x,s)
        assert rows.keys()==queries.keys()
        dense[profile]=rows
    return dense


def main():
    start=time.monotonic()
    sys.path.insert(0,'/packages')
    import numpy as np
    for n,h in PIN.items():
        assert digest(P/n)==h,n
    ev,idx=load('evaluation.json'),load('index.json')
    b=ev['identity']['binding']
    assert ev['complete'] and ev['identity']['authorization'] is None and b['query_role']=='dev' and b['source']=='mldr_en'
    assert (b['query_count'],b['corpus_documents'],b['top_k'])==(N,D,K)
    assert b['index_manifest_sha256']==PIN['index.json'] and b['query_sha256']==PIN['queries.jsonl']
    assert idx['complete'] and idx['index_sha256']==b['index_sha256'] and idx['identity']['source']=='mldr_en'
    indexpins={x['file']:x['sha256'] for x in idx['artifacts']}
    def check_index():
        return all((BM/x['file']).stat().st_size==x['bytes'] and digest(BM/x['file'])==x['sha256']
                   for x in idx['artifacts'])
    assert len(indexpins)==6 and check_index()
    lex=runpy.run_path(str(P/'lexical.py'))
    extra=verify_runtime(b,idx,lex,np)
    klass=stock_class(np)
    checks=fixtures(klass,np)
    bm25=lex['bm25s']
    model=bm25.BM25.load(BM,mmap=True,load_corpus=False,allow_pickle=False,show_progress=False,verbosity=0,
                        override_params={'auto_compile':False,'backend':'numpy'})
    with (BM/'documents.jsonl').open(encoding='utf-8') as f:
        candidates=lex['_Candidates']([json.loads(r) for r in f])
    stock=klass(candidates.ids)
    with (P/'queries.jsonl').open() as f:
        seq=[lex['_query_row'](json.loads(r),{'query_role':'dev'}) for r in f]
    queries={q['id']:q for q in seq}
    assert len(seq)==len(queries)==N and all(q['source']=='mldr_en' for q in seq)
    assert model.scores['num_docs']==len(candidates.ids)==D
    for q in seq:
        assert candidates.mask(q).sum()>=K
    with np.load(P/'raw.npz',allow_pickle=False) as reference:
        assert reference['document_ids'].tolist()==candidates.ids and reference['query_ids'].tolist()==list(queries)
        assert np.array_equal(reference['rank_offsets'],np.arange(N+1)*K)
        published=reference['rank_indices'].reshape(N,K),reference['rank_scores'].reshape(N,K)
    ordered_ids=sorted(queries)
    axis={q:i for i,q in enumerate(queries)}
    ties=stock.id_rank
    to_pos=candidates.positions
    archive=dense_rows(to_pos,queries,np)
    integer,method,sc=(runpy.run_path(str(P/n)) for n in ('selective.py','methods.py','score-oracle.py'))
    word=integer['word']
    vector=method['guarded_vector'](np,integer)
    tape=[]
    fractions=0
    def get(q):
        tokens=lex['_tokenize']([queries[q]['text']])
        table={i:model.vocab_dict.get(d) for d,i in tokens.vocab.items()}
        ids=[table[i] for i in tokens.ids[0] if table[i] is not None]
        scores=model.get_scores_from_ids(ids)
        allowed=candidates.mask(queries[q])
        return scores,allowed
    def record(scores,mask,mode):
        if mode=='stock':
            values=stock.top(scores,mask,cutoff=K)
            pos=np.fromiter((to_pos[d] for d,_ in values),dtype=np.int64,count=K)
            return pos,scores[pos]
        if mode=='ordered':
            a,x,_=ordered(scores,mask,ties,K,np)
            return a,x
        a,_=selected(scores,mask,ties,K,np)
        x=scores[a]
        return a,x,anchors(x,np)
    def verify(q,value,mode):
        i=axis[q]
        pos,vals=published[0][i],published[1][i]
        ids,x,*hint=value
        if mode=='membership':
            order=np.argsort(ids); target=np.argsort(pos)
            assert np.array_equal(ids[order],pos[target]) and np.array_equal(x[order].view('<u4'),vals[target].view('<u4'))
            assert hint[0]==(float(vals[0]),float(vals[9]),float(vals[-1]))
        else:
            assert np.array_equal(ids,pos) and np.array_equal(x.view('<u4'),vals.view('<u4'))
    for i,q in enumerate(ordered_ids):
        s,valid=get(q)
        pos,vals,n=ordered(s,valid,ties,K,np)
        verify(q,(pos,vals),'ordered')
        ids,width=selected(s,valid,ties,K,np)
        xs=s[ids]
        hint=anchors(xs,np)
        verify(q,(ids,xs,hint),'membership')
        assert n==width
        tape.append([n,int(((s>vals[-1])&valid).sum()),int(valid.sum())])
        old_a=ties[pos].astype('<u4')+1
        new_a=ties[ids].astype('<u4')+1
        for profile in PROFILES:
            dense,raw=archive[profile][q]
            dense_tied=ties[dense].astype('<u4')+1
            result=vector(old_a,dense_tied,vals,raw)[0]
            assert result==exact_fusion(new_a,dense_tied,xs,raw,hint,word)
            if i%29==0:
                assert result==tuple(sc['oracle']((old_a,dense_tied),(vals,raw),9,range(D+1))[:TOP])
                fractions+=1
    sample=ordered_ids[::STRIDE]
    def measure(mode,qs):
        source_ns=0
        values=[]
        start=time.monotonic_ns()
        for q in qs:
            t=time.monotonic_ns()
            s,valid=get(q)
            source_ns+=time.monotonic_ns()-t
            values.append(record(s,valid,mode))
        ns=time.monotonic_ns()-start
        for q,row in zip(qs,values,strict=True):
            verify(q,row,mode)
        return [ns,source_ns,len(qs)]
    warm={m:measure(m,sample[:GROUP]) for m in MODES}
    trace=[]
    for p in range(0,len(sample),GROUP):
        g=p//GROUP
        order=tuple(MODES[(g+i)%len(MODES)] for i in range(len(MODES)))
        for rep in range(REPEATS):
            trace.append([g,rep,{m:measure(m,sample[p:p+GROUP]) for m in (order if rep==0 else order[::-1])}])
    assert len(sample)==40 and fractions==21
    assert check_index()
    save('binding.json',dict(pins=PIN,stock_index=indexpins,stock_index_sha256=b['index_sha256'],design='Live stock BM25S tokenization, complete candidate scoring and official eligibility for 200 exposed English MLDR DEV queries. Exact descending lexical ID ties. Compare stock NativeRanker full sort, one partition with exact boundary ties and sort only retained top1000, and the same exact membership with only first/tenth/final score anchors. Check lexical FP32 bits and order/membership against the sealed ranking; with the three fixed archived dense rows validate score-fused exact top10. Timing uses every fifth lexical query ID, 40 unique queries, groups of five, two cyclic/reversed repeats and separated warm group.',
                 scope='One host, memory-mapped already-built original BM25S index. Match output forms by adapting stock IDs to positions. Timed live lexical tokenization, score, mask and selection; fused order verification, original index build, live dense encoder, and client serving outside timing. The unordered contract does not supply native source ranks for RRF or protected-depth guarantees.'))
    save('trace.json',dict(groups=trace,warm=warm,boundaries=tape))
    ru=resource.getrusage(resource.RUSAGE_SELF)
    save('result.json',dict(source_sha256=digest('/code/design.py'),binding_sha256=digest('binding.json'),trace_sha256=digest('trace.json'),
                            queries=N,timed_queries=len(sample),fusion_orders=N*len(PROFILES),fraction_orders=fractions,fixtures=checks,
                            threshold_ties=sum(n>K-a for n,a,_ in tape),stock_index_bytes=sum((BM/f).stat().st_size for f in indexpins),
                            authenticated_input_bytes=sum((P/n).stat().st_size for n in PIN)+sum((BM/n).stat().st_size for n in indexpins)+extra,
                            elapsed_s=time.monotonic()-start,user_s=ru.ru_utime,sys_s=ru.ru_stime,peak_rss_kib=ru.ru_maxrss))
    print(f'{N} live native lexical rows; {N*len(PROFILES)} exact fused top tens; {fractions} independent Fraction orders, {checks} selector checks.')


if __name__=='__main__':
    main()
