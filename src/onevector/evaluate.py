"""Natural source-paper retrieval; not official QASPER question answering."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from onevector.artifacts import ROOT, digest, save_json


def collate(rows, device='cuda', field='leaves', limit=None):
    values = [r[field][:limit] if limit else r[field] for r in rows]
    n = max(len(x) for x in values)
    dim = values[0].shape[-1]
    x = torch.zeros(len(rows),n,dim,device=device)
    counts = torch.zeros(len(rows),n,device=device)
    mask = torch.zeros(len(rows),n,dtype=torch.bool,device=device)
    for i,(r,v) in enumerate(zip(rows,values)):
        x[i,:len(v)] = v.to(device)
        counts[i,:len(v)] = r['counts'][:len(v)].to(device)
        mask[i,:len(v)] = True
    return x,counts,mask


@torch.inference_mode()
def document_vectors(model,rows,device='cuda',batch_size=32,field='leaves'):
    model.eval()
    return torch.cat([model(*collate(rows[i:i+batch_size],device,field)).cpu()
                      for i in range(0,len(rows),batch_size)])


def rankings(scores, rows, method):
    if scores.shape!=(sum(len(r['query_ids']) for r in rows),len(rows)) or not np.isfinite(scores).all():
        raise ValueError('Scores must be finite and match query/document population')
    if len({r['group'] for r in rows})!=len(rows):
        raise ValueError('Paper macro requires one eligible representative per content family')
    records=[]
    group_scores=[]
    offset=0
    for source,r in enumerate(rows):
        values=[]
        for qid in r['query_ids']:
            order=np.argsort(-scores[offset],kind='stable')
            rank=int(np.flatnonzero(order==source)[0])+1
            positive=scores[offset,source]
            rank_min=int((scores[offset]>positive).sum())+1
            rank_max=rank_min+int((scores[offset]==positive).sum())-1
            tied_ranks=np.arange(rank_min,rank_max+1,dtype=np.float64)
            ndcg=float(np.where(tied_ranks<=10,1/np.log2(tied_ranks+1),0).mean())
            rr=float((1/tied_ranks).mean())
            records.append({'query_id':qid,'document_id':r['id'],'group':r['group'],
                            'method':method,'rank':rank,'ndcg10':ndcg,'reciprocal_rank':rr,
                            'rank_min':rank_min,'rank_max':rank_max,'tie_size':rank_max-rank_min+1,
                            'top10':[rows[j]['id'] for j in order[:10]],
                            'token_count':r['token_count'],'leaf_count':len(r['leaves']),
                            'depth':math.ceil(math.log(max(1,len(r['leaves'])),4))})
            values.append(ndcg)
            offset+=1
        group_scores.append(float(np.mean(values)))
    return records, {'document_macro_ndcg10':float(np.mean(group_scores)),
                      'query_macro_ndcg10':float(np.mean([r['ndcg10'] for r in records])),
                      'query_mrr':float(np.mean([r['reciprocal_rank'] for r in records])),
                      'document_scores':dict(zip([r['id'] for r in rows],group_scores)),
                      'documents':len(rows),'queries':len(records),
                      'tie_policy':'Expected gain over exact positive-score tie block; top10 display uses canonical row order',
                      'positive_tied_query_fraction':float(np.mean([r['tie_size']>1 for r in records]))}


def vector_scores(vectors, rows, query_field='queries'):
    queries=torch.cat([r[query_field] for r in rows])
    return (queries @ vectors.T).numpy()


def evaluate_model(model,rows,device='cuda',field='leaves',query_field='queries'):
    vectors=document_vectors(model,rows,device=device,field=field)
    records,summary=rankings(vector_scores(vectors,rows,query_field),rows,'development')
    centered=vectors-vectors.mean(0,keepdim=True)
    singular=torch.linalg.svdvals(centered.double())
    probabilities=singular.square()/singular.square().sum().clamp_min(1e-30)
    summary['effective_rank']=float(torch.exp(-(probabilities*probabilities.clamp_min(1e-30).log()).sum()))
    summary['coordinate_variance_mean']=float(vectors.var(0).mean())
    summary['mean_pairwise_cosine']=float(((vectors.sum(0).square().sum()-len(vectors))/(len(vectors)*(len(vectors)-1))).item()) if len(vectors)>1 else 1.0
    return records,summary,vectors


def baseline_scores(rows, method):
    if method=='native_prefix':
        return vector_scores(torch.stack([r['native_prefix'] for r in rows]),rows)
    if method=='chunk_max':
        queries=torch.cat([r['queries'] for r in rows])
        return torch.stack([(queries @ r['leaves'].T).max(1).values for r in rows],1).numpy()
    if method=='lexical_tfidf':
        from sklearn.feature_extraction.text import TfidfVectorizer
        from onevector.data import paper_text
        raw=torch.load(ROOT/'data/cache/prepared.pt',weights_only=False)
        lookup={r['id']:r for r in raw}
        vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=100000,sublinear_tf=True)
        docs=vectorizer.fit_transform([lookup[r['id']]['text'] for r in rows])
        query_texts=[q['text'] for r in rows for q in lookup[r['id']]['queries']]
        return (vectorizer.transform(query_texts) @ docs.T).toarray()
    raise ValueError(method)


def write_evaluation(directory,method,rows,scores,vectors=None,metadata=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    if (ROOT/'configs/freeze.json').exists():
        metadata=(metadata or {})|{'protocol_freeze_sha256':digest(ROOT/'configs/freeze.json')}
    if (ROOT/'configs/evaluation-seal.json').exists():
        metadata=(metadata or {})|{'cache_seal_sha256':digest(ROOT/'configs/evaluation-seal.json')}
    records,summary=rankings(scores,rows,method)
    with (directory/'predictions.jsonl').open('x') as f:
        for r in records: f.write(json.dumps(r,sort_keys=True)+'\n')
    np.savez_compressed(directory/'scores.npz', scores=scores,document_ids=np.array([r['id'] for r in rows]),
                        query_ids=np.array([q for r in rows for q in r['query_ids']]))
    if vectors is not None: torch.save(vectors,directory/'vectors.pt')
    save_json(directory/'summary.json',summary | {'method':method,'metadata':metadata or {},
                'scores_sha256':digest(directory/'scores.npz')},exclusive=True)
    return summary


@torch.inference_mode()
def alignment_scores(model,rows):
    covered=[r|{'leaves':r['leaves'][:r['target_leaf_count']],
                'counts':r['counts'][:r['target_leaf_count']]} for r in rows]
    vectors=document_vectors(model,covered)
    return (vectors*torch.stack([r['target'] for r in rows])).sum(1).tolist()
