"""Pinned QASPER preparation. Only paper content enters document embeddings."""
import argparse
import io
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import requests
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from onevector.artifacts import ROOT, digest, identity, save_json, event, source_identity, validated_freeze
from onevector.encoder import Encoder, MODEL, REVISION

URLS = {
 'train_dev': 'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz',
 'test': 'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz'}
FILES = {'train':'qasper-train-v0.3.json', 'dev':'qasper-dev-v0.3.json', 'test':'qasper-test-v0.3.json'}


def normalize(text):
    return ' '.join(re.findall(r'\w+', text.lower()))


def paper_text(paper):
    fields = [paper['title'], paper['abstract']]
    for section in paper['full_text']:
        fields.extend([section.get('section_name') or '', *section['paragraphs']])
    return '\n\n'.join(x for x in fields if x)


def download():
    raw = ROOT/'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in URLS.items():
        path = raw/f'{name}.tgz'
        if not path.exists():
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            with path.open('xb') as f:
                f.write(response.content)
        records.append({'url':url, 'sha256':digest(path), 'bytes':path.stat().st_size})
        with tarfile.open(path) as archive:
            for split, filename in FILES.items():
                matching = [m for m in archive.getmembers() if Path(m.name).name == filename]
                if matching and not (raw/filename).exists():
                    with (raw/filename).open('xb') as f:
                        f.write(archive.extractfile(matching[0]).read())
    save_json(ROOT/'data/downloads.json', {'dataset':'QASPER', 'version':'0.3', 'license':'CC-BY-4.0', 'artifacts':records})


def prepare():
    download()
    enc = Encoder(device='cpu')
    # All preprocessing happens before performance access, including test eligibility only.
    rows = []
    for split, filename in FILES.items():
        papers = json.loads((ROOT/'data/raw'/filename).read_text())
        for pid, paper in sorted(papers.items()):
            text = paper_text(paper)
            ids = enc.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']
            rows.append({'id':pid, 'split':split, 'text':text, 'token_ids':ids,
                         'title_key':normalize(paper['title']), 'content_hash':identity(normalize(text)),
                         'queries':[{'id':q['question_id'], 'text':q['question']} for q in paper['qas']],
                         'evidence':[a['answer'].get('evidence',[]) for q in paper['qas'] for a in q['answers']]})
    # Conservative lexical near-duplicate screen; explicit limits, not proof of universal independence.
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1,2), min_df=2, dtype=np.float32)
    features = tfidf.fit_transform([r['text'] for r in rows])
    similarity = (features @ features.T).toarray()
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = []
    for i in range(len(rows)):
        for j in range(i):
            reasons = []
            if rows[i]['content_hash'] == rows[j]['content_hash']: reasons.append('exact_content')
            if rows[i]['title_key'] == rows[j]['title_key']: reasons.append('normalized_title')
            if similarity[i,j] >= .90: reasons.append('tfidf_word_1_2_cosine_ge_0.90')
            if reasons:
                parent[find(i)] = find(j)
                pairs.append({'a':rows[j]['id'], 'b':rows[i]['id'], 'reasons':reasons,
                              'cosine':float(similarity[i,j]), 'cross_split':rows[i]['split']!=rows[j]['split']})
    priority = {'train':0, 'dev':1, 'test':2}
    groups = {}
    for i,r in enumerate(rows): groups.setdefault(find(i),[]).append(i)
    excluded = {}
    for members in groups.values():
        first = min(members, key=lambda i:(priority[rows[i]['split']], rows[i]['id']))
        for i in members:
            rows[i]['group'] = rows[first]['id']
            if i != first: excluded[i] = 'duplicate_content_family'
    manifests = []
    cache_dir = ROOT/'data/cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    for i,r in enumerate(rows):
        n = len(r['token_ids'])
        reason = excluded.get(i)
        if n < 1024: reason = reason or 'fewer_than_1024_tokens'
        if n > 65536: reason = reason or 'more_than_65536_tokens'
        if not r['queries']: reason = reason or 'no_questions'
        manifests.append({k:r[k] for k in ['id','split','group','content_hash']} |
                         {'token_count':n, 'leaf_count':(n+509)//510, 'eligible':reason is None, 'reason':reason})
        r['eligible'] = reason is None
    # Source texts/queries remain local; no annotator identities retained in processed records.
    torch.save(rows, cache_dir/'prepared.pt')
    save_json(ROOT/'data/documents.json', manifests)
    save_json(ROOT/'data/overlap.json', {'method':'normalized content SHA256, normalized title, full-text word unigram/bigram TFIDF cosine >=0.90; transitive groups; earliest upstream split wins; one representative per family',
                'pairs':pairs, 'known_limitations':['Lexical screening can miss paraphrases and shared sources', 'Upstream encoder training contamination unknown', 'No cross-corpus independence claim'],
                'counts':{s:sum(r['split']==s and r['eligible'] for r in rows) for s in FILES}})
    event('data_prepared', snapshot=digest(ROOT/'data/downloads.json'), documents=digest(ROOT/'data/documents.json'),
          eligible={s:sum(r['split']==s and r['eligible'] for r in rows) for s in FILES})
    print('Prepared', len(rows), 'papers; eligible', {s:sum(r['split']==s and r['eligible'] for r in rows) for s in FILES}, flush=True)


def encode(split, interfaces=False):
    if split == 'test':
        frozen=validated_freeze()
        interfaces=frozen['test_interfaces']
    validation = json.loads((ROOT/'reports/encoder_validation.json').read_text())
    if validation['status'] != 'passed': raise RuntimeError('Encoder not validated')
    rows = torch.load(ROOT/'data/cache/prepared.pt', weights_only=False)
    rows = [r for r in rows if r['eligible'] and r['split']==split]
    path = ROOT/f'data/cache/{split}.pt'
    if path.exists(): raise FileExistsError(f'Cache immutable: {path}')
    enc = Encoder()
    start = time.perf_counter()
    out = []
    torch.cuda.reset_peak_memory_stats()
    for index,r in enumerate(rows):
        ids = r['token_ids']
        segments = [ids[j:j+510] for j in range(0,len(ids),510)]
        leaves = torch.cat([enc.token_vectors(segments[j:j+16]) for j in range(0,len(segments),16)])
        # Alignment target shares exactly the leaves it covers; never a target for unseen full text.
        target_count = min(len(segments),16)
        target_ids = [t for segment in segments[:target_count] for t in segment]
        direct = enc.token_vectors([target_ids])[0]
        prefix = enc.token_vectors([ids[:8190]])[0]
        query_ids = [enc.tokenizer(q['text'],add_special_tokens=False)['input_ids'] for q in r['queries']]
        if any(len(q)>8190 or not q for q in query_ids): raise ValueError('Ineligible query length')
        query_vectors = torch.cat([enc.token_vectors(query_ids[j:j+16]) for j in range(0,len(query_ids),16)])
        item = {'id':r['id'], 'group':r['group'], 'split':split, 'token_count':len(ids),
                'leaves':leaves, 'counts':torch.tensor([len(s) for s in segments],dtype=torch.float32),
                'target':direct, 'target_leaf_count':target_count, 'native_prefix':prefix,
                'queries':query_vectors, 'query_ids':[q['id'] for q in r['queries']]}
        if interfaces:
            for name,special in [('native_mean',True),('legacy_mean',False)]:
                item[name] = torch.cat([enc.token_vectors(segments[j:j+16],pooling='mean',special=special)
                                        for j in range(0,len(segments),16)])
            item['native_mean_queries'] = torch.cat([enc.token_vectors(query_ids[j:j+16],pooling='mean',special=True) for j in range(0,len(query_ids),16)])
            item['legacy_mean_queries'] = torch.cat([enc.token_vectors(query_ids[j:j+16],pooling='mean',special=False) for j in range(0,len(query_ids),16)])
        out.append(item)
        if (index+1)%25==0: print(split, index+1, '/',len(rows), 'seconds',round(time.perf_counter()-start,1),flush=True)
    torch.cuda.synchronize()
    torch.save(out,path)
    spec = {'dataset_downloads_sha256':digest(ROOT/'data/downloads.json'), 'documents_sha256':digest(ROOT/'data/documents.json'),
            'split':split, 'document_ids':[r['id'] for r in rows], 'model':MODEL, 'model_revision':REVISION,
            'encoder_checkpoint':REVISION, 'frozen':True, 'segmentation':'510 ordinary tokens, native CLS/SEP',
            'normalization':'L2', 'dtype':'float32', 'pooling':'native CLS', 'interface_controls':interfaces,
            'padding_side':'right', 'source_hashes':source_identity()}
    result = {'spec':spec,'identity':identity(spec),'tensor_sha256':digest(path), 'documents':len(out),
              'queries':sum(len(r['queries']) for r in out),'leaves':sum(len(r['leaves']) for r in out),
              'encoder_seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
    save_json(ROOT/f'data/{split}_cache.json',result,exclusive=True)
    event('cache_completed', split=split, manifest_sha256=digest(ROOT/f'data/{split}_cache.json'), **{k:v for k,v in result.items() if k!='spec'})
    print(result,flush=True)


def main():
    torch.set_num_threads(8)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','encode'])
    parser.add_argument('--split',choices=list(FILES),default='train')
    parser.add_argument('--interfaces',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare': prepare()
    else: encode(args.split,args.interfaces)


if __name__=='__main__': main()
