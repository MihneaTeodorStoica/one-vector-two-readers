"""Phase2 exploratory relevance training; never writes Phase1 evidence."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import importlib
import platform
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from onevector.artifacts import ROOT, verified_cache, digest
from onevector.models import build_model
from onevector.evaluate import collate, document_vectors, rankings

STUDY = Path(__file__).resolve().parent


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_checkpoint(path, state):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


class Projection(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return F.normalize(x + self.net(x), dim=-1)


class Retriever(nn.Module):
    def __init__(self, kind, recursive, learned_space, dim=768, hidden=128):
        super().__init__()
        self.composer = build_model(kind, dim=dim, hidden=hidden, recursive=recursive)
        # Explicit stable pooled-residual initialization, not the Phase1 initialization.
        if kind == 'transformer':
            nn.init.zeros_(self.composer.output_projection.weight)
            nn.init.zeros_(self.composer.output_projection.bias)
        self.query = Projection(dim, hidden) if learned_space else nn.Identity()
        self.document = Projection(dim, hidden) if learned_space else nn.Identity()

    def forward(self, x, counts, mask):
        return self.document(self.composer(x, counts, mask))


def relevance_loss(queries, documents, positives, temperature):
    if queries.ndim != 2 or documents.ndim != 2 or positives.shape != (len(queries), len(documents)):
        raise ValueError('Candidate/positive axes differ')
    if not positives.any(1).all() or not (~positives).any(1).all():
        raise ValueError('Every query needs a positive and a genuine unmasked negative')
    logits = queries @ documents.T / temperature
    return (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~positives, -torch.inf), 1)).mean()


def input_identity():
    prepared = digest(ROOT/'data/cache/prepared.pt')
    frozen = json.loads((ROOT/'configs/freeze.json').read_text())
    if prepared != frozen['prepared_tensor_sha256']:
        raise ValueError('Prepared question text differs from preserved Phase1 origin')
    return {'train_manifest': digest(ROOT/'data/train_cache.json'),
            'dev_manifest': digest(ROOT/'data/dev_cache.json'), 'prepared_tensor': prepared,
            'implementation': digest(Path(__file__)),
            'consumed_implementations': {name: digest(Path(importlib.import_module(name).__file__))
                                       for name in ['onevector.artifacts', 'onevector.models', 'onevector.evaluate']},
            'label_policy': 'all known training positives sharing casefolded whitespace-normalized question text; cached query IDs must align',
            'runtime': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__}}


def validate_selection(out):
    selection = json.loads((out/'selection.json').read_text())
    for name, expected in selection['artifacts'].items():
        if digest(out/name) != expected:
            raise ValueError(f'Selection artifact changed: {name}')
    if digest(out/'resolved.json') != selection['resolved_sha256']:
        raise ValueError('Selected input identity changed')
    return digest(out/'selection.json')


def append_record(path, value):
    # Keep partial crash records as evidence, separated from subsequent JSON lines.
    if path.exists() and path.stat().st_size:
        with path.open('rb') as handle:
            handle.seek(-1, 2)
            partial = handle.read(1) != b'\n'
        if partial:
            with path.open('ab') as handle:
                handle.write(b'\n')
    with path.open('a') as handle:
        handle.write(json.dumps(value, allow_nan=False) + '\n')


def attempted_work(out):
    presentations = 0
    seconds = {}
    incomplete = 0
    with (out/'learning.jsonl').open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                incomplete += 1
                continue
            presentations += len(record['document_ids'])
            seconds[record['attempt_id']] = max(seconds.get(record['attempt_id'], 0), record['attempt_seconds'])
    return {'logged_attempted_paper_presentations': presentations,
            'logged_attempt_seconds_lower_bound': sum(seconds.values()), 'incomplete_log_records': incomplete}


@torch.inference_mode()
def evaluate(model, rows, device):
    model.eval()
    vectors = document_vectors(model, rows, device=device)
    queries = torch.cat([r['queries'] for r in rows])
    projected = torch.cat([model.query(chunk.to(device)).cpu() for chunk in queries.split(256)])
    scores = (projected @ vectors.T).numpy()
    _, summary = rankings(scores, rows, 'phase2_retrospective_development')
    return summary, scores, vectors, projected


def run(args):
    if args.steps < 1 or args.eval_every < 1 or args.batch_size < 2 or args.temperature <= 0:
        raise ValueError('Invalid training horizon, selection cadence, batch or temperature')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        raise ValueError('Stop endpoint must lie within the declared schedule')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = {k: v for k, v in vars(args).items() if k not in ('resume', 'stop_after')}
    out = STUDY / 'local/runs' / args.run_id
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not out.exists():
        raise FileNotFoundError(out)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    rows = verified_cache('train'); dev = verified_cache('dev')
    raw = torch.load(ROOT / 'data/cache/prepared.pt', weights_only=False)
    lookup = {r['id']: r for r in raw}
    # Known alternative sources for identical training question wording are positives.
    known = {}
    text_by_id = {}
    for row in rows:
        for query in lookup[row['id']]['queries']:
            text = ' '.join(query['text'].casefold().split())
            text_by_id[query['id']] = text
            known.setdefault(text, set()).add(row['id'])
    for row in rows:
        available = {q['id'] for q in lookup[row['id']]['queries']}
        if not set(row['query_ids']) <= available:
            raise ValueError('Prepared question IDs do not align with frozen vectors')
    model = Retriever(args.kind, args.recursive, args.learned_space, hidden=args.hidden).to(args.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters: raise ValueError('Use fixed pooling as an untrained baseline, not an empty optimizer')
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
    def schedule(step):
        if step < args.warmup: return max(1, step + 1) / max(1, args.warmup)
        fraction = (step - args.warmup) / max(1, args.steps - args.warmup)
        return .1 + .9 * (1 + np.cos(np.pi * min(1, fraction))) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    bindings = {'config': cfg, **input_identity(),
                'phase1_commit': 'eadfbef19812c04ba6dcf662de7f9d192f61a123',
                'scope': 'Exploratory QASPER source recovery; all previous outcomes observed, not new confirmation',
                'trainable_parameters': sum(p.numel() for p in parameters)}
    step0 = 0; best = -1.; elapsed = 0.; best_step = 0
    observed_docs=set(); observed_pairs=set()
    if args.resume:
        if json.loads((out/'resolved.json').read_text()) != bindings: raise ValueError('Resume identity changed')
        state = torch.load(out/'latest.pt', weights_only=False, map_location=args.device)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'].cpu()); rng.bit_generator.state = state['sampler']
        if args.device.startswith('cuda'): torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        step0=state['step']; best=state['best']; best_step=state['best_step']; elapsed=state['elapsed']
        observed_docs=set(state['observed_documents']); observed_pairs=set(state['observed_pairs'])
        end = args.stop_after if args.stop_after is not None else args.steps
        if end < step0:
            raise ValueError('Requested endpoint precedes restored optimizer update')
        if end == step0:
            return
    else:
        save(out/'resolved.json', bindings)
    started = time.perf_counter()
    attempt_id = uuid.uuid4().hex
    append_record(out/'attempts.jsonl', {'attempt_id': attempt_id, 'event': 'start',
                  'restored_step': step0, 'restored_checkpoint_sha256': digest(out/'latest.pt') if args.resume else None,
                  'started_unix_seconds': time.time(),
                  'canonical_history': 'Updates after restored_step in earlier attempts are rolled back; preserve their logged cost.'})
    def checkpoint(step):
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'step': step, 'best': best, 'best_step': best_step, 'elapsed': elapsed+time.perf_counter()-started,
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'sampler': rng.bit_generator.state,
                'observed_documents': sorted(observed_docs), 'observed_pairs': sorted(observed_pairs),
                'attempt_id': attempt_id, 'config': cfg}
    if not args.resume:
        save_checkpoint(out/'initial.pt', checkpoint(0))
        initial,_,_,_=evaluate(model,dev,args.device)
        save(out/'initial_development.json', initial)
    end = args.stop_after if args.stop_after is not None else args.steps
    for step in range(step0+1,end+1):
        model.train(); indices = rng.choice(len(rows), args.batch_size, replace=False)
        selected=[rows[i] for i in indices]
        query_positions=[int(rng.integers(len(r['query_ids']))) for r in selected]
        qids=[r['query_ids'][j] for r,j in zip(selected,query_positions)]
        query=torch.stack([r['queries'][j] for r,j in zip(selected,query_positions)]).to(args.device)
        positives=torch.tensor([[r['id'] in known[text_by_id[qid]] for r in selected] for qid in qids],device=args.device)
        optimizer.zero_grad(set_to_none=True)
        root=model(*collate(selected,args.device)); query=model.query(query)
        loss=relevance_loss(query,root,positives,args.temperature)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite relevance objective')
        loss.backward(); grad=float(nn.utils.clip_grad_norm_(parameters,args.clip,error_if_nonfinite=True))
        optimizer.step(); scheduler.step()
        observed_docs.update(r['id'] for r in selected); observed_pairs.update(qids)
        record={'step':step,'loss':float(loss.detach()),'gradient_norm':grad,'clipped':grad>args.clip,
                'effective_negatives':float((~positives).sum(1).float().mean()),'lr':scheduler.get_last_lr()[0],
                'document_ids': [r['id'] for r in selected], 'query_ids': qids,
                'attempt_id': attempt_id, 'attempt_seconds': time.perf_counter()-started,
                'elapsed':elapsed+time.perf_counter()-started,'canonical_paper_presentations':step*args.batch_size}
        if step==1 or step%args.eval_every==0 or step==args.steps:
            summary,scores,vectors,queries=evaluate(model,dev,args.device)
            record['development_ndcg10']=summary['document_macro_ndcg10']
            if record['development_ndcg10']>best:
                best=record['development_ndcg10'];best_step=step
                generation=out/f'selection_step_{step:08d}_{attempt_id}'
                generation.mkdir(exist_ok=False)
                save_checkpoint(generation/'checkpoint.pt', checkpoint(step))
                save(generation/'development.json',summary)
                np.savez_compressed(generation/'development.npz',scores=scores,document_vectors=vectors.numpy(),query_vectors=queries.numpy(),document_ids=[r['id'] for r in dev],query_ids=[qid for r in dev for qid in r['query_ids']])
                artifacts={str(path.relative_to(out)):digest(path) for path in generation.iterdir()}
                save(out/'selection.json', {'step':step, 'artifacts':artifacts, 'resolved_sha256':digest(out/'resolved.json')})
            save_checkpoint(out/'latest.pt', checkpoint(step))
            print(args.run_id,step,record['loss'],record['development_ndcg10'],record['elapsed'],flush=True)
        append_record(out/'learning.jsonl', record)
    save_checkpoint(out/('final.pt' if end==args.steps else 'latest.pt'), checkpoint(end))
    append_record(out/'attempts.jsonl', {'attempt_id':attempt_id, 'event':'end', 'step':end,
                  'seconds':time.perf_counter()-started, 'checkpoint_sha256':digest(out/('final.pt' if end==args.steps else 'latest.pt'))})
    result={'run_id':args.run_id,'status':'completed' if end==args.steps else 'interrupted_for_resume_fixture',
            'best_development':best,'selected_step':best_step,'step':end,'elapsed':elapsed+time.perf_counter()-started,
            'unique_documents':len(observed_docs),'unique_query_pairs':len(observed_pairs),
            'parameters':bindings['trainable_parameters'],'peak_gpu_bytes':torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None,
            'resolved_sha256':digest(out/'resolved.json'), 'selection_sha256':validate_selection(out), **attempted_work(out)}
    save(out/'result.json',result)
    append_record(STUDY/'events.jsonl',result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-id',required=True);p.add_argument('--kind',choices=['weighted','residual','attention','transformer'],default='attention')
    p.add_argument('--recursive',action='store_true');p.add_argument('--learned-space',action='store_true')
    p.add_argument('--seed',type=int,default=17);p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--temperature',type=float,default=.07)
    p.add_argument('--warmup',type=int,default=100);p.add_argument('--clip',type=float,default=1.)
    p.add_argument('--eval-every',type=int,default=200);p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true');p.add_argument('--stop-after',type=int)
    run(p.parse_args())


if __name__=='__main__':main()
