"""Phase2 native encoder interfaces and atomic, source-bound leaf-cache shards.

Only record['text'] reaches the encoder. Training callers use forward() with
current weights; detached caches are explicitly for frozen-feature experiments.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

BASE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    model_id: str
    revision: str
    pooling: str
    max_total: int
    document_prefix: str = ''
    query_prefix: str = ''
    leaf_total: int = 512


SPECS = {
    'gte': EncoderSpec('gte', 'Alibaba-NLP/gte-modernbert-base',
                       'e7f32e3c00f91d699e8c43b53106206bcc72bb22', 'cls', 8192),
    'e5': EncoderSpec('e5', 'intfloat/e5-base-v2',
                      'f52bf8ec8c7124536f0efb74aca902b2995e5bcd', 'mean', 512,
                      'passage: ', 'query: '),
}


class NativeEncoder(nn.Module):
    def __init__(self, name='gte', device='cuda', precision='bf16', trainable=False):
        super().__init__()
        self.spec = SPECS[name]
        self.precision = precision
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.model_id, revision=self.spec.revision)
        self.tokenizer.padding_side = 'right'
        kwargs = {'attn_implementation': 'sdpa'}
        if name == 'gte':
            kwargs['reference_compile'] = False
        self.model = AutoModel.from_pretrained(self.spec.model_id, revision=self.spec.revision, **kwargs).to(device)
        self.model.requires_grad_(trainable)
        self.model.eval()
        self.dimension = self.model.config.hidden_size
        self.prefix_ids = {role: self.tokenizer(prefix, add_special_tokens=False)['input_ids']
                           for role, prefix in [('document', self.spec.document_prefix), ('query', self.spec.query_prefix)]}
        for role, prefix in [('document', self.spec.document_prefix), ('query', self.spec.query_prefix)]:
            probe = 'Native token interface validation.'
            native = self.tokenizer(prefix + probe, add_special_tokens=True)['input_ids']
            content = self.tokenizer(probe, add_special_tokens=False)['input_ids']
            expected = [self.tokenizer.cls_token_id, *self.prefix_ids[role], *content, self.tokenizer.sep_token_id]
            if native != expected:
                raise ValueError(f'Unvalidated special-token/prefix template: {name}/{role}')
        self.leaf_content = self.spec.leaf_total - 2 - len(self.prefix_ids['document'])
        if self.leaf_content < 1:
            raise ValueError('No document content budget')

    @property
    def device(self):
        return next(self.model.parameters()).device

    def content_ids(self, text):
        return self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)['input_ids']

    def sequences(self, ids, role, query_length_policy='full_native_blocks'):
        """Preserve all document text and apply an explicit query information policy."""
        if role not in {'document', 'query'}:
            raise ValueError('Unknown native encoding role')
        if query_length_policy not in {'full_native_blocks', 'truncate_to_native_budget', 'error_on_long'}:
            raise ValueError('Unknown query length policy')
        budget = self.leaf_content if role == 'document' else self.spec.max_total - 2 - len(self.prefix_ids['query'])
        if role == 'query' and query_length_policy != 'full_native_blocks':
            if query_length_policy == 'error_on_long' and len(ids) > budget:
                raise ValueError(f'Query exceeds its explicit native content budget: {len(ids)} > {budget}')
            return [ids[:budget]]
        return [ids[start:start + budget] for start in range(0, len(ids), budget)]

    def batch(self, sequences, role='document'):
        items = []
        for ids in sequences:
            full = [self.tokenizer.cls_token_id, *self.prefix_ids[role], *ids, self.tokenizer.sep_token_id]
            if len(full) > self.spec.max_total:
                raise ValueError('Native context exceeded; no silent truncation')
            items.append({'input_ids': full, 'attention_mask': [1] * len(full)})
        return self.tokenizer.pad(items, padding=True, return_tensors='pt').to(self.device)

    def forward(self, sequences, role='document'):
        """Differentiable current-weight encoding; caller controls grad/inference mode."""
        batch = self.batch(sequences, role)
        context = torch.autocast('cuda', dtype=torch.bfloat16) if self.precision == 'bf16' and self.device.type == 'cuda' else nullcontext()
        with context:
            hidden = self.model(**batch).last_hidden_state
        hidden = hidden.float()
        if self.spec.pooling == 'cls':
            value = hidden[:, 0]
        else:
            mask = batch['attention_mask'].unsqueeze(-1)
            value = (hidden * mask).sum(1) / mask.sum(1)
        value = F.normalize(value, dim=-1)
        if not torch.isfinite(value).all():
            raise FloatingPointError('Nonfinite native embedding')
        return value

    @torch.inference_mode()
    def frozen_vectors(self, sequences, role='document', batch_size=32):
        return torch.cat([self(sequences[start:start + batch_size], role).cpu()
                          for start in range(0, len(sequences), batch_size)])


def encode_shard(encoder, rows, role, batch_size, query_length_policy='full_native_blocks'):
    sequences, metadata = [], []
    for row in rows:
        if not row.get('eligible', True):
            raise ValueError('Excluded record reached encoding')
        ids = encoder.content_ids(row['text'])
        if not ids:
            raise ValueError(f'Empty tokenized text: {row["id"]}')
        start = len(sequences)
        leaves = encoder.sequences(ids, role, query_length_policy)
        sequences.extend(leaves)
        metadata.append({'id': row['id'], 'group': row.get('group', row['id']),
                         'source': row.get('source'), 'split': row.get('split'),
                         'text_sha256': hashlib.sha256(row['text'].encode()).hexdigest(),
                         'tokens': len(ids), 'encoded_tokens': sum(map(len, leaves)),
                         'truncated_tokens': len(ids) - sum(map(len, leaves)),
                         'offset': start, 'leaves': len(leaves), 'counts': list(map(len, leaves))})
    # Sort only the execution order for less padding; restore exact document/leaf order.
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]), reverse=True)
    encoded = encoder.frozen_vectors([sequences[i] for i in order], role, batch_size)
    vectors = torch.empty_like(encoded)
    vectors[torch.tensor(order)] = encoded
    return {'records': metadata, 'vectors': vectors}


def cache_file(input_path, output, name='gte', role='document', precision='bf16', batch_size=32,
               shard_documents=32, limit=0, stop_after_shards=0, query_length_policy='full_native_blocks'):
    input_path, output = Path(input_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    identity = {'schema': 2, 'input_sha256': digest(input_path), 'encoder': asdict(SPECS[name]),
                'role': role, 'precision': precision, 'batch_size': batch_size,
                'shard_documents': shard_documents, 'limit': limit, 'code_sha256': digest(Path(__file__)),
                'query_length_policy': query_length_policy,
                'query_block_aggregation': 'normalize_content_count_weighted_sum_of_unit_native_blocks',
                'document_length_policy': 'all_tokens_independent_nonoverlapping_native_leaves'}
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'identity': identity, 'shards': [], 'segments': []}
    if manifest['identity'] != identity:
        raise ValueError('Cache resume identity differs; use a new namespace')
    for shard in manifest['shards']:
        if digest(output / shard['file']) != shard['sha256']:
            raise ValueError('Completed shard integrity mismatch')
    start = time.perf_counter()
    encoder = NativeEncoder(name, precision=precision)
    manifest['dimension'] = encoder.dimension
    manifest['leaf_content_tokens'] = encoder.leaf_content
    manifest['model_commit'] = encoder.model.config._commit_hash
    manifest['torch_version'] = torch.__version__
    if encoder.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    completed = sum(shard['records'] for shard in manifest['shards'])
    current, observed, added = [], 0, 0

    def flush():
        nonlocal added
        shard_start = time.perf_counter()
        value = encode_shard(encoder, current, role, batch_size, query_length_policy)
        value['identity'] = identity
        filename = f'{len(manifest["shards"]):06d}.pt'
        temporary = output / (filename + '.tmp')
        torch.save(value, temporary)
        temporary.replace(output / filename)
        entry = {'file': filename, 'sha256': digest(output / filename), 'records': len(current),
                 'vectors': len(value['vectors']), 'source_tokens': sum(r['tokens'] for r in value['records']),
                 'encoded_tokens': sum(r['encoded_tokens'] for r in value['records']),
                 'seconds': time.perf_counter() - shard_start}
        manifest['shards'].append(entry)
        save_json(manifest_path, manifest)
        print(json.dumps(entry), flush=True)
        current.clear()
        added += 1

    with input_path.open() as handle:
        for line in handle:
            if limit and observed >= limit:
                break
            observed += 1
            if observed <= completed:
                continue
            current.append(json.loads(line))
            if len(current) == shard_documents:
                flush()
                if stop_after_shards and added >= stop_after_shards:
                    break
        if current:
            flush()
    manifest['complete'] = not (stop_after_shards and added >= stop_after_shards)
    manifest['segments'].append({'seconds': time.perf_counter() - start, 'new_shards': added,
                                 'peak_gpu_bytes': torch.cuda.max_memory_allocated() if encoder.device.type == 'cuda' else None})
    save_json(manifest_path, manifest)
    print(json.dumps({'output': str(output), 'complete': manifest['complete'], 'shards': len(manifest['shards']),
                      'segment': manifest['segments'][-1]}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--encoder', choices=SPECS, default='gte')
    parser.add_argument('--role', choices=['document', 'query'], default='document')
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='bf16')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--shard-documents', type=int, default=32)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--stop-after-shards', type=int, default=0)
    parser.add_argument('--query-length-policy', choices=['full_native_blocks', 'truncate_to_native_budget', 'error_on_long'],
                        default='full_native_blocks')
    args = parser.parse_args()
    torch.set_num_threads(8)
    cache_file(args.input, args.output, args.encoder, args.role, args.precision,
               args.batch_size, args.shard_documents, args.limit, args.stop_after_shards, args.query_length_policy)


if __name__ == '__main__':
    main()
