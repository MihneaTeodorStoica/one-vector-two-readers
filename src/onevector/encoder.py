"""Frozen encoder with explicit native and historical-interface controls."""
import argparse
import gc
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from onevector.artifacts import ROOT, environment, event, save_json

MODEL = 'Alibaba-NLP/gte-modernbert-base'
REVISION = 'e7f32e3c00f91d699e8c43b53106206bcc72bb22'


class Encoder:
    def __init__(self, device='cuda'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION,
                    attn_implementation='sdpa', reference_compile=False).to(device).eval()
        self.model.requires_grad_(False)
        self.tokenizer.padding_side = 'right'
        # Fast-tokenizer Python builder is a no-op for this revision. Its native
        # backend template is CLS + sequence + SEP; verify before using token IDs.
        probe = self.tokenizer('Beijing', add_special_tokens=False)['input_ids']
        native = self.tokenizer('Beijing', add_special_tokens=True)['input_ids']
        if native != [self.tokenizer.cls_token_id, *probe, self.tokenizer.sep_token_id]:
            raise ValueError('Native tokenizer template changed; adapter must be revalidated')

    @torch.inference_mode()
    def token_vectors(self, sequences, pooling='cls', special=True):
        if not sequences or any(not s for s in sequences):
            raise ValueError('Encoder requires nonempty token sequences')
        if pooling == 'cls' and not special:
            raise ValueError('CLS requires actual native special tokens')
        items = []
        for ids in sequences:
            if len(ids) + (2 if special else 0) > 8192:
                raise ValueError('No silent truncation beyond native context')
            full = [self.tokenizer.cls_token_id, *ids, self.tokenizer.sep_token_id] if special else list(ids)
            items.append({'input_ids': full, 'attention_mask': [1] * len(full)})
        batch = self.tokenizer.pad(items, padding=True, return_tensors='pt').to(self.device)
        hidden = self.model(**batch).last_hidden_state.float()
        if pooling == 'cls':
            if not torch.all(batch['input_ids'][:, 0] == self.tokenizer.cls_token_id):
                raise AssertionError('First token is not CLS')
            value = hidden[:, 0]
        elif pooling == 'mean':
            mask = batch['attention_mask'].unsqueeze(-1)
            value = (hidden * mask).sum(1) / mask.sum(1)
        else:
            raise ValueError(pooling)
        value = F.normalize(value, dim=-1)
        if not torch.isfinite(value).all():
            raise FloatingPointError('Nonfinite frozen encoder output')
        return value.cpu()

    def texts(self, texts, batch_size=8, pooling='cls', special=True, max_content=8190):
        ids = [self.tokenizer(t, add_special_tokens=False)['input_ids'] for t in texts]
        if any(len(x) > max_content for x in ids):
            raise ValueError('Explicitly shorten source text before encoding; no hidden truncation')
        return torch.cat([self.token_vectors(ids[i:i+batch_size], pooling, special)
                          for i in range(0, len(ids), batch_size)])


def validate():
    torch.set_num_threads(8)
    torch.manual_seed(0)
    start = time.perf_counter()
    enc = Encoder()
    texts = ['what is the capital of China?', 'how to implement quick sort in python?',
             'Beijing', 'sorting algorithms', 'Padding must not change this embedding.']
    ids = [enc.tokenizer(t, add_special_tokens=False)['input_ids'] for t in texts]
    actual = enc.texts(texts)
    singles = torch.cat([enc.token_vectors([x]) for x in ids])
    batching_error = (actual - singles).abs().max().item()
    from sentence_transformers import SentenceTransformer
    official = SentenceTransformer(MODEL, revision=REVISION, device='cuda',
                  model_kwargs={'attn_implementation': 'sdpa'},
                  config_kwargs={'reference_compile': False})
    official.eval()
    reference = torch.from_numpy(official.encode(texts, normalize_embeddings=True, batch_size=5))
    official_error = (actual - reference).abs().max().item()
    del official
    gc.collect()
    torch.cuda.empty_cache()
    # Actual model-card fixtures and full context, not a favorable arbitrary cap.
    scores = (actual[:1] @ actual[1:4].T * 100).tolist()[0]
    long_ids = (ids[1] * (8190 // len(ids[1]) + 1))[:8190]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    boundary = enc.token_vectors([long_ids])
    torch.cuda.synchronize()
    boundary_seconds = time.perf_counter() - t0
    result = {'status': 'passed' if batching_error < 2e-5 and official_error < 2e-5 else 'failed',
       'model': MODEL, 'revision': REVISION, 'dimension': actual.shape[-1], 'dtype': str(actual.dtype),
       'padding_side': enc.tokenizer.padding_side, 'cls_id': enc.tokenizer.cls_token_id,
       'sep_id': enc.tokenizer.sep_token_id, 'fixture_token_ids': ids,
       'batching_max_absolute_error': batching_error, 'official_st_max_absolute_error': official_error,
       'tolerance': 2e-5, 'model_card_scores_times_100': scores,
       'boundary_content_tokens': len(long_ids), 'boundary_total_tokens': len(long_ids)+2,
       'boundary_finite': bool(torch.isfinite(boundary).all()), 'boundary_norm': boundary.norm().item(),
       'boundary_seconds': boundary_seconds, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
       'elapsed_seconds': time.perf_counter()-start, 'environment': environment(),
       'policy': 'Native CLS/SEP; no instructions; right padding; FP32; no truncation; masked mean includes native specials when requested'}
    save_json(ROOT/'reports/encoder_validation.json', result)
    event('encoder_validation', **{k:v for k,v in result.items() if k!='environment'})
    print(result)
    if result['status'] != 'passed':
        raise AssertionError('Official adapter/batching comparison failed')


if __name__ == '__main__':
    validate()
