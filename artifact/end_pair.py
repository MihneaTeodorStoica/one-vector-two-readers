"""Reduced, train-only END comparison on supplied frozen vectors, not a paper run."""

from copy import deepcopy
from pathlib import Path
import sys

import torch

# Resolve the archived implementations even under python -I outside the checkout.
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT / 'studies' / 'phase2')]
try:
    from masked_chunk_model import MaskedChunkModel
    from onevector.evaluate import collate
    from retrieval import Projection, relevance_loss
finally:
    del sys.path[:2]


_ARCH = dict(hidden=32, layers=2, heads=4, intermediate=48, block='modern',
             position='rope', local_window=None)
_WIDTH = 32
_TEMPERATURE = 0.05
_ADAMW = dict(lr=0.0003, weight_decay=0.01)
_CLIP = 1.0


def _train(modules, steps, objective):
    parameters = [p for module in modules for p in module.parameters()]
    optimizer = torch.optim.AdamW(parameters, **_ADAMW)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        losses.append(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, _CLIP, error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if not all(torch.isfinite(p).all() for p in parameters):
        raise FloatingPointError('Nonfinite fitted parameters')
    return losses


def _masked_loss(model, batch, masked):
    output = model(*batch, masked)
    selection = output['reconstruction_mask']
    # The historical decoder emits unit directions and detached unit targets.
    cosine = (output['predictions'][selection] * output['targets'][selection]).sum(-1)
    return (1 - cosine).mean()


def _same_weights(left, right):
    return all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
               for a, b in zip(left.parameters(), right.parameters(), strict=True))


def _initialize_pair(batch, dim, seed, steps):
    torch.default_generator.manual_seed(seed)
    model = MaskedChunkModel(dim, _ARCH, readout='end', objective='root',
                             decoder_hidden=_WIDTH).float()
    fresh = deepcopy(model.composer)
    weights = batch[2].float()

    def objective():
        # Exactly one uniformly chosen real position; every row retains context.
        indices = torch.multinomial(weights, 1)
        masked = torch.zeros_like(batch[2]).scatter_(1, indices, True)
        return _masked_loss(model, batch, masked)

    losses = _train((model,), steps, objective)
    # Only the composer crosses this boundary, never decoder, mask or Adam moments.
    # Match the query-then-document draw order of MaskedRetriever.
    torch.default_generator.manual_seed((seed + 1) % (2 ** 32))
    query = Projection(dim, _WIDTH).float()
    document = Projection(dim, _WIDTH).float()
    models = {'fresh': (fresh, document, query),
              'masked': (model.composer, deepcopy(document), deepcopy(query))}
    checks = {
        'composer_changed_during_pretraining': not _same_weights(fresh, model.composer),
        'initial_document_heads_identical': _same_weights(document, models['masked'][1]),
        'initial_query_heads_identical': _same_weights(query, models['masked'][2]),
    }
    if not all(checks.values()):
        raise RuntimeError('Paired initialization checks failed')
    return models, losses, checks


@torch.autocast('cpu', enabled=False)
def fit_pair(rows, queries, targets, *, seed, pretrain_steps, retrieval_steps):
    """Fit fresh vs. masked END on TRAIN only; return final modules and exposure."""
    if pretrain_steps < 1 or retrieval_steps < 1:
        raise ValueError('Both training stages require positive update counts')
    multi = [row for row in rows if len(row['leaves']) > 1]
    if not multi:
        raise ValueError('Masked training needs a multi-leaf document')
    queries = queries.detach()
    with torch.no_grad():
        catalog = collate(rows, 'cpu')
        context = catalog if len(multi) == len(rows) else collate(multi, 'cpu')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        models, losses, checks = _initialize_pair(context, queries.shape[1], seed, pretrain_steps)
        positives = targets[:, None] == torch.arange(len(rows))
        retrieval = {}
        for name, modules in models.items():
            composer, document, query = modules

            def objective():
                return relevance_loss(query(queries), document(composer(*catalog)),
                                      positives, _TEMPERATURE)

            retrieval[name] = _train(modules, retrieval_steps, objective)
            for module in modules:
                module.eval()

    report = {
        'scope': 'Reduced CPU FP32 experiment on supplied training vectors; not paper results',
        'architecture': dict(_ARCH, dim=queries.shape[1], readout='end', objective='root',
                             decoder_hidden=_WIDTH, projection_hidden=_WIDTH),
        'optimizer': dict(_ADAMW, name='AdamW', max_grad_norm=_CLIP, reset_each_fit=True),
        'loss_timing': 'train means before each update; final weights used without selection',
        'pretraining': {
            'seed': seed, 'steps': pretrain_steps, 'documents_per_step': len(multi),
            'mask': 'one uniform real leaf per multi-leaf document per step',
            'masked_leaf_exposures': len(multi) * pretrain_steps,
            'visible_leaf_exposures': sum(len(row['leaves']) - 1 for row in multi) * pretrain_steps,
            'cosine_distance': losses, 'transfer': 'composer only',
        },
        'controls': checks,
        'retrieval': {
            'head_seed': (seed + 1) % (2 ** 32), 'temperature': _TEMPERATURE,
            'batch': 'all training queries against all training documents in input order',
            'steps_per_arm': retrieval_steps,
            'query_exposures_per_arm': len(queries) * retrieval_steps,
            'document_exposures_per_arm': len(rows) * retrieval_steps,
            'negative_pairs_per_arm': len(queries) * (len(rows) - 1) * retrieval_steps,
            'relevance_loss': retrieval,
        },
    }
    return models, report
