"""REIGN-style matched-feature / matched-supervision adaptation, not reproduction.

Architecture reference: the official REIGN source at ``OFFICIAL_REVISION``;
see ``ADAPTATION_METADATA`` for immutable source links and declared departures.
This module consumes shared, frozen native leaf features (GTE native CLS or E5
native mean), not the released Guidance Network's token-mean features. It loads
no encoder or checkpoint weights. The caller owns the matched native relevance
objective, negatives, optimizer, update budget, seeds and query-arm policy.

The installed transformers BERT encoder supplies the post-LN blocks and BERT
initialization. No token, position or special-chunk embeddings are constructed.
Every nonempty input, including a singleton, passes through the full composer.
Permutation invariance is an evaluation-mode property; training uses dropout.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Final, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder, BertPreTrainedModel


OFFICIAL_REVISION: Final[str] = 'af6730e56be0113ba6a6337307bd66933e1a4e1f'
ADAPTATION_METADATA: Final[Mapping[str, object]] = MappingProxyType({
    'name': 'REIGN-style matched-feature / matched-supervision adaptation',
    'official_revision': OFFICIAL_REVISION,
    'official_model_source': (
        f'https://github.com/devrimcavusoglu/reign/blob/{OFFICIAL_REVISION}/reign/modeling.py'
    ),
    'official_config_source': (
        f'https://github.com/devrimcavusoglu/reign/blob/{OFFICIAL_REVISION}/reign/configuration.py'
    ),
    'released_checkpoint_reproduction': False,
    'features': 'shared frozen native GTE CLS or E5 mean leaves; not released GN token mean',
    'supervision': 'caller-matched native binary relevance; not released GoodWiki three-way cosine',
    'initialization': 'from scratch: installed BERT normal std=0.02, zero biases, unit LayerNorm scales',
    'attention': 'installed transformers BertEncoder, eager bidirectional attention, post-LN GELU',
    'positions': 'none; no token embeddings or added summary/special chunks',
    'pooling': 'masked unweighted chunk mean -> Linear(hidden, hidden) -> tanh -> L2',
    'counts': 'accepted for the shared interface; never used as weights',
    'singleton_policy': 'full composer; no identity bypass',
    'normalization': 'low-precision roots promoted to float32; exact zero resultant remains zero',
    'parameter_formula': '2*d + d*h + h + L*(4*h*h + 2*h*i + 9*h + i) + h*h + h',
    'default_base_l3_parameters': 22_446_336,
    'actual_parameter_count_api': 'model.num_parameters()',
})


class ReignComposer(BertPreTrainedModel):
    """Compose ``x[B,N,dim]`` into ``[B,hidden]`` independently of any query.

    ``mask[B,N]`` is boolean (True means a valid chunk). ``counts[B,N]`` only
    participates in shape validation: pooling is unweighted. Valid features must
    be finite but need not be unit vectors. Padding is sanitized before any
    feature operation and is excluded from attention keys and the final mean.
    Empty batches and rows without valid chunks are rejected. Exact zero pooler
    resultants retain the released ``F.normalize`` zero-to-zero behavior; all
    ordinary nondegenerate resultants are L2-normalized.

    Defaults are the declared base-l3 control. Input width ``d=dim`` and output
    width ``h=hidden`` may differ, as in official GN projections; no output
    projection back to ``dim`` is added. For ``L=layers`` and ``i=intermediate``
    the parameter count is::

        2*d + (d*h + h) + L*(4*h*h + 2*h*i + 9*h + i) + (h*h + h)

    This is 22,446,336 for d=h=768, L=3, i=3072, or 22,150,656 for d=384
    with the same base-l3 encoder. ``num_parameters()`` reports the actual model
    count, not the paper's rounded size. Construction is random and local; use
    ordinary ``state_dict`` checkpoints rather than released REIGN checkpoints.
    """

    def __init__(self, dim=768, hidden=768, layers=3, heads=12, intermediate=3072, dropout=.1):
        if min(dim, hidden, layers, heads, intermediate) < 1 or hidden % heads:
            raise ValueError('Positive widths/layers/heads and hidden divisible by heads are required')
        if not 0 <= dropout < 1:
            raise ValueError('Dropout must lie in [0, 1)')
        config = BertConfig(
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            intermediate_size=intermediate,
            hidden_act='gelu',
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            initializer_range=.02,
            layer_norm_eps=1e-12,
            position_embedding_type=None,
            is_decoder=False,
            add_cross_attention=False,
            use_cache=False,
            attn_implementation='eager',
            gn_projection_dim=dim,
            pooling_strategy='mean',
            use_special_tokens=False,
            official_revision=OFFICIAL_REVISION,
            adaptation_name=ADAPTATION_METADATA['name'],
        )
        super().__init__(config)
        self.dim = dim
        self.hidden = hidden
        self.input_norm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        # The released input projection is learned even when dim == hidden.
        self.input_projection = nn.Linear(dim, hidden)
        self.input_dropout = nn.Dropout(dropout)
        self.encoder = BertEncoder(config)
        self.pooler = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        # Reuse the installed BERT initializer for every Linear and LayerNorm,
        # including the input projection and the released Linear+tanh pooler.
        self.post_init()

    def forward(self, x: torch.Tensor, counts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError('Expected leaf features with shape [batch, chunks, dim]')
        if counts.shape != x.shape[:2] or mask.shape != x.shape[:2]:
            raise ValueError('Counts and mask must match the leaf batch/chunk axes')
        if not x.is_floating_point() or mask.dtype != torch.bool:
            raise TypeError('Leaf features must be floating point and mask must be boolean')
        if mask.device != x.device:
            raise ValueError('Features and mask must share a device')
        if not x.shape[0] or not x.shape[1]:
            raise ValueError('Empty leaf batches or chunk axes are not supported')
        valid_lengths = mask.sum(dim=1)
        if (valid_lengths == 0).any():
            raise ValueError('Every row must contain at least one valid chunk')

        padding = (~mask).unsqueeze(-1)
        clean = x.masked_fill(padding, 0.)
        if not torch.isfinite(clean).all():
            raise ValueError('Valid leaf features must be finite')
        states = self.input_dropout(self.input_projection(self.input_norm(clean)))
        # BertEncoder takes an ADDITIVE [B,1,1,N] key mask, not the boolean
        # [B,N] padding mask used by torch.nn.TransformerEncoder. Use BERT's
        # own helper and the actual projected dtype (including autocast).
        attention_mask = self.get_extended_attention_mask(mask, x.shape[:2], dtype=states.dtype)
        encoded = self.encoder(
            states,
            attention_mask=attention_mask,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=False,
        )[0]
        mean = encoded.masked_fill(padding, 0.).sum(dim=1) / valid_lengths.to(encoded.dtype).unsqueeze(-1)
        root = self.pooler(mean)
        # Float32 normalization also preserves zero->zero under mixed16, where
        # F.normalize's default epsilon would otherwise underflow in float16.
        if root.dtype in (torch.float16, torch.bfloat16):
            root = root.float()
        return F.normalize(root, p=2, dim=-1)
