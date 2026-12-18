"""Document-weighted summaries of the window costs from target_assignment.py.

L is actual loss, U is expected loss under uniform within-mask reassignment,
and G = U - L. E, R, P and M denote end, residual, positions and visible_mean.
The simultaneous band is conditional on the fixed predictors, spans and masks;
it does not quantify variation over training seeds or finite-population sampling.
"""

import numpy as np

COHORTS = ('short', 'medium', 'long16', 'long64')
CONDITIONS = ('end', 'residual', 'positions', 'trained_last', 'visible_mean', 'nearest')
CONTRASTS = ('L_E-L_P', 'U_E-U_P', 'G_P-G_E', 'G_E', 'G_P', 'L_E-L_M', 'L_P-L_M', 'L_R-L_E')
REPEATS = 4
SEED = 20261217
# Both FP32 directions may exceed unit norm by 5e-6 in assignment_costs.
_COST_TOL = (1 + 5e-6) ** 2 - 1


def _documents(costs):
    if (not isinstance(costs, np.ndarray) or costs.dtype != np.float64 or not costs.size
            or costs.shape[1:] != (REPEATS, len(CONDITIONS), 2) or not np.isfinite(costs).all()
            or costs.min() < -_COST_TOL or costs.max() > 2 + _COST_TOL):
        raise ValueError('expected finite FP64 [documents, 4, 6, 2] costs in [0, 2]')
    mean = costs[:, :, CONDITIONS.index('visible_mean')]
    if not np.array_equal(mean[..., 0], mean[..., 1]):
        raise ValueError('visible_mean must have zero assignment gain in every window')

    loss, uniform = costs.mean(axis=1).T
    gain = (costs[..., 1] - costs[..., 0]).mean(axis=1).T
    conditions = {name: {'L': float(loss[i].mean()), 'U': float(uniform[i].mean()), 'G': float(gain[i].mean())}
                  for i, name in enumerate(CONDITIONS)}
    end, residual, positions, _, visible, _ = loss
    contrasts = np.column_stack((end - positions, uniform[0] - uniform[2], gain[2] - gain[0],
                                 gain[0], gain[2], end - visible, positions - visible, residual - end))
    return conditions, contrasts


def _halfwidth(groups, draws):
    rng = np.random.Generator(np.random.PCG64(SEED))
    maxima = np.zeros(draws)
    for group in groups:
        n = len(group[0][0])
        # Finish each stratum before advancing the stream. All three long
        # matrices use the same indices; gather only one matrix at a time.
        for start in range(0, draws, 128):
            block = maxima[start:start + 128]
            indices = rng.integers(0, n, size=(len(block), n))
            for values, mean in group:
                delta = values[indices].mean(axis=1) - mean
                np.maximum(block, np.abs(delta).max(axis=1), out=block)
    return float(np.quantile(maxima, .95, method='linear', overwrite_input=True))


def _summary(values, means, halfwidth):
    contrasts = {}
    for name, column, mean in zip(CONTRASTS, values.T, means.tolist(), strict=True):
        contrasts[name] = {'mean': mean, 'simultaneous_ci95': [mean - halfwidth, mean + halfwidth],
                           'positive_equal_negative': [int((column > 0).sum()), int((column == 0).sum()),
                                                       int((column < 0).sum())]}
    return {'documents': len(values), 'contrasts': contrasts}


def summarize(costs, *, draws=50_000):
    """Use FP64 [documents, windows, conditions, (L, U)] arrays keyed by COHORTS.

    Rows of long16 and long64 must refer to the same documents in the same
    order. Only their counts can be checked here; no identifiers are required.
    """
    if not isinstance(costs, dict) or costs.keys() != set(COHORTS):
        raise ValueError('expected exactly short, medium, long16 and long64')
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError('expected a positive integer number of bootstrap draws')
    draws = int(draws)
    conditions, matrices = zip(*(_documents(costs[name]) for name in COHORTS), strict=True)
    long16, long64 = matrices[2:]
    if len(long16) != len(long64):
        raise ValueError('expected matching long documents')
    paired = [(x, x.mean(axis=0)) for x in (*matrices, long64 - long16)]
    halfwidth = _halfwidth((paired[:1], paired[1:2], paired[2:]), draws)
    result = {'schema': 'masked_assignment/1', 'seed': SEED, 'bootstrap_draws': draws,
              'windows_per_document': REPEATS, 'contrast_order': list(CONTRASTS),
              'simultaneous_halfwidth95': halfwidth, 'long64_minus_long16': _summary(*paired[-1], halfwidth)}
    for name, means, pair in zip(COHORTS, conditions, paired[:4], strict=True):
        result[name] = {'conditions': means, **_summary(*pair, halfwidth)}
    return result
