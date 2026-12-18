"""Synthetic repeated families, reproducible sampling and frozen raw inputs."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import torch

assay = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/catalog_assignment.py'))


def metadata(n):
    fields = {}
    for key, names in [('train', ['train-0']), ('dev', [f'dev-{i}' for i in range(n)])]:
        fields[key + '_id'] = np.array(names)
        fields[key + '_group'] = np.array(['g-' + i for i in names])
        fields[key + '_text_sha256'] = np.array([sha256(i.encode()).hexdigest() for i in names])
    return fields


class CatalogTest(unittest.TestCase):
    def test_duplicates_exclude_every_member_before_length_filtering(self):
        data = metadata(11)
        data['dev_group'][2] = data['dev_group'][0]  # 0 too short, still excludes 2
        data['dev_text_sha256'][3] = data['dev_text_sha256'][1]
        data['train_id'][0] = data['dev_id'][4]
        data['train_group'][0] = data['dev_group'][5]
        data['train_text_sha256'][0] = data['dev_text_sha256'][6]
        lengths = np.array([1, 16, 16, 64, 15, 2, 70, 15, 16, 63, 64])
        chosen, screen = assay['sample'](data, lengths)
        self.assertEqual(screen['excluded'], 7)
        self.assertEqual(screen['nonexclusive'], dict(too_short=1, train_id=1, train_group=1,
                         train_text_sha256=1, repeated_group=2, repeated_text_sha256=2))
        self.assertEqual({k: v.tolist() for k, v in chosen.items()},
                         {'short': [7], 'medium': [8, 9], 'long': [10]})
        lengths[10] = 63
        with self.assertRaisesRegex(ValueError, 'stratum'):
            assay['sample'](data, lengths)

    def test_hash_priority_not_row_or_lexical_prefix(self):
        data = metadata(405)
        lengths = np.array([2] * 403 + [16, 64])
        wanted = sorted(sorted(data['dev_id'][:403], key=lambda s: sha256(b'20261217:' + s.encode()).hexdigest())[:384])
        for order in (np.arange(405), np.arange(404, -1, -1)):
            axes = {k: v[order] if k.startswith('dev_') else v for k, v in data.items()}
            chosen, screen = assay['sample'](axes, lengths[order])
            self.assertEqual(axes['dev_id'][chosen['short']].tolist(), wanted)
            self.assertEqual(screen['eligible']['short'], 403)

    def test_raw_input_replay_pairs_both_widths_and_no_information_in_singletons(self):
        dim = 8
        arch = dict(hidden=16, layers=1, heads=2, intermediate=24, block='modern', position='rope', local_window=None)
        api = assay['inputs']
        with tempfile.TemporaryDirectory() as work, torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(71)
            d = Path(work)
            spec = dict(dimension=dim, architecture=arch, decoder_hidden=16)
            (d / 'model.json').write_text(json.dumps(spec))
            for k, mode, objective in [('end', 'end', 'root'), ('residual', 'residual', 'root'),
                                       ('positions', 'end', 'positions'), ('last', None, None)]:
                model = (api.LastVisibleDecoder(dim, 16, 16) if mode is None else
                         api.MaskedChunkModel(dim, arch, readout=mode, objective=objective, decoder_hidden=16))
                np.savez(d / f'{k}.npz', **{n: v.numpy() for n, v in model.state_dict().items()})
            x = np.random.default_rng(705).normal(size=(82, dim)).astype('f4')
            np.save(d / 'leaves.npy', x)
            np.savez(d / 'catalog.npz', **metadata(3), counts=np.arange(1, 83), offsets=np.array([0, 2, 18, 82]))
            result = assay['evaluate'](d, draws=15)
            self.assertEqual(result['screen']['sampled'], dict(short=1, medium=1, long=1))
            self.assertEqual(result['exposure']['short']['single_target_windows'], 4)
            for values in result['statistics']['short']['conditions'].values():
                self.assertEqual(values['U'], values['L'])
                self.assertEqual(values['G'], 0.)
            self.assertEqual(result['exposure']['long16']['hidden_targets'], 20)
            self.assertEqual(result['exposure']['long64']['hidden_targets'], 80)
            for key, value in result['statistics']['long64_minus_long16']['contrasts'].items():
                expected = (result['statistics']['long64']['contrasts'][key]['mean']
                            - result['statistics']['long16']['contrasts'][key]['mean'])
                self.assertAlmostEqual(value['mean'], expected)
            self.assertNotIn('dev-0', json.dumps(result, allow_nan=False))
            np.savez(d / 'catalog.npz', **metadata(3), counts=np.arange(1, 83), offsets=np.array([0, 2, 18, 81]))
            with self.assertRaisesRegex(ValueError, 'offsets'):
                assay['evaluate'](d, draws=15)


if __name__ == '__main__':
    unittest.main()
