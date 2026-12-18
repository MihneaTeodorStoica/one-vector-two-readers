"""Constructed lists only: order, private publication, axes, censoring and joint replay."""

from copy import deepcopy
from fractions import Fraction
import json
from math import log2
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'rank_fusion.py'
api = runpy.run_path(str(SCRIPT))


def lines(path, values):
    path.write_text(''.join(json.dumps(row) + '\n' for row in values), encoding='utf-8')


def row(q, docs):
    # Deliberately increasing scores: source order, not score order, is authoritative.
    return dict(id=q, hits=[[doc, i] for i, doc in enumerate(docs)])


def query(q, gold):
    return dict(id=q, split='dev', positive_ids=[gold], source_document_id=None, excluded_ids=[])


class RankFusion(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.a, self.b, self.out = (self.path / name for name in ('a', 'b', 'out'))

    def cli(self, *args, ok=True):
        proc = subprocess.run([sys.executable, '-IB', SCRIPT, *args], cwd=self.path,
                              capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0 if ok else 2, proc.stderr)
        self.assertNotIn('private-', proc.stderr + proc.stdout)
        return proc.stdout

    def test_exact_tie_between_one_and_two_votes(self):
        # 1/70 = 1/105 + 1/210, not necessarily equal in binary64.
        left = [f'L{i}' for i in range(45)]
        right = [f'R{i}' for i in range(150)]
        left[9], left[44], right[149] = 'z', 'a', 'a'
        lines(self.a, [row('private-q', left), row('empty', []), row('single', ['z', 'x'])])
        lines(self.b, [row('private-q', right), row('empty', []), row('single', [])])
        self.assertEqual(json.loads(self.cli('fuse', self.a, self.b, self.out)), dict(queries=3, hits=196))
        first, empty, single = map(json.loads, self.out.read_text().splitlines())
        exact = {}
        for source in (left, right):
            for i, d in enumerate(source, 1):
                exact[d] = exact.get(d, 0) + Fraction(1, 60 + i)
        expected = sorted(exact, key=lambda d: (exact[d], d), reverse=True)
        self.assertLess(expected.index('z'), expected.index('a'))
        self.assertEqual(first, dict(id='private-q', hits=[[d, float(exact[d])] for d in expected]))
        self.assertEqual(empty, dict(id='empty', hits=[]))
        self.assertEqual(single['hits'], [['z', 1/61], ['x', 1/62]])
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)

    def test_disjoint_full_lists_preserve_the_tail_and_unicode_ties(self):
        lines(self.a, [row('q', [f'a{i}' for i in range(1000)])])
        lines(self.b, [row('q', [f'é{i}' for i in range(1000)])])
        self.assertEqual(api['fuse'](self.a, self.b, self.out), dict(queries=1, hits=2000))
        hits = json.loads(self.out.read_text())['hits']
        self.assertEqual(hits[:2], [['é0', 1/61], ['a0', 1/61]])
        self.assertEqual(hits[-2:], [['é999', 1/1060], ['a999', 1/1060]])

    def test_refuse_existing_output_and_dangling_link(self):
        for p in (self.a, self.b):
            lines(p, [row('q', 'a')])
        self.out.write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            api['fuse'](self.a, self.b, self.out)
        self.assertEqual(self.out.read_bytes(), b'old')
        target = self.path / 'not-created'
        link = self.path / 'link'
        link.symlink_to(target)
        with self.assertRaises(FileExistsError):
            api['fuse'](self.a, self.b, link)
        self.assertTrue(link.is_symlink())
        self.assertFalse(target.exists())

    def test_late_alignment_error_exposes_neither_prefix_nor_identifiers(self):
        lines(self.a, [row('private-q', 'ab'), row('private-next', 'b')])
        lines(self.b, [row('private-q', 'b'), row('private-wrong', 'a')])
        self.assertEqual(self.cli('fuse', self.a, self.b, self.out, ok=False), '')
        self.assertEqual(set(self.path.iterdir()), {self.a, self.b})

    def test_refuse_empty_misaligned_duplicate_or_unterminated_rows(self):
        one = row('q', 'ab')
        for a, b in [([], []), ([one], []), ([one], [one, one]), ([one, one], [one, one])]:
            lines(self.a, a)
            lines(self.b, b)
            with self.assertRaises(ValueError):
                api['fuse'](self.a, self.b, self.out)
            self.assertFalse(self.out.exists())
        lines(self.a, [one])
        for raw in (json.dumps(one), '{"id":"q","id":"q","hits":[]}\n',
                    '{"id":"q","hits":[["x",1e900]]}\n', '\n'):
            self.b.write_text(raw)
            with self.assertRaises(ValueError):
                api['fuse'](self.a, self.b, self.out)
            self.assertFalse(self.out.exists())

    def test_refuse_bad_hits_or_smuggled_labels(self):
        lines(self.a, [row('q', 'ab')])
        bad = [row('q', 'aa'), row('q', ['']), row('q', ['\ud800']), row('q', ['x']*1001),
               row('q', [str(i) for i in range(1001)]), dict(row('q', 'a'), positive_ids=['a']),
               dict(id='q', hits=[['a']]), dict(id='q', hits='ab'), dict(id='q', hits=[[4, .1]])]
        bad.extend(dict(id='q', hits=[['a', v]]) for v in (True, '2', None, float('nan'), float('inf')))
        for item in bad:
            lines(self.b, [item])
            with self.assertRaises(ValueError):
                api['fuse'](self.a, self.b, self.out)
            self.assertFalse(self.out.exists())

    def inputs(self):
        self.queries = [query('private-' + key, gold) for key, gold in zip('xyz', 'aba', strict=True)]
        lines(self.path/'documents.jsonl', [dict(id=d) for d in 'abc'])
        lines(self.path/'queries.jsonl', self.queries)
        for key, docs in zip(('bm25', 'k2', 'frozen', 'last'), ('abc', 'cba', 'abc', 'cab'), strict=True):
            lines(self.path/(key + '.jsonl'), [row(q['id'], docs) for q in self.queries])

    def test_joint_paths_not_independent_margins_and_verified_table(self):
        self.inputs()
        text = self.cli('measure', self.path)
        data = json.loads(text)
        self.assertEqual(data['counts'], [[2, [1, 3, 2, 1, 2, 1, 1]], [1, [2, 2, 3, 2, 3, 2, 3]]])
        self.assertEqual(set(data), {'schema', 'queries', 'documents', 'profiles', 'counts'})
        self.a.write_text(text)
        summary = json.loads(self.cli('replay', self.a))
        effect = summary['contrasts']['gap_change']
        self.assertAlmostEqual(effect['gap'], 2*(1 - 1/log2(3))/3)
        self.assertEqual([effect[k] for k in ('wins', 'losses', 'ties')], [2, 0, 1])
        self.cli('replay', self.a, '--write', self.b)
        self.assertIn('2/0/1', self.b.read_text())
        self.cli('replay', self.a, '--check', self.b)
        self.b.write_text('tampered')
        self.cli('replay', self.a, '--check', self.b, ok=False)
        self.cli('replay', self.a, '--write', self.b, ok=False)
        self.assertEqual(self.b.read_text(), 'tampered')

    def test_exclude_query_source_and_bans_before_depth_and_positive(self):
        for field in ('id', 'source_document_id', 'excluded_ids'):
            q = query('q', 'a')
            q[field] = ['b'] if field == 'excluded_ids' else 'b'
            streams = [[(q['id'], ['a'])] for _ in range(4)]
            self.assertEqual(list(api['observations'](set('ab'), [q], streams)), [(1,)*7])
            streams[-1] = [(q['id'], ['b'])]
            with self.assertRaises(ValueError):
                list(api['observations'](set('ab'), [q], streams))
            q['positive_ids'] = ['b']
            streams[-1] = streams[0]
            with self.assertRaises(ValueError):
                list(api['observations'](set('ab'), [q], streams))

    def test_reject_incomplete_or_wrong_catalog_judgments_and_rank_axes(self):
        self.inputs()
        for change in (dict(id='x'), dict(positive_ids=['not-in-catalog']), dict(positive_ids=['a', 'b']),
                       dict(positive_ids=[]), dict(split='train'), dict(excluded_ids=['z', 'z']),
                       dict(date='2026-01-01')):
            lines(self.path/'queries.jsonl', [dict(self.queries[0], **change), *self.queries[1:]])
            with self.assertRaises(ValueError):
                api['measure'](self.path)
        lines(self.path/'queries.jsonl', self.queries)
        for docs in ('ab', 'abx', 'abb'):
            lines(self.path/'last.jsonl', [row(q['id'], docs) for q in self.queries])
            with self.assertRaises(ValueError):
                api['measure'](self.path)
        self.inputs()
        for rows in ([], [dict(id=d) for d in 'abca'], [dict(id=d, date=1) for d in 'abc']):
            lines(self.path/'documents.jsonl', rows)
            with self.assertRaises(ValueError):
                api['measure'](self.path)

    def test_top_10_and_1000_boundaries_and_missing_positive(self):
        counts = api['compress'](2001, [(10, 11, 12, 1000, 0, 9, 20), (0, 1000, 1001, 0, 0, 0, 0)])
        self.assertEqual(counts['counts'], [[1, [0, 11, 0, 0, 0, 0, 0]], [1, [10, 11, 11, 11, 0, 9, 11]]])
        result = api['replay'](counts)['metrics']
        self.assertAlmostEqual(result['bm25']['nDCG@10'], 0.5/log2(11))
        self.assertEqual(result['bm25+k2'], {'hits10': 0, 'hits1000': 1, 'nDCG@10': 0})
        self.assertEqual(result['k2']['hits1000'], 2)
        self.assertEqual(result['last']['hits1000'], 0)

    def test_missing_from_both_or_beyond_fused_depth_is_not_a_hit(self):
        docs = [str(i) for i in range(2001)]
        a, b = docs[:1000], docs[1000:2000]
        streams = [[('q', x)] for x in (a, b, b, b)]
        for target in ('2000', '1999'):
            ranks = list(api['observations'](set(docs), [query('q', target)], streams))
            self.assertEqual(ranks[0][0], 0)
            self.assertEqual(ranks[0][1], 1000 if target == '1999' else 0)
            self.assertEqual(ranks[0][2], 2000 if target == '1999' else 0)
            self.assertEqual(api['compress'](len(docs), ranks)['counts'][0][1][2], 0)

    def test_common_draws_not_independent_gap_resampling(self):
        # Two equally likely rows have opposite dense effects +/-0.5. The
        # four possible paired samples give maxima 0 or 0.5; independent gaps could add.
        counts = api['compress'](3, [(1, 1, 1, 1, 3, 1, 2), (1, 1, 1, 3, 1, 2, 1)])
        stats = api['replay'](counts)
        self.assertEqual(stats['simultaneous_95_half_width'], .5)
        for value in stats['contrasts'].values():
            self.assertEqual(value['band'], [-.5, .5])
        self.assertEqual(stats['contrasts']['gap_change']['ties'], 0)
        self.assertEqual(stats['contrasts']['fusion_minus_bm25']['ties'], 2)

    def test_cancellation_and_constant_profiles(self):
        counts = api['compress'](4, [(1, 3, 2, 2, 3, 2, 3)]*4)
        stats = api['replay'](counts)
        self.assertEqual(stats['simultaneous_95_half_width'], 0.)
        self.assertEqual(stats['contrasts']['gap_change'], dict(gap=0, wins=0, losses=0, ties=4, band=[0, 0]))

    def test_reject_reordered_or_fabricated_count_cells(self):
        data = api['example']()
        for change in (dict(queries=True), dict(queries=100), dict(documents=1), dict(extra='q'),
                       dict(profiles=data['profiles'][::-1]), dict(counts=[]), dict(counts=data['counts'][::-1]),
                       dict(counts=[data['counts'][0]]*3)):
            with self.assertRaises(ValueError):
                api['replay'](dict(data, **change))
        for path in ([1]*6, [True]*7, [0, 0, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1, 1],
                     [0, 5, 2, 0, 0, 0, 0], [1, 1, 2, 1, 1, 1, 1], [12]*7):
            with self.assertRaises(ValueError):
                api['replay'](dict(data, documents=2000, counts=[[3, path]]))
        for value in (0, -1, 1.5, True):
            bad = deepcopy(data)
            bad['counts'][0][0] = value
            with self.assertRaises(ValueError):
                api['replay'](bad)


if __name__ == '__main__':
    unittest.main()
