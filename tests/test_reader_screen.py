"""A clean positive does not make the rest of its family safe."""

import hashlib
from pathlib import Path
import runpy
import unittest

select = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/reader_screen.py'))['select']


def doc(key, group=None, flag=True):
    return dict(id=key, source='books', group=group or key, text_sha256=hashlib.sha256(key.encode()).hexdigest(),
                fit_admission=True, eligible=True, strict_inductive_eligible=flag)


def query(key, positives, flag=True):
    return dict(id=key, text='Who wrote ' + key, source='books', eligible=True, fit_admission=True,
                strict_inductive_eligible=flag, positive_ids=positives)


class FamilyScreenTest(unittest.TestCase):
    def setUp(self):
        self.candidates = [doc('candidate')]
        self.dev = [dict(id='held', text='A   famous author?')]

    def apply(self, docs, queries):
        return select(docs, queries, self.candidates, self.dev)

    def test_sibling_and_missing_query_exclusions_keep_all_links_or_none(self):
        docs = [doc('x'), doc('y'), doc('v'), doc('w', 'v', None), doc('unsafe'), doc('sibling', 'unsafe')]
        docs[-1]['text_sha256'] = self.candidates[0]['text_sha256']
        questions = [query('drop', ['x', 'unsafe']), query('partial', ['v', 'y']),
                     query('known', ['y', 'x']), query('unspecified', ['x'])]
        del questions[-1]['strict_inductive_eligible']
        axes, info = self.apply(docs, questions)
        self.assertEqual(axes['train_document_ids'].tolist(), ['v', 'y', 'x'])
        self.assertEqual(axes['train_query_ids'].tolist(), ['partial', 'known', 'unspecified'])
        self.assertEqual(axes['positive_indices'].tolist(), [0, 1, 1, 2, 2])
        self.assertEqual(axes['positive_offsets'].tolist(), [0, 2, 4, 5])
        self.assertEqual(axes['explicit'].tolist(), [False, True, False])
        self.assertEqual(info['nonexclusive'], {'family_text_sha256': 1})
        self.assertEqual(info['explicit'], dict(retained=1, remaining={'books': 1}, retained_links=2,
                         documents=2, families=2, excluded=2, missing_nonexclusive=dict(query=1, family=1)))

    def test_exclude_normalized_questions_and_explicit_family_or_query_restrictions(self):
        changed = dict(query('similar', ['x']), text='a FAMOUS, author!')
        docs = [doc('x'), doc('y'), doc('sibling', 'y', False)]
        questions = [changed, query('held', ['x']), query('false', ['x'], False),
                     query('family', ['y']), query('left', ['x'], None)]
        axes, info = self.apply(docs, questions)
        self.assertEqual(axes['train_query_ids'].tolist(), ['left'])
        self.assertEqual(info['nonexclusive'], dict(dev_wording=1, dev_query_id=1,
                                                    restricted_family=1, restricted_query=1))
        self.assertEqual(info['explicit']['retained'], 0)

    def test_reject_invalid_eligibility_and_incomplete_positives(self):
        for fields in [dict(strict_inductive_eligible='false'), dict(fit_admission=1), dict(eligible=False),
                       dict(positive_ids=['x', 'missing']), dict(positive_ids=['x', 'x']),
                       dict(positive_groups=['unrelated']), dict(excluded_ids=['x']), dict(source_document_id='x')]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.apply([doc('x')], [dict(query('a', ['x']), **fields)])
        with self.assertRaises(ValueError):
            self.apply([doc('x', flag='true')], [query('a', ['x'])])


if __name__ == '__main__':
    unittest.main()
