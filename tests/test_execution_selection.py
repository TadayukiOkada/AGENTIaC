"""Deterministic evidence-ranked local selection."""
from dataclasses import replace
import unittest

from agentiac.execution.selection import Candidate, Constraints, select


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.a = Candidate('a', 'local-a', 'pi', 'pin', 'cfg', 'replicas', 8192, 910000, 20, ('e1',))
        self.b = replace(self.a, id='b', alias='local-b', latency_ms=30, evidence_refs=('e2',))
        self.rules = Constraints('planner', context=4096, quality_ppm=900000, latency_ms=100)

    def test_pareto_and_stable_replica_retry(self):
        for rows in ((self.a, self.b), (self.b, self.a)):
            choice = select(rows, self.rules)
            self.assertEqual(choice.chosen.id, 'a')
            self.assertIn(('b', 'dominated'), choice.rejected)
            self.assertEqual(choice.evidence_refs, ('e1', 'e2'))
        retry = select((self.a, self.b), self.rules, previous=self.a)
        self.assertEqual(retry.chosen.id, 'b')

    def test_missing_measurements_and_cloud_never_win(self):
        rows = (replace(self.a, quality_ppm=None), replace(self.b, locality='cloud'))
        result = select(rows, self.rules)
        self.assertIsNone(result.chosen)
        self.assertIn(('a', 'missing_evidence'), result.rejected)
        self.assertIn(('b', 'cloud_disabled'), result.rejected)

    def test_retry_cannot_jump_to_non_equivalent_replica(self):
        other = replace(self.b, config_id='other')
        self.assertIsNone(select((self.a, other), self.rules, previous=self.a).chosen)
