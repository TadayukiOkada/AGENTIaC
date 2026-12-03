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

    def test_coordinator_persists_role_route_before_launch_and_switches_replica(self):
        from pathlib import Path
        import tempfile
        from uuid import uuid4

        from agentiac.execution.contracts import RunSpecV1
        from agentiac.execution.coordinator import Coordinator, StageResult
        from agentiac.execution.store import ExecutionStore

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ExecutionStore(root / 'execution.sqlite')
            spec = RunSpecV1('repo', 'a' * 40, 'profile', 'goal', 'workspace_write', 30)
            run = store.submit(spec, actor='actor', request_id=str(uuid4()), profile_digest='b' * 64,
                               policy_rev='policy')
            launches = []

            def route(run, revision, task, role):
                if role != 'planner':
                    return None
                history = store.route_history(run.run_id, revision, task)
                return select((self.a, self.b), self.rules, previous=self.a if history else None)

            def launch(role, attempt, candidate, deadline):
                if role != 'planner':
                    return StageResult(True, 'a' * 64 if role == 'executor' else None)
                decision = store.route_decision(attempt.start_key)
                self.assertEqual(attempt.runtime_pin, decision['chosen']['pin'])
                self.assertEqual(attempt.config_id, decision['chosen']['config_id'])
                launches.append(decision['chosen']['id'])
                return StageResult(len(launches) == 2, retryable=True)

            coordinator = Coordinator(store, root / 'lock', launch, lambda key: None, route=route)
            self.assertEqual(coordinator.run(run.run_id).state, 'succeeded')
            self.assertEqual(launches, ['a', 'b'])
            self.assertEqual([entry['chosen']['id'] for entry in store.route_history(run.run_id, 1, 'planner')],
                             ['a', 'b'])

    def test_catalog_uses_exact_identity_harness_and_measurement_bounds(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from agentiac.execution.selection import catalog_candidates

        graph = SimpleNamespace(route={'alias': 'mutable', 'default': 'target',
                                       'targets': {'target': {'context_window': 16384}}})
        identity = SimpleNamespace(unknowns=(), config_id='measured', node='worker',
                                   config_inputs={'node': 'worker', 'class_id': 'class'})
        declaration = {'candidates': [{'id': 'known', 'alias': 'stable', 'harness': 'pi',
                                      'version': 'pinned', 'pin': 'a' * 64, 'workload': 'coding'}]}
        rows = [
            {'metric': 'pass_rate', 'value': .97, 'ci_low': .91, 'id': 'quality', 'agent_version': 'pinned'},
            {'metric': 'wall_time_s', 'value': .01, 'ci_high': .018, 'id': 'speed', 'agent_version': 'pinned'},
            {'metric': 'pass_rate', 'value': .1, 'ci_low': None, 'id': 'old', 'agent_version': 'previous'},
        ]
        with (patch('agentiac.route_aliases.target_for_api', return_value='target'),
              patch('agentiac.identities.compute_target', return_value=identity),
              patch('agentiac.agent_sandbox._local_alias', return_value=True),
              patch('agentiac.adapters.managed_harness', return_value=True),
              patch('agentiac.evidence.query', return_value=rows) as lookup):
            constraints, candidates = catalog_candidates('.', graph, 'planner', declaration)
        self.assertTrue(lookup.call_args.kwargs['usable_only'])
        self.assertEqual(lookup.call_args.kwargs['config_id'], 'measured')
        self.assertEqual((candidates[0].quality_ppm, candidates[0].latency_ms), (910000, 18))
        self.assertEqual(select(candidates, constraints).evidence_refs, ('quality', 'speed'))
