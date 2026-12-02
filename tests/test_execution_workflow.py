"""Serial orchestration uses one immutable candidate across both checks."""
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from agentiac.execution.contracts import RunSpecV1
from agentiac.execution.coordinator import Coordinator, StageResult
from agentiac.execution.store import ExecutionStore


class SerialWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = ExecutionStore(self.root / 'execution.sqlite')
        self.key = str(uuid4())
        self.spec = RunSpecV1('repo', 'a' * 40, 'profile', 'goal', 'workspace_write', 60)
        self.roles = []

    def submit(self):
        return self.store.submit(self.spec, actor='actor', request_id=self.key,
                                 profile_digest='b' * 64, policy_rev='policy')

    def test_serial_order_restart_and_replay(self):
        def run_stage(role, attempt, candidate, deadline):
            self.roles.append((role, candidate))
            return StageResult(True, 'c' * 64 if role == 'executor' else None)

        run = self.submit()
        coordinator = Coordinator(self.store, self.root / 'lock', run_stage, lambda key: None)
        self.assertEqual(coordinator.run(run.run_id).state, 'succeeded')
        self.assertEqual(self.submit().run_id, run.run_id)
        self.assertEqual(coordinator.run(run.run_id).state, 'succeeded')
        self.assertEqual(self.roles, [('planner', None), ('executor', None),
                                      ('verifier', 'c' * 64), ('reviewer', 'c' * 64)])

    def test_unknown_runtime_keeps_the_writer(self):
        def run_stage(role, attempt, candidate, deadline):
            self.roles.append((role, candidate))
            return StageResult(None if role == 'executor' else True)

        run = self.submit()
        coordinator = Coordinator(self.store, self.root / 'lock', run_stage, lambda key: None)
        self.assertEqual(coordinator.run(run.run_id).state, 'needs_attention')
        _, session = self.store.latest_attempt(run.run_id, 1, 'executor')
        self.assertTrue(self.store.lease(session.session_id).writer_active)
        self.assertEqual(coordinator.run(run.run_id).state, 'needs_attention')
        self.assertEqual([role for role, _ in self.roles], ['planner', 'executor'])

    def test_deadline_and_cancel_without_launching(self):
        current = [10]
        self.store.clock = lambda: current[0]
        coordinator = Coordinator(self.store, self.root / 'lock', lambda *args: self.fail('started'),
                                  lambda key: None)
        run = self.submit()
        current[0] += 61
        self.assertEqual(coordinator.run(run.run_id).state, 'failed')
        self.key = str(uuid4())
        run = self.submit()
        self.store.cancel(run.run_id, run.revision, actor='actor', request_id=str(uuid4()))
        self.assertEqual(coordinator.run(run.run_id).state, 'cancelled')

    def test_explicit_resume_reconciles_without_replay(self):
        def run_stage(role, attempt, candidate, deadline):
            self.roles.append(role)
            return StageResult(None if role == 'executor' else True)

        run = self.submit()
        coordinator = Coordinator(self.store, self.root / 'lock', run_stage,
                                  lambda key: StageResult(True, 'c' * 64))
        self.assertEqual(coordinator.run(run.run_id).state, 'needs_attention')
        self.assertEqual(coordinator.run(run.run_id, resume=True).state, 'succeeded')
        self.assertEqual(self.roles, ['planner', 'executor', 'verifier', 'reviewer'])

    def test_rejection_requires_a_new_digest_and_both_checks(self):
        def run_stage(role, attempt, candidate, deadline):
            self.roles.append((role, candidate))
            if role == 'executor':
                return StageResult(True, ('c' if attempt.graph_rev == 1 else 'd') * 64)
            return StageResult(role != 'reviewer' or attempt.graph_rev == 2)

        run = self.submit()
        coordinator = Coordinator(self.store, self.root / 'lock', run_stage, lambda key: None)
        self.assertEqual(coordinator.run(run.run_id).state, 'succeeded')
        self.assertEqual(self.roles, [
            ('planner', None), ('executor', None), ('verifier', 'c' * 64), ('reviewer', 'c' * 64),
            ('planner', None), ('executor', None), ('verifier', 'd' * 64), ('reviewer', 'd' * 64)])
