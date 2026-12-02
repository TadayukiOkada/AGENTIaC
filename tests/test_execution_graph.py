"""Bounded investigation scheduling and evidence persistence."""
from dataclasses import replace
from pathlib import Path
import tempfile
from threading import Barrier, Lock
import unittest
from uuid import uuid4

from agentiac.execution.contracts import RunSpecV1, TaskSpecV1
from agentiac.execution.coordinator import InvestigationCoordinator, StageResult
from agentiac.execution.graph import GraphLimits, validate_graph
from agentiac.execution.messages import Evidence, verify_evidence
from agentiac.execution.store import ExecutionStore


def node(name, *dependencies):
    return TaskSpecV1(name, dependencies, 'researcher', (), ('evidence',), 'inspect', (), 5)


class GraphTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.store = ExecutionStore(self.root / 'ledger.sqlite')
        self.spec = RunSpecV1('repo', 'a' * 40, 'profile', 'goal', 'read_only', 60)

    def test_reject_cycles_unknown_parents_scope_and_depth(self):
        for tasks in ((node('a', 'b'), node('b', 'a')), (node('a', 'missing'),),
                      (node('a'), node('a')), (replace(node('a'), write_scope=('src',)),),
                      (node('a'), node('b', 'a'), node('c', 'b'))):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                validate_graph(tasks, self.spec, GraphLimits(max_depth=2))

    def test_two_workers_in_parallel_and_dependency_after_both(self):
        plan = validate_graph((node('left'), node('right'), node('join', 'left', 'right')),
                              self.spec, GraphLimits(max_live=2))
        run = self.store.submit(self.spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                policy_rev='policy')
        seen = []
        barrier = Barrier(2, timeout=3)
        mutex = Lock()

        def execute(task, attempt, deadline):
            if task.id != 'join':
                barrier.wait()
            with mutex:
                seen.append(task.id)
            return StageResult(True)

        runner = InvestigationCoordinator(self.store, self.root / 'lock', execute, lambda key: None, plan=plan)
        self.assertEqual(runner.run(run.run_id).state, 'succeeded')
        self.assertEqual(set(seen[:2]), {'left', 'right'})
        self.assertEqual(seen[2], 'join')

    def test_evidence_verifies_byte_hash_git_reference_and_scope(self):
        import hashlib

        data = b'alpha\nbeta\n'
        claim = Evidence('finding', 'source', 'repo', 'a' * 40, 'lib/code.py', 1, 2,
                         hashlib.sha256(data).hexdigest(), 'researcher', 'supports')
        self.assertEqual(verify_evidence(claim, self.spec, ('lib',), lambda path: data).evidence, claim)
        for changed in (replace(claim, path='elsewhere/code.py'), replace(claim, line_to=3),
                        replace(claim, artifact_sha256='0' * 64), replace(claim, base_commit='b' * 40)):
            with self.assertRaises(ValueError):
                verify_evidence(changed, self.spec, ('lib',), lambda path: data)
