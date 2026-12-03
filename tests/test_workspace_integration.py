"""Isolated worktrees and fenced candidate publication."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from uuid import uuid4

from agentiac.execution.contracts import Conflict, RunSpecV1
from agentiac.execution.store import ExecutionStore
from agentiac.execution.workspaces import Change, WorkspaceManager, ordered_changes


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        (self.repo / 'one').write_text('old one')
        (self.repo / 'two').write_text('old two')
        self.git('add', '.')
        self.git('commit', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD')
        self.store = ExecutionStore(self.root / 'ledger.sqlite')
        spec = RunSpecV1('repo', self.base, 'profile', 'goal', 'workspace_write', 60)
        self.run = self.store.submit(spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                     policy_rev='policy')
        epoch = self.store.claim_owner(self.run.run_id, owner='owner', expected_epoch=0)
        self.owned = {'owner': 'owner', 'epoch': epoch}
        self.run = self.store.cas_transition(self.run.run_id, self.run.revision, 'active', **self.owned)
        self.manager = WorkspaceManager(self.root / 'work', self.repo, self.run.run_id, self.base)

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), '-c', 'user.name=Fixture',
                                        '-c', 'user.email=fixture@example.invalid', *args], text=True).strip()

    def worker(self, task, files, *, base=None):
        return self.manager.freeze(task, base or self.base, {name: (data, False) for name, data in files.items()},
                                   tuple(files))

    def test_independent_commits_integrate_in_reproducible_order(self):
        left = self.worker('left', {'one': b'new one'})
        right = self.worker('right', {'two': b'new two'})
        result = self.manager.integrate((right, left))
        self.assertEqual(result, self.manager.integrate((left, right)))
        self.assertEqual((self.repo / 'one').read_text(), 'old one')
        intent = self.manager.intent(result)
        settled = self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating',
                                            integration=intent, **self.owned)
        self.assertEqual(self.manager.publish(self.store, settled, **self.owned).state, 'succeeded')
        self.assertEqual(self.git('rev-parse', self.manager.ref), result)

    def test_cancel_before_intent_and_external_ref_change(self):
        commit = self.manager.integrate((self.worker('left', {'one': b'new'}),))
        intent = self.manager.intent(commit)
        self.store.cancel(self.run.run_id, self.run.revision, actor='actor', request_id=str(uuid4()))
        with self.assertRaises(Conflict):
            self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating', integration=intent, **self.owned)
        self.assertIsNone(self.manager.current())

    def test_overlapping_prefix_needs_dependency_and_scope_checked(self):
        parts = (Change('left', ('src',)), Change('right', ('src/file',)))
        with self.assertRaises(ValueError):
            ordered_changes(parts)
        self.assertEqual([item.id for item in ordered_changes((parts[0], Change('right', ('src/file',), ('left',))))],
                         ['left', 'right'])
        with self.assertRaises(ValueError):
            self.manager.freeze('outside', self.base, {'two': (b'new', False)}, ('one',))
