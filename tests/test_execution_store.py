"""Execution state, restart recovery and metadata-only events."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from agentiac.execution.contracts import Conflict, IntegrationIntent, RunSpecV1, RuntimeHandle, SchemaError, TaskSpecV1
from agentiac.execution.store import ExecutionStore


def key():
    return str(uuid4())


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.location = Path(directory.name) / 'private' / 'execution.sqlite'
        self.now = 100
        self.store = ExecutionStore(self.location, clock=lambda: self.now)
        self.spec = RunSpecV1('repo', 'a' * 40, 'standard', 'goal-artifact', 'workspace_write', 60)

    def submit(self, request=None, spec=None):
        return self.store.submit(spec or self.spec, actor='alice', request_id=request or key(),
                                 profile_digest='b' * 64, policy_rev='policy-1')

    def active(self, graph=False):
        run = self.submit()
        epoch = self.store.claim_owner(run.run_id, owner='coordinator', expected_epoch=0)
        run = self.store.cas_transition(run.run_id, 0, 'active', owner='coordinator', epoch=epoch)
        if graph:
            self.graph(run)
        return run

    def graph(self, run, tasks=None):
        self.store.accept_graph(run.run_id, 1, tasks or (self.task('exec'), self.task('verify', ('exec',))),
                                owner='coordinator', epoch=run.owner_epoch, roles={'executor'},
                                recipes={'check'}, reason='initial')

    @staticmethod
    def task(name, dependencies=()):
        return TaskSpecV1(name, dependencies, 'executor', (), ('artifact',), 'check', ('src',), 30)

    def start(self, run, request=None, **changes):
        args = dict(owner='coordinator', epoch=run.owner_epoch, start_key=request or key(),
                    runtime_pin='pin-1', config_id='config-1', config_ref='private-profile',
                    workspace_id='workspace-1', common_dir_id='git-common-1', lease_s=3)
        return self.store.start_attempt(run.run_id, 1, 'exec', 0, **{**args, **changes})

    def test_empty_queries_do_not_create_the_store(self):
        self.assertIsNone(self.store.get(key()))
        self.assertFalse(self.store.events(key()).items)
        self.assertFalse(self.location.parent.exists())

    def test_schema_open_and_backup(self):
        self.location.parent.mkdir()
        with sqlite3.connect(self.location) as db:
            db.execute('PRAGMA user_version=77')
        with self.assertRaises(SchemaError):
            self.store.get(key())
        with self.assertRaises(SchemaError):
            self.submit()
        with sqlite3.connect(self.location) as db:
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0], 77)
            db.execute('PRAGMA user_version=0')
        run = self.submit()
        backup = self.store.backup(self.location.parent / 'snapshot.sqlite')
        self.assertEqual(ExecutionStore(backup).get(run.run_id), run)
        self.assertEqual(backup.stat().st_mode & 0o777, 0o600)

    def test_submission_idempotency_and_reopen_event_cursor(self):
        request = key()
        run = self.submit(request)
        self.assertEqual(self.submit(request), run)
        with self.assertRaises(Conflict):
            self.submit(request, replace(self.spec, goal_ref='other'))
        self.store.claim_owner(run.run_id, owner='coordinator', expected_epoch=0)
        self.store.cas_transition(run.run_id, 0, 'active', owner='coordinator', epoch=1)
        reader = ExecutionStore(self.location)
        first = reader.events(run.run_id, limit=1)
        rest = reader.events(run.run_id, after=first.next_after)
        self.assertEqual([event.kind for event in first.items + rest.items],
                         ['run.state', 'runtime.gap', 'run.state'])
        self.assertEqual(reader.events(run.run_id, after=rest.next_after).next_after, rest.next_after)
        self.assertEqual(reader.get(run.run_id).revision, 1)
        with sqlite3.connect(self.location) as db, self.assertRaises(sqlite3.IntegrityError):
            db.execute("UPDATE events SET kind='fake'")

    def test_crash_between_state_and_event_rolls_back_whole_submission(self):
        request = key()
        with patch.object(self.store, '_event', side_effect=RuntimeError('injected crash')):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                self.submit(request)
        with sqlite3.connect(self.location) as db:
            for table in ('runs', 'request_keys', 'events'):
                self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0)
        self.assertEqual(self.submit(request).state, 'queued')

    def test_graph_dependencies_and_validation(self):
        run = self.active()
        with self.assertRaisesRegex(ValueError, 'cyclic'):
            self.graph(run, (self.task('a', ('b',)), self.task('b', ('a',))))
        self.graph(run)
        self.assertEqual(self.store.task(run.run_id, 1, 'verify')['state'], 'blocked')
        with self.assertRaisesRegex(Conflict, 'dependencies'):
            self.store.transition_task(run.run_id, 1, 'verify', 0, 'ready', owner='coordinator', epoch=1)
        with self.assertRaises(ValueError):
            replace(self.task('bad'), write_scope=('src/../secrets',))

    def test_attempt_start_rolls_back_task_session_and_lease_on_event_error(self):
        run = self.active(graph=True)
        request = key()
        with patch.object(self.store, '_event', side_effect=RuntimeError('injected crash')):
            with self.assertRaises(RuntimeError):
                self.start(run, request)
        self.assertEqual(self.store.task(run.run_id, 1, 'exec')['state'], 'ready')
        attempt, session = self.start(run, request)
        self.assertEqual(attempt.attempt_no, 1)
        self.assertEqual(self.start(run, request), (attempt, session))
        with self.assertRaisesRegex(Conflict, 'another body'):
            self.start(run, request, lease_s=4)
        self.assertTrue(self.store.lease(session.session_id).writer_active)

    def test_simultaneous_first_submission_is_idempotent(self):
        request = key()
        with ThreadPoolExecutor(max_workers=4) as pool:
            runs = list(pool.map(lambda _: self.submit(request), range(4)))
        self.assertEqual(len({run.run_id for run in runs}), 1)
        self.assertEqual(len(self.store.events(runs[0].run_id).items), 1)

    def test_write_scope_cannot_start_without_writer_lease(self):
        run = self.active(graph=True)
        with self.assertRaisesRegex(Conflict, 'write scope'):
            self.start(run, workspace_id=None, common_dir_id=None, lease_s=None)
        self.assertEqual(self.store.task(run.run_id, 1, 'exec')['state'], 'ready')

    def test_two_runs_cannot_acquire_same_workspace_concurrently(self):
        first, second = self.active(graph=True), self.active(graph=True)

        def start(run):
            try:
                return self.start(run)
            except Conflict:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(start, (first, second)))
        self.assertEqual(sum(result is not None for result in results), 1)

    def test_crash_takeover_preserves_writer_until_verified_stop(self):
        run = self.active(graph=True)
        _, session = self.start(run)
        live = RuntimeHandle('runtime-id', 'boot-id', 1000, 123, 456)
        self.store.transition_session(session.session_id, 0, 'starting', owner='coordinator', epoch=1)
        self.store.transition_session(session.session_id, 1, 'live', owner='coordinator', epoch=1, handle=live)
        self.now = 110
        with self.assertRaises(Conflict):
            self.store.claim_owner(run.run_id, owner='other', expected_epoch=1)
        epoch = self.store.takeover_owner(run.run_id, owner='other', expected_epoch=1, prior_fenced=True)
        reopened = ExecutionStore(self.location, clock=lambda: self.now)
        state = reopened.session(session.session_id)
        self.assertEqual(state.state, 'unknown')
        self.assertEqual(reopened.lease(session.session_id).epoch, epoch)
        self.assertTrue(reopened.lease(session.session_id).writer_active)
        with self.assertRaises(Conflict):
            reopened.transition_session(session.session_id, state.revision, 'terminated', owner='coordinator',
                                        epoch=1, proof='stopped')
        with self.assertRaises(Conflict):
            reopened.transition_session(session.session_id, state.revision, 'terminated', owner='other', epoch=epoch)
        reopened.transition_session(session.session_id, state.revision, 'terminated', owner='other', epoch=epoch,
                                    proof='stopped')
        self.assertFalse(reopened.lease(session.session_id).writer_active)

    def test_cancel_and_integration_share_one_revision(self):
        run = self.active()
        intent = IntegrationIntent('target', 'd' * 40, 'e' * 40)
        cancelled = self.store.cancel(run.run_id, run.revision, actor='alice', request_id=key())
        self.assertEqual(cancelled.state, 'cancelling')
        with self.assertRaises(Conflict):
            self.store.cas_transition(run.run_id, run.revision, 'integrating', owner='coordinator', epoch=1,
                                      integration=intent)
        other = self.active()
        self.store.cas_transition(other.run_id, other.revision, 'integrating', owner='coordinator', epoch=1,
                                  integration=intent)
        self.assertEqual(ExecutionStore(self.location).integration_intent(other.run_id), intent)
        with self.assertRaisesRegex(Conflict, 'integration_committed'):
            self.store.cancel(other.run_id, other.revision + 1, actor='alice', request_id=key())

    def test_v1_migration_creates_pre_migration_backup(self):
        v1_path = self.location.with_name('v1.sqlite')
        v1_store = ExecutionStore(v1_path)
        with v1_store._connection(write=True) as db:
            db.execute('DROP TABLE IF EXISTS route_decisions')
            db.execute('DROP TABLE IF EXISTS cloud_charges')
            db.execute('PRAGMA user_version=1')
        with v1_store._connection(write=True) as db:
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0], 2)
        self.assertTrue(v1_path.with_name('v1.sqlite.v1.bak').is_file())
