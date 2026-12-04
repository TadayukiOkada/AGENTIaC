"""Private execution snapshots and independent restore drills."""
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from agentiac import backup
from agentiac.execution.store import ExecutionStore
from agentiac.operations.plan_store import PlanStore


class ExecutionBackupTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.site = self.root / 'site'
        self.site.mkdir()
        self.execution = self.site / 'artifacts/execution'
        self.execution.parent.mkdir(mode=0o700)
        self.database = self.execution / 'execution.sqlite'
        with ExecutionStore(self.database)._connection(write=True):
            pass
        PlanStore(self.site).prepare(['test-plan'])
        config = self.execution / 'config'
        config.mkdir(mode=0o700)
        self.blob = config / ('a' * 64)
        self.blob.write_bytes(b'configuration')
        self.blob.chmod(0o600)
        self.archive = self.root / 'archive'

    def test_round_trip_is_private_and_independent(self):
        original_members = set(self.execution.iterdir())
        original_database = self.database.read_bytes()
        manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(set(self.execution.iterdir()), original_members)
        self.assertEqual(self.database.read_bytes(), original_database)
        self.assertEqual(manifest['status'], 'complete')
        into = self.root / 'isolated'
        report = backup.restore_execution(self.archive, into)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual((into / 'quarantine/execution/config' / self.blob.name).read_bytes(), b'configuration')
        self.assertEqual(os.stat(into).st_mode & 0o777, 0o700)
        self.assertEqual(self.blob.read_bytes(), b'configuration')
        with self.assertRaises(FileExistsError):
            backup.restore_execution(self.archive, into)

    def test_corrupted_blob_and_database_are_refused(self):
        backup.execution_snapshot(self.site, self.archive)
        for member in ('execution/config/' + self.blob.name, 'execution/execution.sqlite'):
            with self.subTest(member=member):
                source = self.archive / member
                before = source.read_bytes()
                source.write_bytes(b'corrupt')
                into = self.root / 'failed'
                with self.assertRaises(ValueError):
                    backup.restore_execution(self.archive, into)
                self.assertFalse(into.exists())
                source.write_bytes(before)

    def test_active_or_uncovered_workspace_is_incomplete(self):
        workspaces = self.execution / 'workspaces'
        workspaces.mkdir(mode=0o700)
        (workspaces / 'unreviewed').mkdir(mode=0o700)
        manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(manifest['status'], 'incomplete')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            backup.restore_execution(self.archive, self.root / 'failed')

    def test_source_change_during_capture_is_incomplete(self):
        original = backup._copy_private

        def changing(source, target=None):
            result = original(source, target)
            if source == self.blob and target is not None:
                source.write_bytes(b'updated during export')
            return result

        with patch.object(backup, '_copy_private', side_effect=changing):
            manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(manifest['status'], 'incomplete')

    def test_symlink_in_artifacts_is_rejected(self):
        external = self.root / 'outside'
        external.write_text('external')
        self.blob.unlink()
        self.blob.symlink_to(external)
        with self.assertRaises(ValueError):
            backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(external.read_text(), 'external')

    def test_online_commit_during_capture_is_incomplete(self):
        import contextlib

        original = backup._copy_private
        with contextlib.closing(sqlite3.connect(self.database)) as writer:
            writer.execute("INSERT INTO workspaces VALUES ('old', 'repo', 'common', 'base')")
            writer.commit()

            def changing(source, target=None):
                result = original(source, target)
                if source == self.blob and target is not None:
                    writer.execute("INSERT INTO workspaces VALUES ('new', 'repo', 'common', 'base')")
                    writer.commit()
                return result

            with patch.object(backup, '_copy_private', side_effect=changing):
                manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertIn('source-database-changed:execution/execution.sqlite', manifest['incomplete'])

    def test_live_writer_and_unknown_native_state_stay_incomplete(self):
        import fcntl

        lock = self.execution / 'coordinator.lock'
        lock.touch(mode=0o600)
        with lock.open('rb') as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            result = backup.execution_snapshot(self.site, self.archive)
        self.assertIn('unquiesced:execution/coordinator.lock', result['incomplete'])

    def test_old_schema_and_terminated_handles_restore_only_to_quarantine(self):
        with sqlite3.connect(self.database) as source:
            source.execute('PRAGMA user_version=1')
            source.execute("INSERT INTO sessions(session_id, state, handle, config_ref) "
                           "VALUES ('fixture','terminated','{}','pin')")
        backup.execution_snapshot(self.site, self.archive)
        into = self.root / 'restored'
        result = backup.restore_execution(self.archive, into)
        self.assertEqual(result['execution_handles_quarantined'], 1)
        self.assertFalse((into / 'execution').exists())
        self.assertTrue((into / 'quarantine/execution/execution.sqlite').is_file())

    def test_manifest_escape_and_archive_symlink_are_refused(self):
        import json

        backup.execution_snapshot(self.site, self.archive)
        manifest = self.archive / 'manifest.json'
        original = manifest.read_text()
        data = json.loads(original)
        data['files']['../escape'] = data['files']['execution/execution.sqlite']
        data['coverage'] = sorted(data['files'])
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'coverage'):
            backup.restore_execution(self.archive, self.root / 'restored')
        manifest.write_text(original)
        (self.archive / 'execution/config' / self.blob.name).unlink()
        (self.archive / 'execution/config' / self.blob.name).symlink_to(self.blob)
        with self.assertRaises(ValueError):
            backup.restore_execution(self.archive, self.root / 'restored')

    def test_cli_round_trip_uses_local_snapshot_and_independent_restore(self):
        import json
        import shutil
        import subprocess
        import sys

        code = Path(__file__).resolve().parents[1]
        shutil.copytree(code / 'examples/site', self.site, dirs_exist_ok=True)
        env = {**os.environ, 'AGENTIAC_ROOT': str(self.site), 'PYTHONPATH': str(code / 'src'),
               'AGENTIAC_STATE_ROOT': str(self.site), 'AGENTIAC_MANAGEMENT_STATE': str(self.site / 'private/jobs')}

        def cli(*args):
            return json.loads(subprocess.check_output(
                [sys.executable, '-m', 'agentiac.command', 'ops', *map(str, args)],
                cwd=self.root, env=env, text=True))

        self.assertEqual(cli('backup', 'execution-snapshot', '--into', self.archive)['status'], 'complete')
        result = cli('restore', '--execution-snapshot', self.archive, '--into', self.root / 'separate')
        self.assertEqual(result['status'], 'verified')

    def test_dashboard_operations_are_covered_without_authentication_state(self):
        from agentiac.operations.ledger import Ledger

        ledger = Ledger(self.site)
        ledger.close()
        self.assertEqual(backup.execution_snapshot(self.site, self.archive)['status'], 'complete')
        into = self.root / 'dashboard-copy'
        report = backup.restore_execution(self.archive, into)
        self.assertEqual(report['status'], 'verified')
        self.assertTrue((into / 'quarantine/operations/operations.sqlite').is_file())
        self.assertFalse((into / 'quarantine/operations/session.sqlite').exists())

    def test_invalid_sqlite_cannot_be_verified_by_rehashing_it(self):
        import json

        backup.execution_snapshot(self.site, self.archive)
        member = 'execution/execution.sqlite'
        path = self.archive / member
        path.write_bytes(b'not sqlite')
        manifest = self.archive / 'manifest.json'
        doc = json.loads(manifest.read_text())
        doc['files'][member] = backup._copy_private(path)[0]
        manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'SQLite'):
            backup.restore_execution(self.archive, self.root / 'unverified')

    def test_set_b_excludes_execution_plans_and_locks(self):
        self.assertTrue(backup.excluded('execution/execution.sqlite'))
        self.assertTrue(backup.excluded('operation-plans/plans.sqlite'))
        self.assertTrue(backup.excluded('locks/intent.json'))

    def test_quiescent_launches_sqlite_snapshots_and_restores(self):
        launches = self.execution / 'launches'
        launches.mkdir(mode=0o700)
        launch_db = launches / 'launches.sqlite'
        os.close(os.open(launch_db, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
        with sqlite3.connect(launch_db) as conn:
            conn.execute('CREATE TABLE launches (start_key TEXT PRIMARY KEY, launch_id TEXT NOT NULL UNIQUE, '
                         'spec TEXT NOT NULL, resume_from TEXT, body_digest TEXT, container_id TEXT)')
            conn.execute("INSERT INTO launches VALUES ('k1', 'l1', '[]', NULL, NULL, 'c' || hex(randomblob(31)))")
        manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(manifest['status'], 'complete')
        self.assertIn('execution/launches/launches.sqlite', manifest['coverage'])
        into = self.root / 'with-launches'
        report = backup.restore_execution(self.archive, into)
        self.assertEqual(report['status'], 'verified')
        self.assertGreaterEqual(report['execution_handles_quarantined'], 1)
        self.assertTrue((into / 'quarantine/execution/launches/launches.sqlite').is_file())

    def test_unbound_launch_row_marks_snapshot_incomplete(self):
        launches = self.execution / 'launches'
        launches.mkdir(mode=0o700)
        launch_db = launches / 'launches.sqlite'
        os.close(os.open(launch_db, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
        with sqlite3.connect(launch_db) as conn:
            conn.execute('CREATE TABLE launches (start_key TEXT PRIMARY KEY, launch_id TEXT NOT NULL UNIQUE, '
                         'spec TEXT NOT NULL, resume_from TEXT, body_digest TEXT, container_id TEXT)')
            conn.execute("INSERT INTO launches VALUES ('k1', 'l1', '[]', NULL, NULL, NULL)")
        manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertIn('unquiesced:execution/launches/launches.sqlite', manifest['incomplete'])

    def test_quiescent_native_dir_matching_bound_launches_is_complete(self):
        launches = self.execution / 'launches'
        launches.mkdir(mode=0o700)
        launch_db = launches / 'launches.sqlite'
        os.close(os.open(launch_db, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
        with sqlite3.connect(launch_db) as conn:
            conn.execute('CREATE TABLE launches (start_key TEXT PRIMARY KEY, launch_id TEXT NOT NULL UNIQUE, '
                         'spec TEXT NOT NULL, resume_from TEXT, body_digest TEXT, container_id TEXT)')
            conn.execute("INSERT INTO launches VALUES ('k1', 'l1', '[]', NULL, NULL, 'c' || hex(randomblob(31)))")
        (self.execution / 'native').mkdir(mode=0o700)
        native_dir = self.execution / 'native' / 'l1'
        native_dir.mkdir(mode=0o700)
        (native_dir / 'session.jsonl').write_text('{"type":"session"}\n')
        manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(manifest['status'], 'complete')
        report = backup.restore_execution(self.archive, self.root / 'with-native')
        self.assertEqual(report['status'], 'verified')

    def test_unknown_native_dir_stays_incomplete(self):
        launches = self.execution / 'launches'
        launches.mkdir(mode=0o700)
        launch_db = launches / 'launches.sqlite'
        os.close(os.open(launch_db, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
        with sqlite3.connect(launch_db) as conn:
            conn.execute('CREATE TABLE launches (start_key TEXT PRIMARY KEY, launch_id TEXT NOT NULL UNIQUE, '
                         'spec TEXT NOT NULL, resume_from TEXT, body_digest TEXT, container_id TEXT)')
            conn.execute("INSERT INTO launches VALUES ('k1', 'l1', '[]', NULL, NULL, 'c' || hex(randomblob(31)))")
        (self.execution / 'native').mkdir(mode=0o700)
        (self.execution / 'native' / 'untracked').mkdir(mode=0o700)
        manifest = backup.execution_snapshot(self.site, self.archive)
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertIn('quiescence-unverified:execution/native', manifest['incomplete'])
