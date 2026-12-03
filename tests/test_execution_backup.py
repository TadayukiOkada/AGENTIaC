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
        manifest = backup.execution_snapshot(self.site, self.archive)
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
