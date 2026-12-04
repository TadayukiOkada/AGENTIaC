"""Fixture plan lifecycle with real files and SQLite, without service mutations."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from agentiac import command, mutation
from agentiac.operations.plan import EffectNotStarted, FixtureStep, Plan
from agentiac.operations.plan_store import PlanStore


class Crash(BaseException):
    pass


class OperationPlanTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.now = 100.0
        self.store = PlanStore(self.root, clock=lambda: self.now)
        self.markers = self.store.executor.folder

    def prepare(self, *names):
        return self.store.prepare(names)['digest']

    def approve(self, digest):
        return self.store.approve(digest, actor='fixture-user', expires_at=120.0)

    def test_canonical_digest_and_typed_step_order(self):
        plan = Plan((FixtureStep('one'), FixtureStep('two')))
        document = plan.document()
        reordered = {'steps': document['steps'], 'scope': document['scope'],
                     'schema_version': document['schema_version']}
        self.assertEqual(Plan.parse(reordered).digest, plan.digest)
        self.assertNotEqual(Plan(tuple(reversed(plan.steps))).digest, plan.digest)
        for invalid in ({**document, 'scope': 'deploy'}, {**document, 'schema_version': True},
                        {**document, 'steps': [{'kind': 'shell', 'marker': 'one', 'baseline': 'absent'}]}):
            with self.assertRaises(ValueError):
                Plan.parse(invalid)
        for invalid in (('../elsewhere',), ('ok', 'ok'), ('/tmp/file',), ()):
            with self.assertRaises(ValueError):
                self.store.prepare(invalid)
        self.assertFalse(self.store.directory.exists())

    def test_plan_and_approval_do_not_create_fixture_files(self):
        digest = self.prepare('one')
        with self.assertRaisesRegex(ValueError, 'explicit approval'):
            self.store.apply(digest)
        with self.assertRaisesRegex(ValueError, 'not found'):
            self.approve('0' * 64)
        self.approve(digest)
        self.assertFalse(self.markers.exists())

    def test_expiry_blocks_effect_and_approval_cannot_be_replaced(self):
        digest = self.prepare('one')
        self.approve(digest)
        self.approve(digest)
        with self.assertRaisesRegex(ValueError, 'different approval'):
            self.store.approve(digest, actor='different', expires_at=120)
        self.now = 120
        with self.assertRaisesRegex(ValueError, 'expired'):
            self.store.apply(digest)
        self.assertFalse(self.markers.exists())

    def test_stale_baseline_never_overwrites_and_stops_earlier_steps(self):
        digest = self.prepare('first', 'foreign')
        self.approve(digest)
        self.markers.mkdir()
        other = self.markers / 'foreign'
        other.write_bytes(b'other owner')
        receipt = self.store.apply(digest)
        self.assertEqual(receipt['state'], 'stale')
        self.assertFalse((self.markers / 'first').exists())
        self.assertEqual(other.read_bytes(), b'other owner')
        self.assertEqual(self.store.apply(digest), receipt)

    def test_repeated_and_concurrent_apply_return_the_original_receipt(self):
        digest = self.prepare('one', 'two')
        self.approve(digest)
        with patch.object(self.store.executor, 'effect', wraps=self.store.executor.effect) as effect:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = pool.map(self.store.apply, (digest, digest))
            self.now = 500
            self.assertEqual(self.store.apply(digest), first)
            self.assertEqual(effect.call_count, 2)
        self.assertEqual(first, second)
        self.assertEqual(first['state'], 'verified')
        self.assertEqual({entry.name for entry in self.markers.iterdir()}, {'one', 'two'})

    def test_crash_after_effect_recovers_without_publishing_twice(self):
        digest = self.prepare('one', 'two')
        self.approve(digest)
        effect = self.store.executor.effect

        def interrupted(step, token):
            effect(step, token)
            raise Crash()

        with patch.object(self.store.executor, 'effect', side_effect=interrupted), self.assertRaises(Crash):
            self.store.apply(digest)
        marker = self.markers / 'one'
        inode = marker.stat().st_ino
        with patch.object(self.store.executor, 'effect', wraps=effect) as resumed:
            self.assertEqual(self.store.apply(digest)['state'], 'verified')
            self.assertEqual([call.args[0].marker for call in resumed.call_args_list], ['two'])
        self.assertEqual(marker.stat().st_ino, inode)

    def test_crash_without_owned_marker_requires_attention(self):
        digest = self.prepare('one', 'two')
        self.approve(digest)
        with patch.object(self.store.executor, 'effect', side_effect=Crash), self.assertRaises(Crash):
            self.store.apply(digest)
        receipt = self.store.apply(digest)
        self.assertEqual(receipt['state'], 'needs-attention')
        self.assertFalse(self.markers.exists())
        self.assertEqual(self.store.apply(digest), receipt)

    def test_known_failure_before_publication_is_retryable(self):
        digest = self.prepare('one')
        self.approve(digest)
        with patch.object(self.store.executor, 'effect', side_effect=EffectNotStarted('fixture')):
            self.assertEqual(self.store.apply(digest)['state'], 'retryable')
        self.assertFalse(self.markers.exists())
        self.assertEqual(self.store.apply(digest)['state'], 'verified')

    def test_sync_failure_retries_verification_without_repeating_effect(self):
        digest = self.prepare('one')
        self.approve(digest)
        with patch.object(self.store.executor, 'sync', side_effect=OSError):
            self.assertEqual(self.store.apply(digest)['state'], 'retryable')
        with patch.object(self.store.executor, 'effect', side_effect=AssertionError):
            self.assertEqual(self.store.apply(digest)['state'], 'verified')

    def test_foreign_owner_is_preserved_after_partial_apply(self):
        digest = self.prepare('one', 'two')
        self.approve(digest)

        def changed(step, token):
            self.markers.mkdir()
            (self.markers / step.marker).write_text('foreign owner')
            raise Crash()

        with patch.object(self.store.executor, 'effect', side_effect=changed), self.assertRaises(Crash):
            self.store.apply(digest)
        result = self.store.apply(digest)
        self.assertEqual(result['state'], 'needs-attention')
        self.assertEqual((self.markers / 'one').read_text(), 'foreign owner')
        self.assertFalse((self.markers / 'two').exists())

    def test_expired_approval_can_verify_a_published_step_but_cannot_start_the_next(self):
        digest = self.prepare('one', 'two')
        self.approve(digest)
        effect = self.store.executor.effect

        def stop_after_publish(step, token):
            effect(step, token)
            raise Crash()

        with patch.object(self.store.executor, 'effect', side_effect=stop_after_publish), self.assertRaises(Crash):
            self.store.apply(digest)
        self.now = 121
        receipt = self.store.apply(digest)
        self.assertEqual(receipt['state'], 'needs-attention')
        self.assertEqual(receipt['steps'][0]['state'], 'verified')
        self.assertFalse((self.markers / 'two').exists())

    def test_a_document_with_a_different_digest_cannot_be_approved(self):
        digest = self.prepare('one')
        other = Plan((FixtureStep('other'),)).document()
        with sqlite3.connect(self.store.path) as db:
            db.execute('UPDATE plans SET document = ? WHERE digest = ?', (json.dumps(other), digest))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.approve(digest)
        self.assertFalse(self.markers.exists())

    def test_symbolic_link_is_foreign_and_target_is_unchanged(self):
        digest = self.prepare('one')
        self.approve(digest)
        original = self.root / 'original'
        original.write_text('unchanged')
        self.markers.mkdir()
        (self.markers / 'one').symlink_to(original)
        self.assertEqual(self.store.apply(digest)['state'], 'stale')
        self.assertEqual(original.read_text(), 'unchanged')

    def test_snapshot_is_consistent_and_independent(self):
        digest = self.prepare('one')
        self.approve(digest)
        snapshot = self.store.snapshot()
        self.assertEqual(snapshot.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.store.apply(digest)['state'], 'verified')
        with sqlite3.connect(snapshot) as db:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertEqual(db.execute('SELECT state FROM plans').fetchone()[0], 'approved')

    def test_cli_uses_the_explicit_feature_flag(self):
        def run(*args):
            output = io.StringIO()
            with patch('sys.argv', ['agentiac', 'ops', *args]), redirect_stdout(output):
                status = command.main()
            return status, json.loads(output.getvalue())

        with patch.dict(os.environ, {mutation.STATE_ROOT: str(self.root), 'AGENTIAC_OPERATION_PLAN': '0'}):
            _, plan = run('plan', 'filesystem-fixture', 'one')
            digest = plan['digest']
            run('approve', digest, '--expires-at', str(time.time() + 60))
            with self.assertRaisesRegex(SystemExit, 'disabled'):
                run('apply', digest)
            self.assertFalse(self.markers.exists())
            with patch.dict(os.environ, {'AGENTIAC_OPERATION_PLAN': '1'}):
                code, receipt = run('apply', digest)
            self.assertEqual(code, 0)
            self.assertEqual(receipt['state'], 'verified')
            self.assertTrue(Path(run('plan', 'snapshot')[1]['snapshot']).is_file())

    def test_list_apply_requests_returns_recorded_intents(self):
        store = PlanStore(self.root)
        plan = store.prepare(['req-one'])
        store.approve(plan['digest'], actor='alice', expires_at=time.time() + 60)
        preview = store.read_preview(plan['digest'])
        from uuid import uuid4
        req_id = store.request_apply(plan['digest'], actor='bob',
                                     expected_revision=preview['revision'], request_id=str(uuid4()))
        items = store.list_apply_requests(plan['digest'])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['request_id'], req_id)
        self.assertEqual(items[0]['actor'], 'bob')
