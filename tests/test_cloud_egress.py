"""The broker is explicit, budgeted, and exercised with a fake provider only."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from agentiac import adapters
from agentiac.execution.contracts import RunSpecV1
from agentiac.execution.egress import Artifact, Broker, ChargeIntent, Price, Reply
from agentiac.execution.store import ExecutionStore


class BrokerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = ExecutionStore(self.root / 'execution.sqlite', clock=lambda: 100)
        self.run = self.store.submit(RunSpecV1('repo', 'a' * 40, 'profile', 'goal', 'read_only', 100),
                                     actor='actor', request_id=str(uuid4()), profile_digest='b' * 64,
                                     policy_rev='policy')
        self.payload = self.root / 'artifact'
        self.payload.write_text('{"findings":["fixture"]}')
        self.artifact = Artifact('artifact', hashlib.sha256(self.payload.read_bytes()).hexdigest(), 'evidence')
        self.price = Price('fixture', 'model', 1_000_000, 2_000_000, 200)
        self.intent = ChargeIntent(str(uuid4()), self.run.run_id, 'repo', 'a' * 40, 'actor', 'planner',
                                   'fixture', 'model', 'grant', self.artifact, 16, 160, self.price.fingerprint)
        self.grant = {'id': 'grant', 'principal': 'actor', 'provider': 'fixture', 'model_alias': 'model',
                      'purpose': 'managed_artifact', 'allowed_kinds': ['evidence'],
                      'approved_refs': ['a' * 40], 'approved_consents': [self.intent.approval_digest],
                      'policy_rev': 1, 'expires_at': '1970-01-01T00:03:20Z'}
        self.policy = {'enabled': True, 'cloud_enabled': True,
                       'limits': {'site_microunits': 4096, 'run_microunits': 4096},
                       'repos': [{'id': 'repo', 'checkout_root': str(self.root), 'tool_profile': 'read_only',
                                  'allowed_principals': ['actor'], 'cloud_grants': [self.grant]}]}
        self.calls = []

    def broker(self, reply=Reply({'findings': ['ok']}, 40, 4)):
        def exchange(body, *, credential, timeout):
            self.calls.append((body, credential, timeout))
            if isinstance(reply, Exception):
                raise reply
            return reply

        return Broker(self.store, self.root, lambda: self.policy, lambda: self.price,
                      adapters.StructuredProvider(exchange, credential='fixture-key'),
                      clock=lambda: 100, authorize_artifact=lambda intent: intent.artifact == self.artifact)

    def test_positive_and_idempotent_no_native_token(self):
        broker = self.broker()
        self.assertEqual(broker.send(self.intent).state, 'settled')
        self.assertEqual(broker.send(self.intent).charge_microunits, 48)
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn('fixture-key', str(self.calls[0][0]))
        self.assertNotIn('artifact', self.calls[0][0])

    def test_unknown_usage_preserves_reservation_and_disallows_replay(self):
        broker = self.broker(TimeoutError())
        receipt = broker.send(self.intent)
        self.assertEqual(receipt.state, 'unknown')
        self.assertGreater(receipt.reserved_microunits, 0)
        self.assertEqual(broker.send(self.intent), receipt)
        self.assertEqual(len(self.calls), 1)

    def test_tampered_artifact_denied(self):
        self.payload.write_text('{"changed": true}')
        with self.assertRaises(ValueError):
            self.broker().send(self.intent)
        self.assertEqual(self.calls, [])

    def test_parallel_reservation_obeys_both_budgets(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        second = replace(self.intent, charge_id=str(uuid4()))
        self.grant['approved_consents'].append(second.approval_digest)
        self.policy['limits'] = {'run_microunits': 600, 'site_microunits': 600}
        ready = Barrier(2, timeout=3)

        def send(intent):
            broker = self.broker(TimeoutError())
            ready.wait()
            try:
                return broker.send(intent).state
            except ValueError:
                return 'denied'

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(send, (self.intent, second)))
        self.assertCountEqual(results, ['unknown', 'denied'])
        self.assertEqual(len(self.calls), 1)

    def test_stale_policy_price_and_credential_in_payload_make_no_call(self):
        self.grant['policy_rev'] = 2
        with self.assertRaises(ValueError):
            self.broker().send(self.intent)
        self.grant['policy_rev'] = 1
        broker = self.broker()
        broker.load_price = lambda: replace(self.price, expires_at=99)
        with self.assertRaises(ValueError):
            broker.send(self.intent)
        material = b'{"findings":["fixture-key"]}'
        self.payload.write_bytes(material)
        self.artifact = replace(self.artifact, sha256=hashlib.sha256(material).hexdigest())
        intent = replace(self.intent, artifact=self.artifact)
        self.grant['approved_consents'] = [intent.approval_digest]
        with self.assertRaises(adapters.AdapterError):
            self.broker().send(intent)
        self.assertEqual(self.calls, [])

    def test_cancel_before_dispatch_releases_provably_unspent_reservation(self):
        def check(intent):
            if self.store.cloud_charge(intent.charge_id, intent_digest=intent.approval_digest):
                self.store.cancel(self.run.run_id, self.run.revision, actor='actor', request_id=str(uuid4()))
            return True

        broker = self.broker()
        broker.authorize_artifact = check
        receipt = broker.send(self.intent)
        self.assertEqual((receipt.state, receipt.charge_microunits), ('denied', 0))
        self.assertEqual(self.calls, [])

    def test_symlink_is_not_an_export(self):
        linked = self.root / 'link'
        linked.symlink_to(self.payload)
        self.artifact = replace(self.artifact, path='link')
        intent = replace(self.intent, artifact=self.artifact)
        self.grant['approved_consents'] = [intent.approval_digest]
        with self.assertRaises(OSError):
            self.broker().send(intent)
        self.assertEqual(self.calls, [])

    def test_migration_retains_v1_runs_and_v2_rejects_older_schema_guard(self):
        import sqlite3
        from agentiac.execution.store import DDL

        db = self.root / 'old.sqlite'
        with sqlite3.connect(db) as conn:
            conn.executescript(DDL)
            conn.execute('PRAGMA user_version=1')
            with sqlite3.connect(self.store.path) as current:
                row = current.execute('SELECT * FROM runs WHERE run_id=?', (self.run.run_id,)).fetchone()
            conn.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)', row)
        old = ExecutionStore(db, clock=lambda: 100)
        self.assertEqual(old.get(self.run.run_id), self.run)
        with sqlite3.connect(db) as conn:
            self.assertEqual(conn.execute('PRAGMA user_version').fetchone()[0], 1)
        old.claim_owner(self.run.run_id, owner='worker', expected_epoch=0)
        self.assertEqual(old.get(self.run.run_id).owner_epoch, 1)
        with sqlite3.connect(db) as conn:
            self.assertEqual(conn.execute('PRAGMA user_version').fetchone()[0], 2)
            self.assertIsNotNone(conn.execute("SELECT name FROM sqlite_master WHERE name='cloud_charges'").fetchone())

    def test_planner_wall_timeout_keeps_unknown_charge(self):
        from threading import Event

        invoked, release = Event(), Event()

        def held(body, *, credential, timeout):
            invoked.set()
            release.wait(2)
            return Reply({'findings': ['fixture']}, 20, 5)

        broker = self.broker()
        broker.provider = adapters.StructuredProvider(held, credential='fixture-key')
        broker.clock = lambda: 159.9
        try:
            receipt = broker.send(self.intent)
            self.assertTrue(invoked.is_set())
            self.assertEqual(receipt.state, 'unknown')
            self.assertEqual(broker.send(self.intent), receipt)
        finally:
            release.set()
