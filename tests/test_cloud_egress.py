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
