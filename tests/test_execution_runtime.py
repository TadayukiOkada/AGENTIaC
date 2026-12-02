"""Managed lifecycle and recovery without a live agent or gateway."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from uuid import uuid4

from agentiac.execution.runtime import LaunchSpec, NativeRuntime, Observation, normalize_event


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / 'runtime'
        self.backend = Mock()
        self.spec = LaunchSpec('pi', 'pin', 'policy', 'repo', 'configuration')
        self.key = str(uuid4())

    def runtime(self):
        return NativeRuntime(self.root, self.backend, enabled=True)

    def test_lost_receipt_does_not_spawn_again_after_restart(self):
        self.backend.launch.side_effect = TimeoutError
        self.backend.inspect.return_value = Observation('unknown')
        self.assertEqual(self.runtime().start(self.spec, self.key).state, 'unknown')
        self.assertEqual(self.runtime().start(self.spec, self.key).state, 'unknown')
        self.backend.launch.assert_called_once()
        with self.assertRaises(ValueError):
            self.runtime().start(replace(self.spec, repo='other'), self.key)

    def test_stop_requires_exact_identity_and_confirmed_exit(self):
        self.backend.inspect.return_value = Observation('live', 'a' * 64)
        receipt = self.runtime().start(self.spec, self.key)
        self.backend.stop.return_value = None
        result = self.runtime().stop(receipt, 100)
        self.assertIsNone(result.proof)
        self.backend.inspect.return_value = Observation('exited', 'a' * 64, 0)
        self.assertEqual(self.runtime().stop(receipt, 100).proof, 'exited')
        self.backend.inspect.return_value = Observation('exited', 'b' * 64, 0)
        self.assertEqual(self.runtime().inspect(receipt).state, 'unknown')

    def test_disabled_and_unsupported(self):
        for runtime, spec in ((NativeRuntime(self.root, self.backend), self.spec),
                              (self.runtime(), replace(self.spec, harness='codex')),
                              (self.runtime(), replace(self.spec, harness='claude-code'))):
            with self.assertRaises(ValueError):
                runtime.start(spec, self.key)
        self.backend.launch.assert_not_called()

    def test_malformed_and_private_events(self):
        for line in ('[]', 'null', '{', '{"type": []}', '{"type":"message_end","message":[]}'):
            self.assertIsNone(normalize_event(line))
        self.assertEqual(normalize_event(
            '{"type":"message_end","message":{"role":"assistant","content":"private"}}'),
            {'type': 'assistant_turn'})
