"""Managed lifecycle and recovery without a live agent or gateway."""
from dataclasses import replace
import os
import subprocess
import time
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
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
        self.assertIsNone(result.result)
        self.backend.stop.assert_called_once_with('a' * 64, 100)
        self.backend.inspect.return_value = Observation('exited', 'a' * 64, 0)
        exited = self.runtime().stop(receipt, 100)
        self.assertEqual(exited.proof, 'exited')
        self.assertEqual(exited.result.reason, 'completed')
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

    def test_resume_checks_consent_and_session_identity(self):
        self.backend.inspect.return_value = Observation('exited', 'a' * 64, 0)
        prior = self.runtime().start(self.spec, self.key)
        for spec, consent, handle in (
            (self.spec, False, prior),
            (replace(self.spec, repo='other'), True, prior),
            (replace(self.spec, pin='other'), True, prior),
            (replace(self.spec, policy='other'), True, prior),
            (self.spec, True, replace(prior, container_id='b' * 64)),
        ):
            with self.subTest(spec=spec, consent=consent, handle=handle):
                with self.assertRaises(ValueError):
                    self.runtime().resume(spec, str(uuid4()), handle, consent=consent)
        self.backend.launch.assert_called_once()
        self.runtime().resume(self.spec, str(uuid4()), prior, consent=True)
        self.assertEqual(self.backend.launch.call_args.args[2], prior.launch_id)

    def test_competing_starts_issue_one_launch(self):
        from concurrent.futures import ThreadPoolExecutor

        self.backend.inspect.return_value = Observation('unknown')
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.runtime().start(self.spec, self.key), range(8)))
        self.assertEqual(len({item.launch_id for item in results}), 1)
        self.backend.launch.assert_called_once()




@unittest.skipUnless(os.environ.get('AGENTIAC_SANDBOX_TEST') == '1', 'requires the local pinned eval image')
class DockerRuntimeTests(unittest.TestCase):
    def test_private_session_and_identity_survive_the_container_exit(self):
        from agentiac import adapters, agent_relay, agent_sandbox, declared
        from agentiac.execution.runtime import DockerBackend, PiPayload

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / 'workspace').mkdir()
        install = root / 'pi'
        install.mkdir()
        node = root / 'fixture-node'
        node.write_text("""#!/usr/bin/python3
import pathlib
import sys
session = pathlib.Path('/state/native.jsonl')
with session.open('a') as out:
    if out.tell() == 0:
        out.write('{"type":"session","id":"fixture"}\\n')
    assert 'PRIVATE INPUT' in sys.stdin.read()
    out.write('{"type":"message_end","message":{"role":"assistant","content":"private"}}\\n')
print('{"type":"message_end","message":{"role":"assistant","content":"private"}}')
""")
        node.chmod(0o755)
        image = subprocess.check_output([*agent_sandbox.DOCKER, 'image', 'inspect', '--format',
                                         '{{.Id}}', declared.resource('eval:baseline')],
                                        text=True, timeout=10).strip()
        alias = 'fixture'
        model = {'id': alias, 'contextWindow': 4096}
        request = adapters.RunRequest('fixture', {'image': image, 'alias': alias, 'timeout_s': 10,
                                                   'model': model}, {'issue': 'PRIVATE INPUT'}, root, '')
        launch = LaunchSpec('pi', adapters.tree_digest(install), 'policy', 'repo', 'configuration',
                            PiPayload(request, agent_relay.Profile(64), 'fixture-key'))
        backend = DockerBackend(root / 'inputs')
        runtime = NativeRuntime(root / 'ledger', backend, enabled=True)
        pi = adapters.adapter('pi')
        with patch.object(pi, 'require_installed', return_value=node), \
                patch.object(adapters, 'node_binary', return_value=node), \
                patch.object(adapters, 'PI_TREE', install), \
                patch.object(agent_sandbox, '_local_alias', return_value=True), \
                patch.object(declared, 'gateway_url', return_value='http://127.0.0.1:9'):
            keys = [str(uuid4()), str(uuid4())]
            previous = None
            for key in keys:
                self.addCleanup(self._remove_created_container, runtime, backend, key)
                if previous is None:
                    receipt = runtime.start(launch, key)
                else:
                    receipt = runtime.resume(launch, key, previous, consent=True)
                end = time.monotonic() + 12
                while receipt.proof is None and time.monotonic() < end:
                    time.sleep(0.1)
                    receipt = runtime.inspect(key)
                self.assertEqual(receipt.proof, 'exited')
                self.assertEqual(receipt.exit_code, 0)
                events = runtime.events(receipt)
                self.assertEqual([item['type'] for item in events], ['assistant_turn'])
                self.assertNotIn('private', str(events))
                self.assertEqual(runtime.events(receipt, events[0]['cursor']), ())
                previous = receipt
            session = backend.root / previous.launch_id / 'session.jsonl'
            self.assertEqual(len(session.read_text().splitlines()), 3)

    @staticmethod
    def _remove_created_container(runtime, backend, key):
        receipt = runtime.inspect(key)
        if receipt and receipt.container_id:
            backend._docker('container', 'rm', '-f', receipt.container_id)
