"""Test terminal detection on every supported protocol and partial transport."""
import importlib.util
from pathlib import Path
import unittest

GATEWAY = Path(__file__).resolve().parents[1] / 'gateway/serving_ingress.py'
SPEC = importlib.util.spec_from_file_location('serving_ingress', GATEWAY)
ingress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ingress)


class TerminalTests(unittest.TestCase):
    def complete(self, path, wire):
        decoder = ingress.TerminalEvents(path)
        for byte in wire:
            decoder.feed(bytes((byte,)))
        return decoder.complete()

    def test_protocol_markers_across_transport_fragments(self):
        chat = b'data: {"choices":[{"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n\r\n'
        for path in ('/v1/chat/completions', '/v1/completions'):
            self.assertTrue(self.complete(path, chat))
            self.assertFalse(self.complete(path, b'data: [DONE]\n\n'))
        self.assertTrue(self.complete('/v1/messages', b'event: message_stop\ndata: {"type":"message_stop"}\n\n'))
        response = b'data: {"type":"response.completed"}\n\n'
        self.assertTrue(self.complete('/v1/responses', response))
        self.assertTrue(self.complete('/v1/responses', response + b'data: [DONE]\n\n'))

    def test_incomplete_error_or_data_after_terminal_does_not_release(self):
        completed = b'data: {"type":"response.completed"}\n\n'
        for data in (completed[:-1], b'data: {"type":"response.failed"}\n\n' + completed,
                     completed + b'data: {"type":"error"}\n\n', completed + b'event: error\n\n',
                     b'data: [DONE]\n\n'):
            self.assertFalse(self.complete('/v1/responses', data))


class SettlementTests(unittest.TestCase):
    def setUp(self):
        import yaml
        from agentiac.serving.capacity import Capacity, Request
        from agentiac.serving.policy import Policy

        fixture = GATEWAY.parents[1] / 'examples/site/infra/serving.yml'
        self.ledger = Capacity(Policy.parse(yaml.safe_load(fixture.read_text())), clock=lambda: 1)
        for name in ('request', 'next'):
            self.assertEqual(self.ledger.submit(Request(name, 'example', name, 'run', 'session',
                                                        10, 10, 1, 1)).state, 'queued')
        self.generations = {'example-endpoint': 'epoch'}
        self.reservation = self.ledger.reserve(self.generations)

    def settle(self, request='request', generation='epoch', state='complete', current='epoch'):
        status = {'managed': {'admission_epoch': current, 'receipt': {
            'request_id': request, 'admission_epoch': generation, 'state': state}}}
        return ingress.settle_reservation(self.ledger, self.reservation, status)

    def test_unmatched_or_unproven_receipts_hold_the_slot(self):
        for fields in ({'request': 'other'}, {'generation': 'stale'}, {'state': 'uncertain'},
                       {'current': 'replacement'}, {'state': 'stopped'}):
            with self.subTest(fields=fields):
                self.assertEqual(self.settle(**fields).state, 'uncertain')
                self.assertEqual(self.ledger.reserve(self.generations).state, 'waiting')
        self.assertEqual(ingress.settle_reservation(self.ledger, self.reservation, None).state, 'uncertain')
        self.assertEqual(self.settle().state, 'complete')
        self.assertEqual(self.settle().state, 'complete')
        self.assertEqual(self.ledger.reserve(self.generations).request_id, 'next')

    def test_worker_stop_proof_requires_rotation(self):
        self.assertEqual(self.settle(state='stopped').state, 'uncertain')
        self.assertEqual(self.settle(state='stopped', current='new-epoch').state, 'stopped')


class EpochTests(unittest.TestCase):
    def test_restart_requires_a_new_worker_epoch_without_active_work(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import yaml
        from agentiac.serving.policy import Policy

        fixture = GATEWAY.parents[1] / 'examples/site/infra/serving.yml'
        policy = Policy.parse(yaml.safe_load(fixture.read_text()))
        routes = {'example': ('http://127.0.0.1:19082', 'model', {})}
        workers = {'example-endpoint': {'base': 'http://127.0.0.1:19082', 'key_env': 'FIXTURE_WORKER_KEY',
                                        'deploy_epoch': 'deploy'}}
        with TemporaryDirectory() as directory, patch.dict('os.environ', {'FIXTURE_WORKER_KEY': 'fixture'}):
            path = Path(directory) / 'epochs.json'
            dispatch = ingress.Dispatch(policy, routes, workers, path)
            endpoint = 'example-endpoint'
            status = {'closed': False, 'admission_epoch': 'initial', 'requests': {'active': 0, 'uncertain': 0}}
            self.assertEqual(dispatch.admit_epoch(endpoint, status), 'initial')
            restarted = ingress.Dispatch(policy, routes, workers, path)
            self.assertIsNone(restarted.admit_epoch(endpoint, status))
            status['admission_epoch'] = 'rotated'
            status['requests']['active'] = 1
            self.assertIsNone(restarted.admit_epoch(endpoint, status))
            status['requests']['active'] = 0
            self.assertEqual(restarted.admit_epoch(endpoint, status), 'rotated')
