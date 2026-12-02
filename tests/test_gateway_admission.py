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
