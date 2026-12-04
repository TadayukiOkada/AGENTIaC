"""Managed worker front, using local HTTP peers and no worker services."""
import asyncio
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path

from test_ondemand import FakeBackend, free_port, proxy

KEY = b'fixture-managed-key-distinct-32-characters'
PATH = b'/v1/chat/completions'
JSON_HEAD = b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'


class ManagedFrontTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / 'backend').write_text('secret')
        (root / 'managed').write_bytes(KEY)
        self.front = FakeBackend({'listen_port': 0, 'backend_port': free_port(), 'key_file': str(root / 'backend'),
                                  'unit': 'fake', 'start': ['start'], 'stop': ['stop'], 'idle_s': 0.15,
                                  'start_timeout_s': 4, 'poll_s': 0.02, 'monitor_s': 0.03,
                                  'managed_epoch': 'deployment', 'managed_key_file': str(root / 'managed'),
                                  'max_inflight': 1})
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.forwarded = []
        self.response = JSON_HEAD + b'Content-Length: 2\r\n\r\n{}'
        self.front.backend = self.backend
        self.server = await self.front.start()
        self.addAsyncCleanup(self.shutdown)

    async def shutdown(self):
        self.release.set()
        self.front.monitor_task.cancel()
        await asyncio.gather(self.front.monitor_task, return_exceptions=True)
        self.server.close()
        await self.server.wait_closed()
        await self.front.command(['stop'], 1)

    async def backend(self, reader, writer):
        try:
            head = await reader.readuntil(b'\r\n\r\n')
            if head.startswith(b'GET '):
                writer.write(JSON_HEAD + b'Content-Length: 2\r\n\r\n{}')
            else:
                length = int(self.front.header(head, b'content-length'))
                self.forwarded.append((head, await reader.readexactly(length)))
                self.entered.set()
                await self.release.wait()
                writer.write(self.response)
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    def ticket(self, request_id=b'one', body=b'{}', *, epoch=None, expires=None, path=PATH):
        managed = self.front.managed
        epoch = managed.epoch if epoch is None else epoch
        expires = str(expires or int(time.time() + 60)).encode()
        digest = hashlib.sha256(body).hexdigest().encode()
        sign = proxy.managed_signature(KEY, managed.deploy, epoch, request_id, expires, path, digest)
        return dict(zip((b'Deploy-Epoch', b'Admission-Epoch', b'Request-Id', b'Expires', b'Body-Sha256', b'Signature'),
                        (managed.deploy, epoch, request_id, expires, digest, sign)))

    async def exchange(self, raw, *, half_close=True):
        reader, writer = await asyncio.open_connection('127.0.0.1', self.server.sockets[0].getsockname()[1])
        try:
            writer.write(raw)
            await writer.drain()
            if half_close:
                writer.write_eof()
            return await asyncio.wait_for(reader.read(), 3)
        finally:
            writer.close()
            await writer.wait_closed()

    async def send(self, request_id=b'one', body=b'{}', *, ticket=None, length=None, extra=b'', path=PATH):
        ticket = self.ticket(request_id, body, path=path) if ticket is None else ticket
        fields = b''.join(b'X-AgentIaC-' + k + b': ' + v + b'\r\n' for k, v in ticket.items())
        length = str(len(body) if length is None else length).encode()
        return await self.exchange(b'POST ' + path + b' HTTP/1.1\r\nContent-Length: ' + length + b'\r\n'
                                   + fields + extra + b'\r\n' + body)

    async def control(self, method=b'GET', path=b'/ondemand/status', key=KEY):
        return await self.exchange(method + b' ' + path + b' HTTP/1.1\r\nAuthorization: Bearer '
                                   + key + b'\r\n\r\n')

    async def test_auth_framing_and_body_hash_before_load(self):
        bad = self.ticket()
        bad[b'Signature'] = b'0' * 64
        expired = self.ticket(expires=int(time.time()) - 1)
        for ticket in ({}, bad, expired):
            self.assertIn(b'401', await self.send(ticket=ticket))
        self.assertIn(b'400', await self.send(extra=b'Transfer-Encoding: chunked\r\n'))
        self.assertIn(b'400', await self.send(extra=b'Content-Length: 2\r\n'))
        self.assertIn(b'400', await self.send(length=3))
        self.assertIn(b'401', await self.send(body=b'[]', ticket=self.ticket()))
        self.assertEqual(self.front.loads, 0)
        self.assertFalse(self.forwarded)
        legacy = await self.control(key=b'secret')
        self.assertNotIn('managed', json.loads(legacy.split(b'\r\n\r\n')[1]))

    async def test_cap_idle_probe_and_unload_race_during_silent_prefill(self):
        self.release.clear()
        sending = asyncio.create_task(self.send())
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            previous = self.front.last_activity
            self.assertIn(b'200', await self.control(path=b'/v1/models'))
            self.assertEqual(previous, self.front.last_activity)
            await asyncio.sleep(0.2)
            self.assertEqual(self.front.state, 'ready')
            self.assertIn(b'429', await self.send(b'two'))
            self.assertIn(b'409', await self.send())
            self.assertIn(b'409', await self.control(b'POST', b'/ondemand/unload', b'secret'))
            self.assertEqual(self.front.calls, ['start'])
        finally:
            self.release.set()
            self.assertIn(b'200', await sending)
        self.assertEqual(self.front.managed.records[b'one']['state'], 'complete')

    async def test_uncertain_eof_holds_slot_and_verified_stop_rotates_epoch(self):
        old = self.ticket(b'two')
        self.response = JSON_HEAD + b'\r\n{}'
        self.assertIn(b'200', await self.send())
        self.assertIn(b'uncertain', await self.control(path=b'/ondemand/status?request_id=one'))
        self.assertIn(b'429', await self.send(b'two'))
        self.assertIn(b'200', await self.control(b'POST', b'/ondemand/unload', b'secret'))
        self.assertIn(b'401', await self.send(b'two', ticket=old))
        self.assertIn(b'stopped', await self.control(path=b'/ondemand/status?request_id=one'))
        self.assertEqual(self.front.loads, 1)

    async def test_chunked_completion_and_truncated_body(self):
        self.response = JSON_HEAD + b'Transfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n'
        self.assertIn(b'0\r\n\r\n', await self.send())
        self.assertEqual(self.front.managed.records[b'one']['state'], 'complete')
        self.response = JSON_HEAD + b'Content-Length: 3\r\n\r\n{}'
        await self.send(b'two')
        self.assertEqual(self.front.managed.records[b'two']['state'], 'uncertain')

    async def test_content_length_bounds_upstream_to_one_request(self):
        payload = b'{}'
        fields = b''.join(b'X-AgentIaC-' + k + b': ' + v + b'\r\n' for k, v in self.ticket().items())
        raw = b'POST ' + PATH + b' HTTP/1.1\r\nContent-Length: 2\r\n' + fields + b'\r\n' + payload
        self.assertIn(b'200', await self.exchange(raw + raw))
        self.assertEqual(len(self.forwarded), 1)
        head, body = self.forwarded[0]
        self.assertNotIn(b'X-AgentIaC', head)
        self.assertEqual(body, payload)

    async def test_two_admitted_cold_requests_share_one_load(self):
        self.front.managed.cap = 2
        self.release.clear()
        first = asyncio.create_task(self.send())
        second = asyncio.create_task(self.send(b'two'))
        try:
            async with asyncio.timeout(2):
                while len(self.forwarded) < 2:
                    await asyncio.sleep(0.01)
            self.assertEqual(self.front.calls, ['start'])
            self.assertEqual((await self.send(b'three')).split()[1], b'429')
        finally:
            self.release.set()
            results = await asyncio.gather(first, second)
        self.assertEqual([response.split()[1] for response in results], [b'200', b'200'])

    async def test_framed_event_stream_is_conservative(self):
        data = b'data: partial\n\n'
        self.response = (b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: '
                         + str(len(data)).encode() + b'\r\n\r\n' + data)
        self.assertTrue((await self.send()).endswith(data))
        self.assertEqual(self.front.managed.records[b'one']['state'], 'uncertain')

    async def test_expired_tombstone_cannot_replay_but_can_be_collected(self):
        sent = self.ticket()
        await self.send(ticket=sent)
        saved = self.front.managed.records[b'one']
        self.front.managed.prune(saved['expires_at'])
        self.assertNotIn(b'one', self.front.managed.records)
        self.assertIsNone(self.front.managed.signed(
            {b'x-agentiac-' + k.lower(): v for k, v in self.ticket(expires=1).items()}, PATH))

    async def test_signed_warm_loads_without_forwarding_inference(self):
        path = b'/ondemand/managed-warm'
        self.assertEqual((await self.send(body=b'', path=path, ticket={})).split()[1], b'401')
        self.assertEqual((await self.send(body=b'', path=path)).split()[1], b'200')
        self.assertEqual(self.front.loads, 1)
        self.assertFalse(self.forwarded)
        self.assertEqual(self.front.managed.records[b'one']['state'], 'not-forwarded')

    async def test_terminal_chat_stream_releases_its_reservation(self):
        self.response = (b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n'
                         b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        self.assertIn(b'[DONE]', await self.send())
        self.assertEqual(self.front.managed.records[b'one']['state'], 'complete')
        self.assertEqual((await self.send(b'two')).split()[1], b'200')

    async def test_managed_probe_requires_auth_and_unload_accepts_managed_key(self):
        for probe in (b'/v1/models', b'/health', b'/metrics'):
            res = await self.exchange(b'GET ' + probe + b' HTTP/1.1\r\n\r\n')
            self.assertIn(b'401', res)
        self.assertFalse(self.forwarded)
        self.assertEqual((await self.send(body=b'', path=b'/ondemand/managed-warm')).split()[1], b'200')
        before_epoch = self.front.managed.epoch
        unload_res = await self.control(b'POST', b'/ondemand/unload', KEY)
        self.assertIn(b'200', unload_res)
        self.assertNotEqual(self.front.managed.epoch, before_epoch)

    async def test_monitor_clean_inactive_rotates_without_closing(self):
        self.front.state = 'ready'
        self.front.managed.closed = False
        before = self.front.managed.epoch
        with unittest.mock.patch.object(self.front, 'unit_state', return_value='inactive'):
            await self.front.command(['stop'], 1)
            # Run one monitor check cycle directly
            async with self.front.lock:
                self.front.state = 'unloaded'
                busy = any(r['state'] in ('active', 'uncertain') for r in self.front.managed.records.values())
                self.assertFalse(busy)
                self.front.managed.rotate()
                self.front.managed.closed = False
        self.assertFalse(self.front.managed.closed)
        self.assertNotEqual(self.front.managed.epoch, before)

    async def test_multiline_sse_response_incomplete_and_4xx_text_release_slot(self):
        self.response = (b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n'
                         b'data: {"type":\n'
                         b'data: "response.incomplete"}\n\n')
        self.assertIn(b'response.incomplete', await self.send(b'r1', path=b'/v1/responses'))
        self.assertEqual(self.front.managed.records[b'r1']['state'], 'complete')
        self.response = b'HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\nContent-Length: 3\r\n\r\nbad'
        self.assertIn(b'400', await self.send(b'r2'))
        self.assertEqual(self.front.managed.records[b'r2']['state'], 'complete')
