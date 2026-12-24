"""On-demand front: load on first request, passive probes never load, idle unload, failed loads, auth."""
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'gateway'))
from agentiac import paths  # noqa: E402
SITE = paths.root()
import identity_policy  # noqa: E402

spec = importlib.util.spec_from_file_location('ondemand_proxy', ROOT / 'scripts/ondemand-proxy.py')
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)
proxy.log = lambda event, **fields: None


class FakeBackend(proxy.OnDemand):
    """Start/stop an in-process HTTP backend instead of a systemd unit."""
    fail_start = False
    refuse = False
    health = None  # what /health answers, as (status line, body); None echoes the path like every other route

    def __init__(self, config):
        super().__init__(config)
        self.server, self.calls = None, []

    async def command(self, argv, timeout):
        self.calls.append(argv[0])
        if argv[0] == 'check':
            return (1, 'Traceback (most recent call last):\n  ...\nGPU in use by another workload (2900 MiB)') if self.refuse else (0, '')
        if argv[0] == 'start':
            if self.fail_start:
                return 1, 'host busy'
            self.server = await asyncio.start_server(self.backend, '127.0.0.1', self.config['backend_port'])
        elif self.server:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        return 0, ''

    async def unit_state(self):
        return 'active' if self.server else 'inactive'

    async def backend(self, reader, writer):
        head = await reader.readuntil(b'\r\n\r\n')
        path = head.split(b' ')[1].decode()
        status, answer = self.health if path == '/health' and self.health else (b'200 OK', {'path': path})
        body = json.dumps(answer).encode()
        writer.write(b'HTTP/1.1 %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' % (status, len(body), body))
        await writer.drain()
        writer.close()


def free_port():
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


class OnDemandTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        key_file = Path(self.directory.name) / 'api-key.env'
        key_file.write_text('LITELLM_MASTER_KEY=secret\n')
        self.ondemand = FakeBackend({'listen_port': 0, 'backend_port': free_port(), 'key_file': str(key_file),
                                     'unit': 'fake', 'start': ['start'], 'stop': ['stop'], 'idle_s': 0.4,
                                     'start_timeout_s': 5, 'poll_s': 0.05, 'monitor_s': 0.05})
        self.server = await self.ondemand.start()
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.ondemand.monitor_task.cancel()
        self.server.close()
        await self.ondemand.command(['stop'], 1)
        self.directory.cleanup()

    async def get(self, path, method='GET', key='secret', load=False):
        def call():
            headers = {'Authorization': 'Bearer ' + key} if key else {}
            if load:
                headers['X-Ondemand-Load'] = '1'
            request = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', method=method, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, json.load(error)
        return await asyncio.to_thread(call)

    async def test_first_request_loads_and_is_forwarded_but_passive_probes_never_load(self):
        for path in ('/health', '/v1/models', '/models', '/props', '/slots', '/metrics'):
            self.assertEqual(await self.get(path), (503, {'status': 'unloaded', 'ondemand': True}))
        self.assertEqual(self.ondemand.calls, [])
        self.assertEqual(await self.get('/v1/models', load=True), (200, {'path': '/v1/models'}))
        self.assertEqual((self.ondemand.state, self.ondemand.calls), ('ready', ['start']))
        self.assertEqual(await self.get('/health'), (200, {'path': '/health'}))
        self.assertEqual(await self.get('/v1/models'), (200, {'path': '/v1/models'}))

    async def test_idle_backend_is_unloaded_and_loaded_again_on_demand(self):
        await self.get('/v1/models', load=True)
        for _ in range(3):  # probes and the gateway's model polls do not count as use
            await asyncio.sleep(0.15)
            await self.get('/health')
            await self.get('/v1/models')
        await asyncio.sleep(0.3)
        self.assertEqual((self.ondemand.state, self.ondemand.calls), ('unloaded', ['start', 'stop']))
        self.assertEqual((await self.get('/v1/chat/completions', 'POST'))[0], 200)
        self.assertEqual((self.ondemand.loads, self.ondemand.unloads), (2, 1))

    async def delayed_request(self, path):
        """Hold the backend before its first response byte."""
        entered, release = asyncio.Event(), asyncio.Event()
        self.delays[path] = entered, release
        reader, writer = await asyncio.open_connection('127.0.0.1', self.port)
        self.addCleanup(writer.close)
        writer.write(f'POST {path} HTTP/1.1\r\nAuthorization: Bearer secret\r\nContent-Length: 0\r\n\r\n'.encode())
        await writer.drain()
        writer.write_eof()
        await asyncio.wait_for(entered.wait(), timeout=2)
        return reader, release

    def enable_delays(self):
        self.delays = {}
        backend_writers = set()
        command = self.ondemand.command

        async def stop_connections(argv, timeout):
            if argv[0] == 'stop':
                for writer in backend_writers:
                    writer.close()
            return await command(argv, timeout)

        async def backend(reader, writer):
            backend_writers.add(writer)
            try:
                head = await reader.readuntil(b'\r\n\r\n')
                path = head.split(b' ')[1].decode()
                if path in self.delays:
                    entered, release = self.delays[path]
                    entered.set()
                    await release.wait()
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}')
                await writer.drain()
            except (ConnectionError, OSError):
                pass
            finally:
                backend_writers.discard(writer)
                writer.close()

        self.ondemand.backend = backend
        self.ondemand.command = stop_connections

    async def assert_stops_when_idle(self):
        async with asyncio.timeout(2):
            while self.ondemand.state != 'unloaded':
                await asyncio.sleep(0.02)

    async def test_silent_prefill_stays_loaded_and_final_completion_starts_idle_timer(self):
        self.enable_delays()
        reader, release = await self.delayed_request('/slow')
        await asyncio.sleep(0.55)
        self.assertEqual(self.ondemand.state, 'ready')
        self.assertNotIn('stop', self.ondemand.calls)
        release.set()
        self.assertIn(b'200 OK', await asyncio.wait_for(reader.read(), 2))
        self.assertEqual(self.ondemand.state, 'ready')
        await self.assert_stops_when_idle()

    async def test_one_completion_does_not_unprotect_another_request(self):
        self.enable_delays()
        first, release_first = await self.delayed_request('/first')
        second, release_second = await self.delayed_request('/second')
        release_first.set()
        self.assertIn(b'200 OK', await asyncio.wait_for(first.read(), 2))
        await asyncio.sleep(0.55)
        self.assertEqual(len(self.ondemand.active_requests), 1)
        self.assertEqual(self.ondemand.state, 'ready')
        release_second.set()
        self.assertIn(b'200 OK', await asyncio.wait_for(second.read(), 2))
        await self.assert_stops_when_idle()

    async def test_expired_request_does_not_prevent_idle_unload(self):
        self.ondemand.active_timeout = 0.65
        self.enable_delays()
        reader, release = await self.delayed_request('/stalled')
        try:
            await asyncio.sleep(0.45)
            self.assertEqual(self.ondemand.state, 'ready')
            await self.assert_stops_when_idle()
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b'')
        finally:
            release.set()

    async def test_explicit_unload_closes_protected_request_immediately(self):
        self.enable_delays()
        reader, release = await self.delayed_request('/active')
        try:
            code, status = await self.get('/ondemand/unload', 'POST')
            self.assertEqual((code, status['state']), (200, 'unloaded'))
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b'')
        finally:
            release.set()

    async def test_failed_load_returns_503_cleans_up_and_does_not_retry_at_once(self):
        self.ondemand.fail_start = True
        code, body = await self.get('/v1/models', load=True)
        self.assertEqual(code, 503)
        self.assertIn('host busy', body['error']['message'])
        self.assertEqual(await self.get('/v1/models', load=True), (code, body))
        self.assertEqual(self.ondemand.calls, ['start', 'stop'])

    async def test_admission_refusal_answers_with_its_reason_and_never_starts(self):
        self.ondemand.config['check'] = ['check']
        self.ondemand.refuse = True
        code, body = await self.get('/v1/chat/completions', 'POST')
        self.assertEqual((code, body['error']['type']), (503, 'ondemand_unavailable'))
        self.assertEqual(body['error']['message'], 'on-demand load failed: admission refused: GPU in use by another workload (2900 MiB)')
        self.assertEqual(self.ondemand.calls, ['check', 'stop'])
        self.ondemand.refuse, self.ondemand.failed_at = False, None  # the owner's job ended; retry period over
        self.assertEqual((await self.get('/v1/chat/completions', 'POST'))[0], 200)
        self.assertEqual(self.ondemand.calls, ['check', 'stop', 'check', 'start'])

    async def test_backend_stopped_outside_the_front_is_loaded_again(self):
        await self.get('/v1/chat/completions', 'POST')
        await self.ondemand.command(['stop'], 1)
        self.assertEqual(await self.get('/v1/chat/completions', 'POST'), (200, {'path': '/v1/chat/completions'}))
        self.assertEqual(self.ondemand.loads, 2)

    async def test_a_server_that_lost_its_engine_is_stopped_and_loaded_again(self):
        self.ondemand.config['idle_s'] = 0
        for status in (b'200 OK', b'503 Service Unavailable'):
            with self.subTest(status):
                self.ondemand.health, self.ondemand.calls = (b'200 OK', {'loaded': True}), []
                await self.get('/v1/models', load=True)
                await asyncio.sleep(0.2)
                self.assertEqual(self.ondemand.state, 'ready')
                self.ondemand.health = status, {'loaded': False}
                await asyncio.sleep(0.3)
                self.assertEqual((self.ondemand.state, self.ondemand.calls[-1]), ('unloaded', 'stop'))
                self.ondemand.health = b'200 OK', {'loaded': True}
                self.assertEqual((await self.get('/v1/models', load=True))[0], 200)
                self.assertEqual((self.ondemand.state, self.ondemand.calls[-1]), ('ready', 'start'))
                await self.ondemand.unload('request')

    async def test_a_backend_that_only_fails_to_answer_is_not_taken_for_one_without_an_engine(self):
        self.ondemand.config['idle_s'] = 0
        await self.get('/v1/models', load=True)
        for health in ((b'503 Service Unavailable', {'status': 'busy'}), (b'200 OK', ['not an object']),
                       (b'200 OK', {'status': 'ok'})):
            with self.subTest(health):
                self.ondemand.health = health
                await asyncio.sleep(0.2)
                self.assertEqual((self.ondemand.state, self.ondemand.calls), ('ready', ['start']))

    async def test_a_request_in_flight_is_not_cut_when_the_engine_is_reported_gone(self):
        self.ondemand.config['idle_s'] = 0
        await self.get('/v1/models', load=True)
        request = object()
        self.ondemand.active_requests[request] = time.monotonic() + 60   # it may be restarting the engine
        self.ondemand.health = b'200 OK', {'loaded': False}
        await asyncio.sleep(0.2)
        self.assertEqual((self.ondemand.state, self.ondemand.calls), ('ready', ['start']))
        del self.ondemand.active_requests[request]
        await asyncio.sleep(0.3)
        self.assertEqual((self.ondemand.state, self.ondemand.calls), ('unloaded', ['start', 'stop']))

    async def test_control_endpoints_need_the_key(self):
        self.assertEqual((await self.get('/ondemand/status', key=None))[0], 401)
        self.assertEqual((await self.get('/ondemand/status', key='wrong'))[0], 401)
        code, status = await self.get('/ondemand/warm', 'POST', key='secret')
        self.assertEqual((code, status['state']), (200, 'ready'))
        code, status = await self.get('/ondemand/unload', 'POST', key='secret')
        self.assertEqual((code, status['state'], status['unloads']), (200, 'unloaded', 1))

    async def test_unauthorized_requests_cannot_load_or_keep_a_worker_alive(self):
        for path, method, load in (('/v1/chat/completions', 'POST', False), ('/v1/models', 'GET', True)):
            for key in (None, 'wrong'):
                self.assertEqual((await self.get(path, method, key=key, load=load))[0], 401)
        self.assertEqual(self.ondemand.calls, [])
        await self.get('/v1/models', load=True)
        last_activity = self.ondemand.last_activity
        self.assertEqual((await self.get('/v1/chat/completions', 'POST', key=None))[0], 401)
        self.assertEqual(self.ondemand.last_activity, last_activity)
        self.assertEqual(self.ondemand.calls, ['start'])


class OneRequestPerConnectionTests(unittest.IsolatedAsyncioTestCase):
    """A connection carries one request: a second one would bypass classification and authentication (F04)."""

    async def asyncSetUp(self):
        self.recorded = []

        async def backend(reader, writer):
            # unlike FakeBackend, this one keeps the connection open unless the head says close
            try:
                while True:
                    head = await reader.readuntil(b'\r\n\r\n')
                    length = proxy.OnDemand.header(head, b'content-length')
                    if length:
                        await reader.readexactly(int(length))
                    self.recorded.append((head.split(b'\r\n', 1)[0], head.lower()))
                    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}')
                    await writer.drain()
                    if b'connection: close' in head.lower():
                        break
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            writer.close()

        self.backend = await asyncio.start_server(backend, '127.0.0.1', 0)
        self.addCleanup(self.backend.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        key_file = Path(directory.name) / 'api-key.env'
        key_file.write_text('LITELLM_MASTER_KEY=secret\n')
        self.front = proxy.OnDemand({'listen_port': 0, 'backend_port': self.backend.sockets[0].getsockname()[1],
                                     'key_file': str(key_file), 'unit': 'fake', 'start': ['start'],
                                     'stop': ['stop'], 'idle_s': 0.4, 'start_timeout_s': 5, 'poll_s': 0.05,
                                     'monitor_s': 0.05})
        self.front.state, self.front.lock = 'ready', asyncio.Lock()
        self.server = await asyncio.start_server(self.front.handle, '127.0.0.1', 0)
        self.addCleanup(self.server.close)
        self.reader, self.writer = await asyncio.open_connection('127.0.0.1', self.server.sockets[0].getsockname()[1])
        self.addCleanup(self.writer.close)

    async def response(self):
        head = await asyncio.wait_for(self.reader.readuntil(b'\r\n\r\n'), 5)
        return head + await asyncio.wait_for(self.reader.readexactly(int(proxy.OnDemand.header(head, b'content-length'))), 5)

    POST = (b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer secret\r\n'
            b'Connection: keep-alive\r\nContent-Length: 2\r\n\r\n{}')

    async def test_the_backend_is_told_to_close(self):
        self.writer.write(self.POST)
        await self.response()
        self.assertEqual(len(self.recorded), 1)
        self.assertIn(b'connection: close', self.recorded[0][1])
        self.assertNotIn(b'keep-alive', self.recorded[0][1])

    async def test_a_second_request_on_the_connection_is_not_forwarded(self):
        self.writer.write(b'GET /health HTTP/1.1\r\nHost: x\r\n\r\n')
        await self.response()
        self.writer.write(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}')
        self.assertEqual(await asyncio.wait_for(self.reader.read(), 5), b'')
        self.assertEqual(len(self.recorded), 1)

    async def test_a_passive_request_after_an_active_one_does_not_count_as_use(self):
        self.writer.write(self.POST)
        await self.response()
        self.front.last_activity -= 1000
        self.writer.write(b'GET /health HTTP/1.1\r\nHost: x\r\n\r\n')
        await asyncio.wait_for(self.reader.read(), 5)
        self.assertGreater(time.monotonic() - self.front.last_activity, 900)

    def test_close_after_response_replaces_existing_headers(self):
        head = (b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: keep-alive, Upgrade\r\n'
                b'Keep-Alive: timeout=5\r\nContent-Length: 2\r\n\r\n')
        result = proxy.close_after_response(head)
        lines = result[:-4].split(b'\r\n')
        self.assertEqual([line for line in lines if line.lower().startswith(b'connection')], [b'Connection: close'])
        self.assertEqual(lines[:3], [b'POST /v1/chat/completions HTTP/1.1', b'Host: x', b'Content-Length: 2'])
        self.assertNotIn(b'keep-alive', result.lower())
        self.assertTrue(result.endswith(b'\r\n\r\n'))


class IdentityTests(unittest.IsolatedAsyncioTestCase):
    """What the front reports about the model it serves is what the gateway compares (IP-02, T4.1)."""

    MANIFEST = {'id': 'strata-qwen38-gyro-m-0.2.8', 'context': 131072, 'quantization': 'gyo-m'}

    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / 'api-key.env').write_text('LITELLM_MASTER_KEY=secret\n')
        self.manifest = self.root / 'backends/strata-0.2.8-qfn-gyro-m-tq2_0.json'
        self.manifest.parent.mkdir()
        self.manifest.write_text(json.dumps(self.MANIFEST) + '\n')
        self.ondemand = FakeBackend({'listen_port': 0, 'backend_port': free_port(), 'key_file': str(self.root / 'api-key.env'),
                                     'unit': 'fake', 'start': ['start'], 'stop': ['stop'], 'idle_s': 0,
                                     'start_timeout_s': 5, 'manifest_file': str(self.manifest)})
        self.server = await self.ondemand.start()
        self.addCleanup(self.server.close)
        self.addCleanup(self.ondemand.monitor_task.cancel)
        self.port = self.server.sockets[0].getsockname()[1]

    async def status(self):
        def call():
            request = urllib.request.Request(f'http://127.0.0.1:{self.port}/ondemand/status',
                                             headers={'Authorization': 'Bearer secret'})
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)
        return await asyncio.to_thread(call)

    async def test_the_status_names_the_backend_its_bytes_and_its_context(self):
        identity = (await self.status())['identity']
        self.assertEqual(identity['backend_id'], 'strata-qwen38-gyro-m-0.2.8')
        self.assertEqual(identity['manifest_hash'], hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(identity['context'], 131072)

    async def test_a_manifest_replaced_under_the_front_is_reported_as_it_is_now(self):
        # the report is read at status time, so a swapped manifest cannot be hidden by a stale claim
        self.manifest.write_text(json.dumps(self.MANIFEST | {'id': 'strata-qwen38-gyro-m'}) + '\n')
        identity = (await self.status())['identity']
        self.assertEqual(identity['backend_id'], 'strata-qwen38-gyro-m')
        self.assertNotEqual(identity['manifest_hash'], hashlib.sha256(json.dumps(self.MANIFEST).encode() + b'\n').hexdigest())

    async def test_cold_status_does_not_validate_or_load_a_receipt(self):
        self.ondemand.config['receipt_file'] = str(self.root / 'load-receipt.json')
        with patch.object(proxy.load_receipt, 'read_live') as live:
            report = await self.status()
        self.assertEqual((report['load_receipt_status'], report['load_receipt']), ('unknown', None))
        self.assertEqual(self.ondemand.calls, [])
        live.assert_not_called()

    async def test_a_start_that_serves_without_a_receipt_leaves_the_reason_in_the_log(self):
        command, reason = self.ondemand.command, 'load_receipt: ValueError: prepared weight pin mismatch'

        async def started(argv, timeout):
            code, output = await command(argv, timeout)
            return code, '{"stage": "ready"}\n' + reason if argv[0] == 'start' else output

        with patch.object(self.ondemand, 'command', started), patch.object(proxy, 'log') as log:
            await self.ondemand.ensure_ready()
        self.addAsyncCleanup(command, ['stop'], 1)
        self.assertEqual(self.ondemand.state, 'ready')
        log.assert_any_call('load_receipt_missing', reason=reason)

    async def test_restarted_front_reports_only_a_live_receipt_and_keeps_legacy_identity_separate(self):
        self.ondemand.config['receipt_file'] = str(self.root / 'load-receipt.json')
        await self.ondemand.ensure_ready()
        self.addAsyncCleanup(self.ondemand.command, ['stop'], 1)
        restarted = FakeBackend(self.ondemand.config)
        restarted.server = self.ondemand.server
        server = await restarted.start()
        self.addCleanup(server.close)
        self.addCleanup(restarted.monitor_task.cancel)
        self.port = server.sockets[0].getsockname()[1]
        receipt = {'generation': 'observed-fixture', 'context_per_request': 65536}
        with patch.object(proxy.load_receipt, 'read_live', side_effect=[receipt, receipt, None]) as live:
            first = await self.status()
            self.manifest.write_text(json.dumps(self.MANIFEST | {'context': 2048}))
            changed = await self.status()
            stale = await self.status()
        self.assertEqual(first['state'], 'ready')
        self.assertEqual(first['load_receipt_status'], 'observed')
        self.assertEqual(changed['load_receipt'], first['load_receipt'])
        self.assertNotEqual(changed['identity']['manifest_hash'], first['identity']['manifest_hash'])
        self.assertEqual(stale['load_receipt_status'], 'unknown')
        live.assert_called_with(self.ondemand.config['receipt_file'], 'fake', self.ondemand.config['backend_port'])
        self.assertEqual(restarted.calls, [])

    async def test_a_manifest_that_cannot_be_read_is_reported_as_an_error_never_as_nothing(self):
        self.manifest.unlink()
        self.assertIn('error', (await self.status())['identity'])
        self.manifest.write_text('{not json\n')
        self.assertIn('error', (await self.status())['identity'])
        self.manifest.write_text('["valid json", "not a manifest"]\n')
        self.assertIn('error', (await self.status())['identity'])

    async def test_a_front_without_a_manifest_reports_no_identity(self):
        self.ondemand.config.pop('manifest_file')
        self.assertNotIn('identity', await self.status())

    async def test_the_served_context_of_the_claim_wins_over_the_manifest(self):
        # a claim may serve a narrower window than the manifest allows; the report says what is served
        self.ondemand.config['context'] = 65536
        self.assertEqual((await self.status())['identity']['context'], 65536)

    async def test_the_report_is_what_the_gateway_expects_for_a_declared_backend(self):
        # the two sides of the comparison are built independently: this is where they must agree
        stems = [p.stem for p in sorted((SITE / 'backends').glob('*.json'))
                 if p.name != 'schema.json' and not p.name.endswith('.launch.json')]
        self.assertTrue(stems)
        for stem in stems:
            self.ondemand.config['manifest_file'] = str(SITE / 'backends' / f'{stem}.json')
            reported = (await self.status())['identity']
            expected = identity_policy.expected_identity(SITE, stem)
            with self.subTest(stem=stem):
                self.assertEqual(reported, expected)
                self.assertIsNone(identity_policy.identity_problem(expected, reported))


if __name__ == '__main__':
    unittest.main()
