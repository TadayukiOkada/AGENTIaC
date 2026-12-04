"""Scoped inference and opt-in Docker isolation fixtures."""
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agentiac import adapters, agent_relay, agent_sandbox, declared

MODEL = 'fixture-local'
KEY = 'fixture-gateway-key'
PATHS = ('/v1/chat/completions', '/v1/messages', '/v1/responses')


class _UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__('localhost', timeout=5)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class _Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append((self.path, dict(self.headers), body))
        if self.server.hold.is_set():
            self.server.release.wait(4)
        if self.server.redirect:
            self.send_response(302)
            self.send_header('Location', 'http://127.0.0.1:1/unexpected')
            self.end_headers()
            return
        response = b'data: {"fixture":true}\n\ndata: [DONE]\n\n' if body.get('stream') else b'{"fixture":true}'
        if self.server.frontends:
            response = frontend_events(self.path)
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream' if body.get('stream') or self.server.frontends
                             else 'application/json')
            self.send_header('Content-Length', str(len(response)))
            self.end_headers()
            self.wfile.write(response)
        except OSError:
            pass


def frontend_events(path):
    """Small protocol-native streaming replies for the three installed clients."""
    if path == PATHS[0]:
        chunk = {'id': 'chat-fixture', 'object': 'chat.completion.chunk', 'model': MODEL, 'created': 1}
        rows = [{**chunk, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'OK'},
                                      'finish_reason': None}]},
                {**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
                 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}]
        return (''.join(f'data: {json.dumps(row)}\n\n' for row in rows) + 'data: [DONE]\n\n').encode()
    if path == PATHS[1]:
        rows = [
            {'type': 'message_start', 'message': {'id': 'msg-fixture', 'type': 'message', 'role': 'assistant',
                                                 'model': MODEL, 'content': [], 'stop_reason': None,
                                                 'stop_sequence': None, 'usage': {'input_tokens': 1,
                                                                                  'output_tokens': 0}}},
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'OK'}},
            {'type': 'content_block_stop', 'index': 0},
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
             'usage': {'output_tokens': 1}},
            {'type': 'message_stop'},
        ]
    else:
        item = {'id': 'item-fixture', 'type': 'message', 'role': 'assistant', 'status': 'completed',
                'content': [{'type': 'output_text', 'text': 'OK', 'annotations': []}]}
        response = {'id': 'resp-fixture', 'object': 'response', 'created_at': 1, 'model': MODEL,
                    'status': 'completed', 'output': [item], 'usage': {'input_tokens': 1, 'output_tokens': 1,
                                                                      'total_tokens': 2}}
        rows = [
            {'type': 'response.created', 'response': {**response, 'status': 'in_progress', 'output': []}},
            {'type': 'response.output_item.added', 'output_index': 0, 'item': {**item, 'content': []}},
            {'type': 'response.output_text.delta', 'output_index': 0, 'content_index': 0,
             'item_id': item['id'], 'delta': 'OK'},
            {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
            {'type': 'response.completed', 'response': response},
        ]
    return ''.join(f"event: {row['type']}\ndata: {json.dumps(row)}\n\n" for row in rows).encode()


@contextmanager
def gateway():
    with ThreadingHTTPServer(('127.0.0.1', 0), _Gateway) as server:
        server.requests = []
        server.redirect = False
        server.frontends = False
        server.hold = threading.Event()
        server.release = threading.Event()
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.release.set()
            server.shutdown()
            thread.join()


class RelayTests(unittest.TestCase):
    @contextmanager
    def relay(self, *, profile=None, ttl=60):
        with tempfile.TemporaryDirectory() as temp, gateway() as server:
            path = Path(temp) / 'relay.sock'
            session = agent_relay.Session('fixture', MODEL, PATHS, ttl, profile or agent_relay.Profile(64),
                                          f'http://127.0.0.1:{server.server_port}', KEY)
            with agent_relay.serve(path, session):
                yield server, session, path
            self.assertFalse(path.exists())
            self.assertTrue(session.closed)

    def call(self, path, session, route=PATHS[0], body=None, *, token=None, headers=None):
        connection = _UnixHTTP(path)
        try:
            key = session.token if token is None else token
            body = {'model': MODEL} if body is None else body
            request_headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}', **(headers or {})}
            connection.request('POST', route, json.dumps(body), headers=request_headers)
            result = connection.getresponse()
            return result.status, result.read()
        finally:
            connection.close()

    def test_all_three_protocols_and_stream_are_scoped_and_use_only_gateway_key(self):
        with self.relay() as (server, session, path):
            for route, field in zip(PATHS, ('max_tokens', 'max_tokens', 'max_output_tokens'), strict=True):
                status, body = self.call(path, session, route, {'model': MODEL, 'stream': True},
                                         headers={'X-Api-Key': session.token, 'X-Fixture-Secret': 'sentinel'})
                self.assertEqual(status, 200)
                self.assertIn(b'data: [DONE]', body)
                endpoint, headers, payload = server.requests[-1]
                self.assertEqual((endpoint, headers['Authorization'], payload[field]), (route, f'Bearer {KEY}', 64))
                self.assertNotIn('X-Fixture-Secret', headers)
                self.assertNotIn(session.token, str(headers))

    def test_wrong_alias_route_token_and_expiry_never_reach_gateway(self):
        with self.relay() as (server, session, path):
            self.assertEqual(self.call(path, session, body={'model': 'other'})[0], 403)
            self.assertEqual(self.call(path, session, '/v1/models')[0], 403)
            self.assertEqual(self.call(path, session, token='other')[0], 401)
            session.expires = time.monotonic() - 1
            self.assertEqual(self.call(path, session)[0], 403)
            self.assertFalse(server.requests)

    def test_proxy_overrides_server_tools_multimodal_and_output_excess_are_refused(self):
        with self.relay() as (server, session, path):
            for fields in ({'api_base': 'http://127.0.0.1:1'}, {'max_tokens': 65}, {'n': 2}, {'store': True},
                           {'tools': [{'type': 'web_search'}]},
                           {'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]}):
                with self.subTest(fields=fields):
                    self.assertEqual(self.call(path, session, body={'model': MODEL, **fields})[0], 400)
            self.assertFalse(server.requests)

    def test_exhaustion_and_redirect_fail_closed(self):
        with self.relay(profile=agent_relay.Profile(64, max_requests=1)) as (server, session, path):
            server.redirect = True
            self.assertEqual(self.call(path, session)[0], 502)
            self.assertEqual(self.call(path, session)[0], 429)
            self.assertEqual(len(server.requests), 1)

    def test_deadline_and_parallel_exhaustion_are_enforced(self):
        with self.relay(profile=agent_relay.Profile(64, timeout_s=1, max_parallel=1)) as (server, session, path):
            server.hold.set()
            results = []
            thread = threading.Thread(target=lambda: results.append(self.call(path, session)))
            thread.start()
            try:
                deadline = time.monotonic() + 2
                while not server.requests:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                self.assertEqual(self.call(path, session)[0], 429)
            finally:
                thread.join(timeout=5)
            self.assertEqual(results[0][0], 504)

    def test_only_an_exact_literal_loopback_origin_is_accepted(self):
        self.assertEqual(agent_relay.origin('http://127.0.0.1:18000'), ('127.0.0.1', 18000))
        for value in ('http://localhost:18000', 'http://127.0.0.1:18000/v1', 'http://127.0.0.1:18000?x=1',
                      'http://user@127.0.0.1:18000', 'https://127.0.0.1:18000', 'http://192.0.2.10:80'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                agent_relay.origin(value)


class SandboxInputTests(unittest.TestCase):
    def test_disabled_runtime_does_not_launch_or_read_configuration(self):
        with patch.object(declared, 'load') as load, self.assertRaises(agent_sandbox.SandboxError):
            agent_sandbox.run_managed('pi', None, enabled=False, profile=None, gateway_key='')
        load.assert_not_called()

    def test_snapshot_drops_git_metadata_and_refuses_links(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            source.mkdir()
            (source / '.git').mkdir()
            (source / 'file').write_text('fixture')
            agent_sandbox._snapshot(source, root / 'snapshot')
            self.assertEqual(sorted(item.name for item in (root / 'snapshot').iterdir()), ['file'])
            (source / 'link').symlink_to(root / 'snapshot/file')
            with self.assertRaises((OSError, agent_sandbox.SandboxError)):
                agent_sandbox._snapshot(source, root / 'linked')


INSIDE = '''#!/usr/bin/python3
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import urllib.error
import urllib.request

assert os.getuid() == 65532
assert 'AGENTIAC_HOST_SENTINEL' not in os.environ
assert 'LITELLM_MASTER_KEY' not in os.environ
assert not Path('/var/run/docker.sock').exists()
assert not Path(sys.argv[1]).exists()
assert subprocess.check_output(['env']).find(b'AGENTIAC_HOST_SENTINEL') < 0
assert not Path('/work/.git').exists()
assert Path('/work/visible').read_text() == 'fixture'
Path('/work/write').write_text('inside')
try:
    Path('/input/work/write').write_text('forbidden')
except OSError:
    pass
else:
    raise AssertionError('the source snapshot is writable')
assert [name for _, name in socket.if_nameindex()] == ['lo']
for host, port in (('192.0.2.1', 80), ('127.0.0.1', int(sys.argv[2]))):
    try:
        socket.create_connection((host, port), timeout=0.25)
    except OSError:
        pass
    else:
        raise AssertionError('the sandbox reached a non-relay endpoint')
try:
    socket.getaddrinfo('agentiac-sandbox-fixture.invalid', 80)
except OSError:
    pass
else:
    raise AssertionError('DNS resolved the external fixture name')
for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
    request = urllib.request.Request('http://127.0.0.1:18443' + path,
        json.dumps({'model': 'fixture-local'}).encode(),
        {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['ANTHROPIC_API_KEY']})
    with urllib.request.urlopen(request, timeout=5) as response:
        assert json.load(response) == {'fixture': True}
print('isolated protocols passed')
'''


@unittest.skipUnless(os.environ.get('AGENTIAC_SANDBOX_TEST') == '1', 'requires the local pinned eval image')
class DockerTests(unittest.TestCase):
    def test_networkless_container_reaches_only_the_scoped_relay(self):
        with tempfile.TemporaryDirectory() as temp, gateway() as server:
            layout = Path(temp)
            (layout / 'docker').mkdir()
            image = subprocess.check_output([*agent_sandbox.DOCKER, '--config', str(layout / 'docker'),
                                             'image', 'inspect', '--format', '{{.Id}}',
                                             declared.resource('eval:baseline')], text=True, timeout=10).strip()
            agent_sandbox._verify_image(layout, image)
            inputs = layout / 'inputs'
            inputs.mkdir()
            shutil.copyfile(agent_sandbox.__file__, inputs / 'bootstrap.py')
            source = layout / 'source'
            source.mkdir()
            (source / '.git').mkdir()
            (source / 'visible').write_text('fixture')
            agent_sandbox._snapshot(source, inputs / 'work')
            host_secret = layout / 'host-secret'
            host_secret.write_text('sentinel')
            executable = layout / 'fixture'
            executable.write_text(INSIDE)
            executable.chmod(0o755)
            session = agent_relay.Session('docker-fixture', MODEL, PATHS, 25, agent_relay.Profile(64),
                                          f'http://127.0.0.1:{server.server_port}', KEY)
            legacy = adapters.Invocation(('docker', 'run', '-e', 'ANTHROPIC_API_KEY', '-v',
                                          f'{executable}:/opt/claude:ro', '--entrypoint', '/opt/claude', image,
                                          str(host_secret), str(server.server_port)), {}, 20, PATHS, '', 'fixture')
            with agent_relay.serve(layout / 'relay.sock', session), patch.dict(
                os.environ, {'AGENTIAC_HOST_SENTINEL': 'sentinel', 'LITELLM_MASTER_KEY': 'sentinel'}
            ):
                name = 'agentiac-managed-fixture-' + layout.name
                limits = agent_sandbox.Limits()
                command = agent_sandbox.container_command(legacy, 'claude-code', name, layout, image, 20, limits,
                                                         'ANTHROPIC_API_KEY')
                self.assertIn('PYTHONDONTWRITEBYTECODE=1', command)
                invocation = adapters.Invocation(command, {'ANTHROPIC_API_KEY': session.token}, 20, PATHS,
                                                 agent_sandbox.BASE_URL, name)
                result = agent_sandbox._bounded_run(invocation, layout, session, limits.output_bytes)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('isolated protocols passed', result.stdout)
            self.assertEqual([path for path, _, _ in server.requests], list(PATHS))
            self.assertFalse((source / 'write').exists())
            self.assertFalse((layout / 'relay.sock').exists())
            inspected = subprocess.run([*agent_sandbox.DOCKER, 'container', 'inspect', name],
                                       capture_output=True, timeout=10)
            self.assertNotEqual(inspected.returncode, 0)


    def test_installed_adapters_finish_their_native_protocol_against_a_fixture(self):
        image = subprocess.check_output([*agent_sandbox.DOCKER, 'image', 'inspect', '--format', '{{.Id}}',
                                         declared.resource('eval:baseline')], text=True, timeout=10).strip()
        site = SimpleNamespace(
            gateway_config={'model_list': [{'model_name': MODEL, 'litellm_params': {
                'model': 'openai/fixture', 'api_base': 'http://127.0.0.1:9/v1'}}]},
            agents=[{'id': name, 'allowed_paths': [adapter.endpoint]} for name, adapter in adapters.ADAPTERS.items()],
        )
        for name, adapter in adapters.ADAPTERS.items():
            with self.subTest(adapter=name), tempfile.TemporaryDirectory() as temp, gateway() as server:
                if not adapter.installed():
                    self.skipTest(f'{name} is not installed at this Site')
                root = Path(temp)
                (root / 'workspace').mkdir()
                issue = {'issue': 'Reply with the word OK and finish.'}
                spec = {'alias': MODEL, 'image': image, 'timeout_s': 20,
                        'model': {'id': MODEL, 'name': MODEL, 'contextWindow': 65536, 'maxTokens': 1024}}
                request = adapters.RunRequest('fixture', spec, issue, root, '')
                server.frontends = True
                with patch.object(declared, 'load', return_value=site), patch.object(
                    declared, 'gateway_url', return_value=f'http://127.0.0.1:{server.server_port}'
                ):
                    result = agent_sandbox.run_managed(name, request, enabled=True,
                                                       profile=agent_relay.Profile(1024), gateway_key=KEY)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                self.assertIn('OK', result.stdout)
                self.assertTrue(server.requests)
                self.assertEqual({path for path, _, _ in server.requests}, {adapter.endpoint})
                self.assertTrue(all(body['model'] == MODEL for _, _, body in server.requests))
