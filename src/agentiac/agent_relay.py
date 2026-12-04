"""A per-launch, local-only inference relay on a private Unix socket."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import hmac
import http.client
from http.server import BaseHTTPRequestHandler
import ipaddress
import json
from pathlib import Path
import secrets
import socket
import socketserver
import threading
import time
from urllib.parse import urlsplit

LIMIT_FIELDS = {
    '/v1/chat/completions': ('max_tokens', 'max_completion_tokens'),
    '/v1/messages': ('max_tokens',),
    '/v1/messages/count_tokens': (),
    '/v1/responses': ('max_output_tokens',),
}
COMMON = {'model', 'stream', 'tools', 'tool_choice', 'temperature', 'top_p', 'metadata'}
INPUT_FIELDS = {
    '/v1/chat/completions': COMMON | {'messages', 'n', 'stop', 'frequency_penalty', 'presence_penalty', 'seed',
                                      'parallel_tool_calls', 'reasoning_effort', 'stream_options', 'response_format',
                                      'store', 'user', 'top_logprobs', 'logprobs'},
    '/v1/messages': COMMON | {'messages', 'system', 'stop_sequences', 'top_k', 'thinking', 'output_config',
                              'service_tier'},
    '/v1/messages/count_tokens': {'model', 'messages', 'system', 'tools', 'tool_choice', 'thinking'},
    '/v1/responses': COMMON | {'input', 'instructions', 'reasoning', 'include', 'store', 'parallel_tool_calls',
                               'text', 'truncation', 'prompt_cache_key', 'service_tier', 'user', 'client_metadata'},
}
TEXT_TYPES = {'text', 'input_text', 'output_text', 'refusal', 'thinking', 'redacted_thinking',
              'message', 'tool_use', 'tool_result', 'function_call', 'function_call_output',
              'custom_tool_call', 'custom_tool_call_output', 'reasoning', 'summary_text'}


class Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Profile:
    max_output_tokens: int
    request_bytes: int = 1024 * 1024
    response_bytes: int = 8 * 1024 * 1024
    timeout_s: int = 120
    max_requests: int = 100
    max_parallel: int = 2

    def __post_init__(self):
        limits = {'max_output_tokens': 131072, 'request_bytes': 4 * 1024 * 1024,
                  'response_bytes': 32 * 1024 * 1024, 'timeout_s': 900,
                  'max_requests': 1000, 'max_parallel': 8}
        for field, maximum in limits.items():
            value = getattr(self, field)
            if type(value) is not int or not 0 < value <= maximum:
                raise ValueError(f'{field} must be between 1 and {maximum}')


def origin(url):
    """Only literal loopback HTTP origins; HTTPConnection does not follow redirects."""
    parsed = urlsplit(url)
    if (parsed.scheme != 'http' or not parsed.hostname or not parsed.port
            or parsed.username is not None or parsed.password is not None
            or parsed.path or parsed.query or parsed.fragment
            or not ipaddress.ip_address(parsed.hostname).is_loopback):
        raise ValueError('the gateway must be a literal loopback HTTP origin')
    return parsed.hostname, parsed.port


def _text_only(value, depth=0):
    if depth > 16:
        return False
    if isinstance(value, str) or value is None:
        return True
    if isinstance(value, list):
        return all(_text_only(item, depth + 1) for item in value)
    if not isinstance(value, dict):
        return False
    if 'type' in value and (not isinstance(value['type'], str) or value['type'] not in TEXT_TYPES):
        return False
    if set(value) & {'image_url', 'file_url', 'file_id', 'source', 'input_audio', 'audio_url'}:
        return False
    # Tool arguments are transport data. Only protocol text/media-bearing fields recurse.
    return all(_text_only(value[key], depth + 1) for key in ('content', 'output', 'summary') if key in value)


def _tools_only(tools, path):
    return isinstance(tools, list) and all(
        isinstance(tool, dict) and (
            tool.get('type') in ('function', 'custom') if path != '/v1/messages' and
            path != '/v1/messages/count_tokens' else
            tool.get('type') in (None, 'custom') and isinstance(tool.get('name'), str)
        ) for tool in tools
    )


def payload(path, body, alias, profile):
    if not isinstance(body, dict) or body.get('model') != alias:
        raise Refused(403, 'model alias is outside this session')
    fields = LIMIT_FIELDS[path]
    if set(body) - INPUT_FIELDS[path] - set(fields):
        raise Refused(400, 'unsupported inference parameter')
    if ('stream' in body and type(body['stream']) is not bool
            or 'n' in body and (type(body['n']) is not int or body['n'] != 1)
            or 'store' in body and body['store'] is not False):
        raise Refused(400, 'unsupported inference setting')
    if any(not _text_only(body.get(name)) for name in ('messages', 'input', 'system')):
        raise Refused(400, 'only text and client tool content is permitted')
    if 'tools' in body and not _tools_only(body['tools'], path):
        raise Refused(400, 'only client tools are permitted')
    specified = [name for name in fields if name in body]
    if len(specified) > 1 or any(type(body[name]) is not int or not 0 < body[name] <= profile.max_output_tokens
                                 for name in specified):
        raise Refused(400, 'output limit exceeds the session profile')
    result = {key: value for key, value in body.items() if key not in ('client_metadata', 'metadata', 'user')}
    if fields and not specified:
        result[fields[0]] = profile.max_output_tokens
    return result


class Session:
    def __init__(self, session_id, alias, paths, ttl_s, profile, upstream, gateway_key):
        if (not session_id or not alias or not paths or not set(paths) <= LIMIT_FIELDS.keys()
                or type(ttl_s) is not int or not 0 < ttl_s <= 3600 or not isinstance(profile, Profile)
                or not isinstance(gateway_key, str) or not gateway_key or '\r' in gateway_key or '\n' in gateway_key):
            raise ValueError('invalid managed relay registration')
        self.session_id, self.alias, self.paths = session_id, alias, frozenset(paths)
        self.profile = profile
        self.host, self.port = origin(upstream)
        self.gateway_key = gateway_key
        self.token = secrets.token_urlsafe(32)
        self.expires = time.monotonic() + ttl_s
        self.remaining = profile.max_requests
        self.active = {}
        self.closed = False
        self.lock = threading.Lock()

    def authorize(self, token, path):
        if not isinstance(token, str) or not hmac.compare_digest(token.encode(), self.token.encode()):
            raise Refused(401, 'invalid session token')
        self.check_live()
        if path not in self.paths:
            raise Refused(403, 'route is outside this session')

    def check_live(self):
        if self.closed or time.monotonic() >= self.expires:
            raise Refused(403, 'session expired or revoked')

    @contextmanager
    def upstream(self):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.profile.timeout_s)
        with self.lock:
            self.check_live()
            if self.remaining <= 0 or len(self.active) >= self.profile.max_parallel:
                raise Refused(429, 'inference budget exhausted')
            self.remaining -= 1
            self.active[connection] = None
        try:
            yield connection
        finally:
            with self.lock:
                self.active.pop(connection, None)
            connection.close()

    def bind_transport(self, connection):
        with self.lock:
            self.check_live()
            self.active[connection] = connection.sock
            return connection.sock

    def revoke(self):
        with self.lock:
            self.closed = True
            for transport in self.active.values():
                if transport is not None:
                    _interrupt(transport)


def _interrupt(transport):
    with suppress(OSError):
        transport.shutdown(socket.SHUT_RDWR)


def _graceful_close(sock):
    with suppress(OSError):
        sock.shutdown(socket.SHUT_WR)
    with suppress(OSError):
        sock.settimeout(0.1)
        remaining = 65536
        while remaining > 0:
            chunk = sock.recv(min(4096, remaining))
            if not chunk:
                break
            remaining -= len(chunk)


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, session):
        self.session = session
        self.slots = threading.BoundedSemaphore(session.profile.max_parallel + 2)
        super().__init__(str(path), _Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            request.settimeout(1)
            with suppress(OSError):
                request.sendall(b'HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            _graceful_close(request)
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, request, address):
        # Request contents and credentials stay out of server logs.
        pass


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        self.request.settimeout(min(15, self.server.session.profile.timeout_s))
        super().setup()

    def log_message(self, format, *args):
        pass

    def _reply(self, status, message):
        content = json.dumps({'error': {'message': message}}).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(content)
        with suppress(OSError):
            self.wfile.flush()
        _graceful_close(self.request)

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        self._reply(code, 'invalid relay request')

    def _token(self):
        auth = self.headers.get_all('Authorization', [])
        keys = self.headers.get_all('X-API-Key', [])
        if len(auth) > 1 or len(keys) > 1 or auth and not auth[0].startswith('Bearer '):
            raise Refused(401, 'invalid session token')
        if auth and keys and auth[0][7:] != keys[0]:
            raise Refused(401, 'invalid session token')
        return auth[0][7:] if auth else keys[0] if keys else None

    def do_POST(self):
        self.close_connection = True
        session = self.server.session
        response_started, alarm = False, None
        path = '/v1/messages' if self.path == '/v1/messages?beta=true' else self.path
        try:
            session.authorize(self._token(), path)
            lengths = self.headers.get_all('Content-Length', [])
            if ('Transfer-Encoding' in self.headers or len(lengths) != 1 or len(lengths[0]) > 10
                    or not lengths[0].isascii() or not lengths[0].isdecimal()
                    or self.headers.get_content_type() != 'application/json'):
                raise Refused(400, 'a JSON body with one Content-Length is required')
            size = int(lengths[0])
            if size > session.profile.request_bytes:
                raise Refused(413, 'request exceeds the session profile')
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise Refused(400, 'incomplete request body')
            body = payload(path, json.loads(raw), session.alias, session.profile)
            deadline = min(session.expires, time.monotonic() + session.profile.timeout_s)
            with session.upstream() as upstream:
                headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {session.gateway_key}',
                           'Accept-Encoding': 'identity'}
                if path.startswith('/v1/messages'):
                    headers['anthropic-version'] = '2023-06-01'
                upstream.connect()
                transport = session.bind_transport(upstream)
                left = max(0.001, deadline - time.monotonic())
                transport.settimeout(left)
                alarm = threading.Timer(left, _interrupt, args=(transport,))
                alarm.daemon = True
                alarm.start()
                upstream.request('POST', path, body=json.dumps(body, allow_nan=False), headers=headers)
                with upstream.getresponse() as response:
                    if not 200 <= response.status < 300:
                        raise Refused(response.status if 400 <= response.status < 500 else 502,
                                      'configured gateway rejected the request')
                    response_started = True
                    self.send_response(response.status)
                    content_type = response.headers.get_content_type()
                    self.send_header('Content-Type', 'text/event-stream' if content_type == 'text/event-stream'
                                     else 'application/json')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    remaining = session.profile.response_bytes
                    while True:
                        session.check_live()
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise TimeoutError
                        transport.settimeout(left)
                        chunk = response.read1(min(16384, remaining + 1))
                        if not chunk:
                            break
                        if len(chunk) > remaining:
                            raise Refused(502, 'gateway response exceeds the session profile')
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
        except (ValueError, TypeError, RecursionError):
            if not response_started:
                with suppress(OSError):
                    self._reply(400, 'invalid inference body')
        except Refused as error:
            if not response_started:
                with suppress(OSError):
                    self._reply(error.status, str(error))
        except (OSError, http.client.HTTPException):
            if not response_started:
                with suppress(OSError):
                    self._reply(504, 'gateway unavailable within the session deadline')
        finally:
            if alarm is not None:
                alarm.cancel()


@contextmanager
def serve(socket_path, session):
    """Start a private relay. Its containing directory is private to the controller."""
    path = Path(socket_path)
    with _Server(path, session) as server:
        try:
            path.chmod(0o666)  # only the sandbox bind and the controller's private directory expose this inode
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
            thread.start()
            try:
                yield session
            finally:
                session.revoke()
                server.shutdown()
                thread.join()
        finally:
            path.unlink(missing_ok=True)
