#!/usr/bin/env python3
"""On-demand front for one inference backend: load on the first request, unload when idle.

Runs on the worker and listens on the API port the control tunnel forwards to;
the backend serves on an internal loopback port. A request that arrives while
the backend is unloaded runs the optional admission check (host memory, GPU in
use; a refusal is answered 503 with its reason), the start command, waits for
the backend's /health and is then forwarded. When no byte has passed in either direction for idle_s
seconds (0 = never) the stop command unloads it, once no active request is
within its `active_timeout_s` protection window (default 3600 seconds).
A backend stopped from outside
(release, RuntimeMaxSec, crash) is noticed and loaded again on the next request. So is a server that outlives its
engine: when its /health says `loaded: false` after it was ready, and no request is in flight, the front stops it.

Passive requests neither load the model nor keep it loaded: GET /health and the
metadata GETs (/v1/models, /models, /props, /slots, /metrics), which the gateway
polls every 5-10 min, answer 503 unless the backend is ready (then the
backend answers). A metadata GET with X-Ondemand-Load: 1 (the gateway's
pre-call check) counts as use. Local endpoints: GET /ondemand/status, POST
/ondemand/warm (load now, wait until ready) and POST /ondemand/unload need the
backend's API key. With an identity config (manifest_file) the status also reports
what this front serves — backend id, manifest sha256, context, read from the
manifest file on this worker — so the gateway can refuse an alias whose declaration
no longer matches the loaded backend (IP-02, T4.1). A connection carries one request:
the head is forwarded with `Connection: close`, so the backend closes after its response and a second
request on the same connection is never forwarded uninspected. Bodies are forwarded as bytes
and never logged. Standard
library only (worker python3 >= 3.10).

Managed mode requires a deploy epoch and a distinct key file. The worker
publishes a process admission epoch through authenticated status. Request
tickets sign the epoch, ID, expiry, path and SHA-256 of the exact body.
Fully framed JSON and explicit protocol terminal events can release slots.
Ambiguous endings retain capacity until a verified stop.
"""
import argparse
import asyncio
import hashlib
import hmac
import http.client
import json
import math
import re
import secrets
from pathlib import Path
import time
import urllib.error
import urllib.request

try:
    import load_receipt
except ModuleNotFoundError:
    from agentiac import load_receipt

DEFAULT_ACTIVE_TIMEOUT_S = 3600
LIMIT = 2**20
METADATA = {'/v1/models', '/models', '/props', '/slots', '/metrics'}
REASONS = {200: 'OK', 400: 'Bad Request', 401: 'Unauthorized', 404: 'Not Found',
           409: 'Conflict', 429: 'Too Many Requests', 502: 'Bad Gateway', 503: 'Service Unavailable'}
MANAGED_WARM = b'/ondemand/managed-warm'
MANAGED_PATHS = {b'/v1/chat/completions', b'/v1/completions', b'/v1/messages', b'/v1/responses'}
MANAGED_ID = re.compile(rb'[A-Za-z0-9_-]{1,128}')
HEX256 = re.compile(rb'[a-f0-9]{64}')
MAX_TICKET_TTL_S = 300
MAX_RECEIPTS = 4096


def field_map(lines):
    fields = {}
    for line in lines:
        key, sep, value = line.partition(b':')
        key = key.lower()
        if not sep or not re.fullmatch(rb'[a-z0-9!#$%&*+.^_`|~-]+', key) or key in fields:
            raise ValueError('invalid or duplicate HTTP header')
        if any(byte < 32 and byte != 9 or byte == 127 for byte in value):
            raise ValueError('invalid HTTP header value')
        fields[key] = value.strip()
    return fields


def managed_signature(key, deploy, epoch, request_id, expires, path, digest):
    payload = b'\n'.join((b'agentiac-front-v1', deploy, epoch, request_id, expires, b'POST', path, digest))
    return hmac.new(key, payload, hashlib.sha256).hexdigest().encode()


class StreamTerminal:
    """Prove terminal protocol events without retaining response content."""
    def __init__(self, path):
        self.path = path
        self.pending = b''
        self.data = None
        self.valid = True
        self.finished = False
        self.final = False
        self.done = False

    def feed(self, data):
        if not self.valid:
            return
        lines = (self.pending + data).split(b'\n')
        self.pending = lines.pop()
        for raw in lines:
            line = raw.removesuffix(b'\r')
            if len(line) > LIMIT:
                self.valid = False
                return
            if line.startswith(b'event:') and line[6:].strip() in (b'error', b'response.failed'):
                self.valid = False
                return
            if line.startswith(b'data:'):
                if self.done:
                    self.valid = False
                    return
                chunk = line[5:].removeprefix(b' ')
                if self.data is None:
                    self.data = chunk
                else:
                    if len(self.data) + 1 + len(chunk) > LIMIT:
                        self.valid = False
                        return
                    self.data = self.data + b'\n' + chunk
            elif not line and self.data is not None:
                try:
                    self.event(self.data)
                except (ValueError, TypeError, AttributeError):
                    self.valid = False
                    return
                self.data = None
        if len(self.pending) > LIMIT:
            self.valid = False

    def event(self, data):
        if self.final:
            self.done = self.path == b'/v1/responses' and data == b'[DONE]'
            self.valid = self.done
            return
        if self.path in (b'/v1/chat/completions', b'/v1/completions') and data == b'[DONE]':
            self.final = self.finished
            self.done = self.finished
            self.valid = self.finished
            return
        event = json.loads(data)
        kind = event.get('type')
        if event.get('error') or kind in ('error', 'response.failed'):
            self.valid = False
        elif self.path == b'/v1/messages':
            self.final = kind == 'message_stop'
        elif self.path == b'/v1/responses':
            self.final = kind in ('response.completed', 'response.incomplete')
        else:
            choices = event.get('choices') or ()
            self.finished |= any(choice.get('finish_reason') is not None for choice in choices)

    def complete(self):
        return self.valid and self.final and not self.pending and self.data is None


class ManagedRequests:
    def __init__(self, config, backend_key):
        epoch = config.get('managed_epoch')
        cap = config.get('max_inflight', 1)
        if (not isinstance(epoch, str) or not epoch.isascii() or not MANAGED_ID.fullmatch(epoch.encode())
                or type(cap) is not int or not 1 <= cap <= 32):
            raise ValueError('managed front requires a valid deploy epoch and max_inflight in 1–32')
        key = Path(config['managed_key_file']).read_text().strip()
        if not re.fullmatch(r'[!-~]{32,256}', key) or key == backend_key:
            raise ValueError('managed front requires a distinct key of at least 32 characters')
        self.key, self.deploy, self.cap = key.encode(), epoch.encode(), cap
        self.records = {}
        self.closed = True
        self.rotate()

    def rotate(self):
        self.epoch = secrets.token_hex(24).encode()
        for record in self.records.values():
            if record['state'] == 'uncertain':
                record['state'] = 'stopped'

    def prune(self, now):
        for request_id, record in list(self.records.items()):
            if record['state'] in ('complete', 'not-forwarded', 'stopped') and record['expires_at'] <= now:
                del self.records[request_id]

    def status(self, request_id=None):
        self.prune(time.time())
        counts = {state: sum(record['state'] == state for record in self.records.values())
                  for state in ('active', 'uncertain', 'complete', 'not-forwarded', 'stopped')}
        return {'deploy_epoch': self.deploy.decode(), 'admission_epoch': self.epoch.decode(),
                'closed': self.closed, 'max_inflight': self.cap, 'requests': counts,
                'receipt': self.records.get(request_id)}

    def signed(self, fields, path):
        deploy, epoch, request_id, expires, digest, signature = (
            fields.get(b'x-agentiac-' + name, b'')
            for name in (b'deploy-epoch', b'admission-epoch', b'request-id', b'expires', b'body-sha256', b'signature'))
        if (deploy != self.deploy or epoch != self.epoch or not MANAGED_ID.fullmatch(request_id)
                or not re.fullmatch(rb'[0-9]{1,12}', expires) or not HEX256.fullmatch(digest)
                or not HEX256.fullmatch(signature)):
            return None
        expiry = int(expires)
        now = time.time()
        if not now < expiry <= now + MAX_TICKET_TTL_S:
            return None
        want = managed_signature(self.key, deploy, epoch, request_id, expires, path, digest)
        if hmac.compare_digest(want, signature):
            return request_id, expiry, epoch, digest
        return None

    def reserve(self, request_id, expires, epoch):
        now = time.time()
        self.prune(now)
        if epoch != self.epoch or now >= expires:
            return 401
        if self.closed:
            return 503
        if request_id in self.records:
            return 409
        if (sum(r['state'] in ('active', 'uncertain') for r in self.records.values()) >= self.cap
                or len(self.records) >= MAX_RECEIPTS):
            return 429
        self.records[request_id] = {'request_id': request_id.decode(), 'admission_epoch': epoch.decode(),
                                    'state': 'active', 'expires_at': expires}
        return None



def log(event, **fields):
    print(json.dumps({'event': event, **fields}), flush=True)


def read_key(path):
    """Raw key file (llama.cpp api.key) or LITELLM_MASTER_KEY=... (Strata)."""
    return Path(path).read_text().strip().split('=', 1)[-1].strip()


def last_line(output):
    """The reason a start script gives is its last line (a traceback ends with the error)."""
    lines = output.strip().splitlines()
    return lines[-1] if lines else ''


def close_after_response(head):
    """HEAD (bytes, ending in CRLF CRLF) with every Connection/Keep-Alive header replaced by `Connection: close`."""
    lines = head[:-4].split(b'\r\n')
    kept = [lines[0]] + [line for line in lines[1:]
                         if line.split(b':', 1)[0].strip().lower() not in (b'connection', b'keep-alive')]
    return b'\r\n'.join(kept + [b'Connection: close']) + b'\r\n\r\n'


class LoadError(Exception):
    pass


class OnDemand:
    def __init__(self, config):
        self.config = config
        self.key = read_key(config['key_file'])
        self.state = 'unloaded'
        self.last_activity = time.monotonic()
        self.last_error = self.failed_at = None
        self.loads = self.unloads = 0
        self.connections = set()
        self.active_timeout = config.get('active_timeout_s', DEFAULT_ACTIVE_TIMEOUT_S)
        if (type(self.active_timeout) not in (int, float)
                or not math.isfinite(self.active_timeout) or self.active_timeout <= 0):
            raise ValueError('active_timeout_s must be a finite positive number')
        self.active_requests = {}
        self.lock = None
        self.managed = ManagedRequests(config, self.key) if 'managed_epoch' in config else None

    # Backend control; tests replace these three.
    async def command(self, argv, timeout):
        process = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.STDOUT)
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            return 124, 'timeout'
        return process.returncode, output.decode(errors='replace').strip()[-300:]

    async def unit_state(self):
        _, output = await self.command(['systemctl', 'show', self.config['unit'], '-p', 'ActiveState', '--value'], 30)
        return output

    async def backend_health(self):
        """The backend's /health as (status, body); (None, {}) when it gives no usable answer."""
        def probe():
            request = urllib.request.Request(f"http://127.0.0.1:{self.config['backend_port']}/health",
                                             headers={'Authorization': 'Bearer ' + self.key})
            try:
                try:
                    with urllib.request.urlopen(request, timeout=10) as response:
                        status, raw = response.status, response.read()
                except urllib.error.HTTPError as error:
                    with error:
                        status, raw = error.code, error.read()
                body = json.loads(raw or b'{}')
            except (OSError, ValueError, http.client.HTTPException):
                return None, {}
            return (status, body) if isinstance(body, dict) else (None, {})
        return await asyncio.to_thread(probe)

    async def backend_ready(self):
        status, body = await self.backend_health()
        return status == 200 and body.get('loaded', True) is not False

    def in_flight(self):
        now = time.monotonic()
        return (any(now < deadline for deadline in self.active_requests.values())
                or bool(self.managed) and any(r['state'] == 'active' for r in self.managed.records.values()))

    async def engine_gone(self):
        """Whether a backend that was ready now says that it holds no model.

        Its server can outlive the engine process. It then lists no model, so a caller that checks the list first
        never sends the request that would start the engine again. Only an explicit `loaded: false` counts: a busy
        server may not answer in time, and a request in flight may be the one restarting the engine.
        """
        if self.state != 'ready' or self.in_flight():
            return False
        _, body = await self.backend_health()
        return body.get('loaded') is False and self.state == 'ready' and not self.in_flight()

    def touch(self):
        self.last_activity = time.monotonic()

    def status(self):
        idle, idle_for = self.config['idle_s'], time.monotonic() - self.last_activity
        report = {'state': self.state, 'idle_limit_s': idle, 'idle_for_s': round(idle_for),
                  'unload_in_s': max(0, round(idle - idle_for)) if idle and self.state == 'ready' else None,
                  'loads': self.loads, 'unloads': self.unloads, 'last_error': self.last_error}
        path = self.config.get('receipt_file')
        receipt = (load_receipt.read_live(path, self.config['unit'], self.config['backend_port'])
                   if self.state == 'ready' and path else None)
        report['load_receipt'] = receipt
        report['load_receipt_status'] = 'observed' if receipt is not None else 'unknown'
        identity = self.identity()
        if identity is not None:
            report['identity'] = identity
        return report

    def identity(self):
        """What this front serves, from the manifest file on this worker; None when nothing is configured.

        Read at status time, so a manifest replaced under the front is reported as it
        is now, not as it was at claim. A file that cannot be read or parsed is
        reported as an error: the gateway's comparison treats that as a mismatch, so
        a broken identity is never a silent pass.
        """
        path = Path(self.config['manifest_file']) if self.config.get('manifest_file') else None
        if path is None:
            return None
        try:
            raw = path.read_bytes()
            manifest = json.loads(raw)
            digest = hashlib.sha256(raw).hexdigest()
            if not isinstance(manifest, dict):
                raise ValueError('not an object')
        except (OSError, ValueError) as error:
            return {'error': f'{type(error).__name__}: {path.name}'}
        return {'backend_id': manifest.get('id', path.stem), 'manifest_hash': digest,
                'context': self.config.get('context') or manifest.get('context')}

    async def ensure_ready(self):
        if self.state == 'ready':
            return
        async with self.lock:
            if self.managed and self.managed.closed:
                raise LoadError('managed endpoint closed')
            if self.state == 'ready':
                return
            if self.failed_at is not None and time.monotonic() - self.failed_at < self.config.get('retry_after_failure_s', 60):
                raise LoadError(self.last_error)
            await self.load()

    async def load(self):
        self.state, started = 'loading', time.monotonic()
        log('loading')
        deadline = started + self.config['start_timeout_s']
        try:
            if self.config.get('check'):
                code, output = await self.command(self.config['check'], 120)
                if code:
                    raise LoadError(f'admission refused: {last_line(output)}')
            code, output = await self.command(self.config['start'], self.config['start_timeout_s'])
            if code:
                raise LoadError(f'start command exited {code}: {last_line(output)}')
            if last_line(output).startswith('load_receipt:'):  # it serves, and has no receipt to show for it
                log('load_receipt_missing', reason=last_line(output))
            while not await self.backend_ready():
                if await self.unit_state() in ('failed', 'inactive'):
                    raise LoadError(f"{self.config['unit']} stopped while loading")
                if time.monotonic() > deadline:
                    raise LoadError('backend not ready before start timeout')
                await asyncio.sleep(self.config.get('poll_s', 2))
            if self.managed and self.config.get('receipt_file'):
                while load_receipt.read_live(self.config['receipt_file'], self.config['unit'],
                                             self.config['backend_port']) is None:
                    if await self.unit_state() in ('failed', 'inactive'):
                        raise LoadError(f"{self.config['unit']} stopped while loading")
                    if time.monotonic() > deadline:
                        raise LoadError('backend load receipt not ready before start timeout')
                    await asyncio.sleep(min(0.25, self.config.get('poll_s', 2)))
        except LoadError as error:
            self.state, self.last_error, self.failed_at = 'unloaded', str(error), time.monotonic()
            log('load_failed', error=str(error), seconds=round(time.monotonic() - started, 1))
            stopped, _ = await self.command(self.config['stop'], 180)  # leave nothing half-started
            if self.managed and (stopped or await self.unit_state() != 'inactive'):
                self.managed.closed = True
            raise
        self.state, self.last_error, self.failed_at = 'ready', None, None
        self.loads += 1
        self.touch()
        log('ready', seconds=round(time.monotonic() - started, 1))

    def idle(self):
        now = time.monotonic()
        return (self.state == 'ready' and self.config['idle_s'] > 0
                and now - self.last_activity >= self.config['idle_s']
                and not any(now < deadline for deadline in self.active_requests.values())
                and not (self.managed and any(r['state'] in ('active', 'uncertain')
                                            for r in self.managed.records.values())))

    async def unload(self, reason):
        async with self.lock:
            if reason == 'idle' and not self.idle():
                return
            if reason == 'engine_gone' and not await self.engine_gone():
                return
            if self.managed:
                if any(r['state'] == 'active' for r in self.managed.records.values()):
                    return False
                self.managed.closed = True
            self.state = 'unloading'
            self.active_requests.clear()
            for writer in list(self.connections):
                writer.close()
            code, _ = await self.command(self.config['stop'], 180)
            if self.managed:
                if code or await self.unit_state() != 'inactive':
                    self.state = 'unloaded'
                    return False
                self.managed.rotate()
                self.managed.closed = False
            self.state = 'unloaded'
            self.unloads += 1
            log('unloaded', reason=reason, stop_returncode=code)
            return True

    async def monitor(self):
        while True:
            await asyncio.sleep(self.config.get('monitor_s', 15))
            if self.state != 'ready':
                continue
            if await self.unit_state() not in ('active', 'reloading'):
                async with self.lock:
                    if self.state != 'ready':
                        continue
                    state = await self.unit_state()
                    self.state = 'unloaded'
                    if self.managed:
                        busy = any(r['state'] in ('active', 'uncertain') for r in self.managed.records.values())
                        if state == 'inactive' and not busy:
                            self.managed.rotate()
                            self.managed.closed = False
                        else:
                            self.managed.closed = True
                    log('backend_gone', unit_state=state)
            elif self.idle():
                await self.unload('idle')
            elif await self.engine_gone():
                await self.unload('engine_gone')

    async def reply(self, writer, code, body):
        data = json.dumps(body).encode()
        writer.write(f'HTTP/1.1 {code} {REASONS[code]}\r\nContent-Type: application/json\r\n'
                     f'Content-Length: {len(data)}\r\nConnection: close\r\n\r\n'.encode() + data)
        try:
            await writer.drain()
        except ConnectionError:
            pass
        writer.close()

    @staticmethod
    def header(head, wanted):
        for line in head.split(b'\r\n')[1:]:
            name, _, value = line.partition(b':')
            if name.strip().lower() == wanted:
                return value.strip()
        return None

    def authorized(self, head):
        value = self.header(head, b'authorization')
        return value is not None and hmac.compare_digest(value, b'Bearer ' + self.key.encode())

    async def handle(self, reader, writer):
        try:
            head = await reader.readuntil(b'\r\n\r\n')
            method, target = head.split(b'\r\n', 1)[0].decode('latin-1').split(' ')[:2]
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, ValueError):
            writer.close()
            return
        path = target.split('?', 1)[0]
        if self.managed and method == 'POST' and target == MANAGED_WARM.decode():
            return await self.handle_managed(head, reader, writer)
        if path.startswith('/ondemand/'):
            auth = self.header(head, b'authorization') or b''
            managed_auth = bool(self.managed) and hmac.compare_digest(auth, b'Bearer ' + self.managed.key)
            if managed_auth and method == 'GET' and path == '/ondemand/status':
                lookup = target.partition('?')[2]
                request_id = lookup.removeprefix('request_id=').encode('latin-1')
                if lookup and (not lookup.startswith('request_id=') or not MANAGED_ID.fullmatch(request_id)):
                    return await self.reply(writer, 400, {'error': 'invalid request ID'})
                return await self.reply(writer, 200, {**self.status(), 'managed': self.managed.status(request_id)})
            if not (self.authorized(head) or (managed_auth and (method, path) == ('POST', '/ondemand/unload'))):
                return await self.reply(writer, 401, {'error': 'unauthorized'})
            if (method, path) == ('GET', '/ondemand/status'):
                return await self.reply(writer, 200, self.status())
            if (method, path) == ('POST', '/ondemand/warm'):
                if self.managed:
                    return await self.reply(writer, 409, {'error': 'managed loads require a signed request'})
                self.touch()
                try:
                    await self.ensure_ready()
                except LoadError:
                    return await self.reply(writer, 503, self.status())
                return await self.reply(writer, 200, self.status())
            if (method, path) == ('POST', '/ondemand/unload'):
                stopped = await self.unload('request')
                return await self.reply(writer, 200 if stopped else 409, self.status())
            return await self.reply(writer, 404, {'error': 'unknown on-demand endpoint'})
        active = not (path == '/health' or method == 'GET' and path in METADATA
                      and self.header(head, b'x-ondemand-load') != b'1')
        if self.managed:
            if active:
                return await self.handle_managed(head, reader, writer)
            if method != 'GET':
                return await self.reply(writer, 400, {'error': 'unsupported method'})
            return await self.managed_probe(head, writer)
        if active and not self.authorized(head):
            return await self.reply(writer, 401, {'error': 'unauthorized'})
        if not active and self.state != 'ready':
            return await self.reply(writer, 503, {'status': self.state, 'ondemand': True})
        if not active:
            return await self.forward(reader, writer, head, active)
        request = object()
        self.active_requests[request] = time.monotonic() + self.active_timeout
        try:
            await self.forward(reader, writer, head, active)
        finally:
            self.active_requests.pop(request, None)

    async def managed_probe(self, head, writer):
        auth = self.header(head, b'authorization') or b''
        if not (hmac.compare_digest(auth, b'Bearer ' + self.managed.key) or self.authorized(head)):
            return await self.reply(writer, 401, {'error': 'unauthorized'})
        path = head.split(b' ', 2)[1]
        if path not in {b'/health', *(item.encode() for item in METADATA)}:
            return await self.reply(writer, 400, {'error': 'unsupported probe'})
        if self.state != 'ready' or self.managed.closed:
            return await self.reply(writer, 503, {'status': self.state, 'ondemand': True})
        upstream = None
        try:
            reader, upstream = await asyncio.open_connection('127.0.0.1', self.config['backend_port'], limit=LIMIT)
            upstream.write(b'GET ' + path + b' HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n'
                           b'Authorization: Bearer ' + self.key.encode() + b'\r\n\r\n')
            await self.pipe(reader, writer, False)
        except OSError:
            pass
        finally:
            if upstream is not None:
                upstream.close()
            writer.close()

    async def handle_managed(self, head, reader, writer):
        try:
            start, *headers = head[:-4].split(b'\r\n')
            method, path, version = start.split(b' ')
            if method != b'POST' or path not in (MANAGED_PATHS | {MANAGED_WARM}) or version != b'HTTP/1.1':
                raise ValueError('unsupported managed request')
            fields = field_map(headers)
            length = fields.get(b'content-length', b'')
            if (b'transfer-encoding' in fields or b'expect' in fields or b'upgrade' in fields
                    or not re.fullmatch(rb'[0-9]{1,8}', length) or int(length) > LIMIT):
                raise ValueError('managed requests require a bounded content-length')
        except ValueError as error:
            return await self.reply(writer, 400, {'error': str(error)})
        managed = self.managed
        ticket = managed.signed(fields, path)
        if ticket is None:
            return await self.reply(writer, 401, {'error': 'invalid managed ticket'})
        request_id, expires, epoch, digest = ticket
        try:
            body = await asyncio.wait_for(reader.readexactly(int(length)), min(15, max(0, expires - time.time())))
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            return await self.reply(writer, 400, {'error': 'incomplete managed body'})
        if path == MANAGED_WARM and body:
            return await self.reply(writer, 400, {'error': 'managed warm requires an empty body'})
        if not hmac.compare_digest(hashlib.sha256(body).hexdigest().encode(), digest):
            return await self.reply(writer, 401, {'error': 'invalid managed body digest'})
        async with self.lock:
            refused = managed.reserve(request_id, expires, epoch)
        if refused:
            return await self.reply(writer, refused, {'error': 'managed request refused'})

        state = 'not-forwarded'
        upstream = None
        try:
            self.touch()
            await self.ensure_ready()
            if path == MANAGED_WARM:
                return await self.reply(writer, 200, {**self.status(), 'managed': managed.status()})
            async with self.lock:
                if managed.closed:
                    raise LoadError('managed endpoint closed')
                upstream_reader, upstream = await asyncio.wait_for(
                    asyncio.open_connection('127.0.0.1', self.config['backend_port'], limit=LIMIT), 10)
                self.connections.update((writer, upstream))
                state = 'uncertain'
                upstream.write(b'POST ' + path + b' HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n'
                               b'Content-Type: application/json\r\nAuthorization: Bearer ' + self.key.encode()
                               + b'\r\nContent-Length: ' + str(len(body)).encode() + b'\r\n\r\n' + body)
            await asyncio.wait_for(upstream.drain(), 15)
            if await asyncio.wait_for(self.managed_response(upstream_reader, writer, path), self.active_timeout):
                state = 'complete'
        except (LoadError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                OSError, ValueError):
            if state == 'not-forwarded':
                await self.reply(writer, 503, {'error': 'managed backend unavailable'})
        finally:
            managed.records[request_id]['state'] = state
            for connection in (writer, upstream):
                if connection is not None:
                    self.connections.discard(connection)
                    connection.close()

    async def managed_response(self, reader, writer, path):
        """Release only on explicit HTTP or protocol completion."""
        raw = await reader.readuntil(b'\r\n\r\n')
        status, *headers = raw[:-4].split(b'\r\n')
        if not re.fullmatch(rb'HTTP/1\.[01] [2-5][0-9]{2}(?: [^\r\n]*)?', status):
            raise ValueError('unsupported upstream response')
        code = int(status.split(b' ', 2)[1])
        fields = field_map(headers)
        length = fields.get(b'content-length')
        encoding = fields.get(b'transfer-encoding')
        if encoding is not None and (length is not None or encoding.lower() != b'chunked'):
            raise ValueError('invalid upstream message framing')
        if length is not None and not re.fullmatch(rb'[0-9]{1,16}', length):
            raise ValueError('invalid upstream content-length')
        mime = fields.get(b'content-type', b'').split(b';', 1)[0].strip().lower()
        terminal = StreamTerminal(path) if mime == b'text/event-stream' else None
        client_closed = False

        async def send_client(chunk):
            nonlocal client_closed
            if client_closed:
                return
            try:
                writer.write(chunk)
                await writer.drain()
            except ConnectionError:
                client_closed = True

        await send_client(close_after_response(raw))

        async def forward_bytes(count):
            while count:
                data = await reader.read(min(count, 65536))
                if not data:
                    raise ValueError('truncated upstream response')
                if terminal:
                    terminal.feed(data)
                await send_client(data)
                self.touch()
                count -= len(data)

        if encoding is not None:
            while True:
                line = await reader.readuntil(b'\r\n')
                if not re.fullmatch(rb'[a-fA-F0-9]{1,16}\r\n', line):
                    raise ValueError('invalid upstream chunk length')
                size = int(line, 16)
                await send_client(line)
                if size == 0:
                    if await reader.readexactly(2) != b'\r\n':
                        raise ValueError('unsupported upstream trailers')
                    await send_client(b'\r\n')
                    break
                await forward_bytes(size)
                if await reader.readexactly(2) != b'\r\n':
                    raise ValueError('invalid upstream chunk terminator')
                await send_client(b'\r\n')
        elif length is not None:
            await forward_bytes(int(length))
        else:
            while data := await reader.read(65536):
                if terminal:
                    terminal.feed(data)
                await send_client(data)
                self.touch()
            return terminal is not None and terminal.complete()
        return terminal.complete() if terminal else (mime == b'application/json' or code >= 400)

    async def forward(self, reader, writer, head, active):
        upstream = None
        for attempt in range(2):
            if active:
                self.touch()
                try:
                    await self.ensure_ready()
                except LoadError as error:
                    return await self.reply(writer, 503, {'error': {
                        'message': f'on-demand load failed: {error}', 'type': 'ondemand_unavailable'}})
            try:
                upstream = await asyncio.open_connection('127.0.0.1', self.config['backend_port'], limit=LIMIT)
                break
            except OSError:
                if self.state == 'ready':
                    self.state = 'unloaded'
                    log('backend_gone')
                if not active:
                    break
        if upstream is None:
            return await self.reply(writer, 503, {'error': {'message': 'backend unavailable', 'type': 'ondemand_unavailable'}})
        upstream_reader, upstream_writer = upstream
        self.connections.update((writer, upstream_writer))
        try:
            upstream_writer.write(close_after_response(head))
            await asyncio.gather(self.pipe(reader, upstream_writer, active), self.pipe(upstream_reader, writer, active))
        finally:
            for each in (writer, upstream_writer):
                self.connections.discard(each)
                each.close()

    async def pipe(self, source, sink, active):
        try:
            while data := await source.read(65536):
                sink.write(data)
                await sink.drain()
                if active:
                    self.touch()
            if sink.can_write_eof():
                sink.write_eof()
        except (ConnectionError, OSError):
            sink.close()

    async def start(self, host='127.0.0.1'):
        """Adopt an already loaded backend, start listening and the idle monitor; return the server."""
        self.lock = asyncio.Lock()
        state = await self.unit_state()
        if self.managed:
            self.managed.closed = state != 'inactive'
        elif state == 'active' and await self.backend_ready():
            self.state = 'ready'
            log('adopted')
        server = await asyncio.start_server(self.handle, host, self.config['listen_port'], limit=LIMIT)
        self.monitor_task = asyncio.create_task(self.monitor())
        log('listening', port=self.config['listen_port'], backend_port=self.config['backend_port'],
            idle_s=self.config['idle_s'], state=self.state)
        return server


async def serve(config):
    server = await OnDemand(config).start()
    async with server:
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    asyncio.run(serve(json.loads(parser.parse_args().config.read_text())))


if __name__ == '__main__':
    main()
