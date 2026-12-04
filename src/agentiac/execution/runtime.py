"""Opt-in native runtime lifecycle with durable, private launch intents."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import threading
import time
from typing import Protocol
from uuid import uuid4

from agentiac.execution.contracts import RuntimeHandle, digest, hash_id, request_key, text_id


@dataclass(frozen=True)
class LaunchSpec:
    harness: str
    pin: str
    policy: str
    repo: str
    configuration: str
    payload: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class Observation:
    state: str
    container_id: str | None = None
    exit_code: int | None = None
    handle: RuntimeHandle | None = None


@dataclass(frozen=True)
class RuntimeResult:
    exit_code: int
    reason: str
    handle_id: str
    artifact_refs: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    usage: None = None


@dataclass(frozen=True)
class LaunchReceipt:
    start_key: str
    launch_id: str
    state: str
    container_id: str | None = None
    exit_code: int | None = None
    handle: RuntimeHandle | None = None

    @property
    def proof(self):
        return 'exited' if self.state == 'exited' and self.container_id else None

    @property
    def result(self):
        if self.proof is None or self.exit_code is None:
            return None
        reason = {0: 'completed', 124: 'timeout', 137: 'killed', 143: 'terminated'}
        return RuntimeResult(self.exit_code, reason.get(self.exit_code, 'failed'), self.container_id)


class Backend(Protocol):
    def launch(self, spec, launch_id, resume_from): ...
    def inspect(self, launch_id): ...
    def stop(self, container_id, deadline): ...
    def events(self, container_id, after): ...


def normalize_event(line):
    """Allowlist event metadata. Never return model/tool content."""
    if len(line) > 65536:
        return None
    try:
        item = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(item, dict):
        return None
    kind = item.get('type')
    if kind == 'message_end':
        message = item.get('message')
        if isinstance(message, dict) and message.get('role') == 'assistant':
            return {'type': 'assistant_turn'}
    if kind == 'tool_execution_end':
        return {'type': 'tool_finished', 'error': item.get('isError') is True}
    return None


class NativeRuntime:
    def __init__(self, root, backend: Backend, *, enabled=False):
        self.root = Path(root)
        self.backend = backend
        self.enabled = enabled is True

    def capabilities(self, spec):
        return frozenset(('start', 'inspect', 'stop', 'events', 'resume')) if (
            self.enabled and spec.harness == 'pi') else frozenset()

    @contextmanager
    def _db(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if not self.root.is_dir() or self.root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('runtime ledger requires a private directory')
        db_path = self.root / 'launches.sqlite'
        try:
            os.close(os.open(db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
        except FileExistsError:
            pass
        db = sqlite3.connect(db_path)
        try:
            with db:
                db.execute('''CREATE TABLE IF NOT EXISTS launches (
                    start_key TEXT PRIMARY KEY, launch_id TEXT NOT NULL UNIQUE, spec TEXT NOT NULL,
                    resume_from TEXT, body_digest TEXT, container_id TEXT)''')
                db.row_factory = sqlite3.Row
                yield db
        finally:
            db.close()

    def start(self, spec, start_key):
        return self._start(spec, start_key, None)

    def resume(self, spec, start_key, previous, *, consent):
        if consent is not True:
            raise ValueError('native resume requires explicit consent')
        identity = self._identity(spec)
        prior = self._row(previous)
        observed = self.inspect(previous)
        if prior is None or prior['spec'] != identity or observed.proof != 'exited':
            raise ValueError('resume requires the same pin, repository, policy and verified prior handle')
        if previous.container_id is None or previous.container_id != observed.container_id:
            raise ValueError('resume requires an exact prior container identity')
        return self._start(spec, start_key, prior['launch_id'])

    @staticmethod
    def _identity(spec):
        fields = [spec.harness, spec.pin, spec.policy, spec.repo, spec.configuration]
        for field_value in fields:
            text_id(field_value)
        return json.dumps(fields)

    def _start(self, spec, start_key, resume_from):
        if 'start' not in self.capabilities(spec):
            raise ValueError('managed harness is unavailable')
        request_key(start_key)
        identity = self._identity(spec)
        payload = spec.payload
        body_digest = (digest([payload.request.spec, payload.request.task, str(payload.request.folder.resolve()), payload.capture, payload.read_only])
                       if isinstance(payload, PiPayload) else None)
        label = uuid4().hex
        with self._db() as db:
            inserted = db.execute('INSERT INTO launches VALUES (?,?,?,?,?,NULL) ON CONFLICT(start_key) DO NOTHING',
                                  (start_key, label, identity, resume_from, body_digest)).rowcount
            row = db.execute('SELECT * FROM launches WHERE start_key=?', (start_key,)).fetchone()
            if (row['spec'], row['resume_from'], row['body_digest']) != (identity, resume_from, body_digest):
                raise ValueError('start key was used with another launch')
        if inserted:
            try:
                self.backend.launch(spec, label, resume_from)
            except (OSError, TimeoutError):
                pass  # The intent committed before launch. Reconcile by exact label.
        return self.inspect(start_key)

    def _row(self, handle):
        key = handle.start_key if isinstance(handle, LaunchReceipt) else handle
        request_key(key)
        with self._db() as db:
            row = db.execute('SELECT * FROM launches WHERE start_key=?', (key,)).fetchone()
        return row

    def inspect(self, handle):
        row = self._row(handle)
        if row is None:
            return None
        key, label, existing = row['start_key'], row['launch_id'], row['container_id']
        unknown = LaunchReceipt(key, label, 'unknown', existing)
        if isinstance(handle, LaunchReceipt) and (handle.launch_id != label or
                handle.container_id is not None and handle.container_id != existing):
            return unknown
        try:
            observed = self.backend.inspect(label)
            hash_id(observed.container_id)
        except (OSError, TimeoutError, ValueError):
            return unknown
        if existing is not None and observed.container_id != existing:
            return unknown
        with self._db() as db:
            bind = db.execute('UPDATE launches SET container_id=? WHERE start_key=? '
                              'AND (container_id IS NULL OR container_id=?)',
                              (observed.container_id, key, observed.container_id))
            if not bind.rowcount:
                return unknown
        return LaunchReceipt(key, label, observed.state, observed.container_id, observed.exit_code, observed.handle)

    def stop(self, handle, deadline):
        current = self.inspect(handle)
        if current is not None and current.state == 'live':
            try:
                self.backend.stop(current.container_id, deadline)
            except (OSError, TimeoutError):
                pass
            current = self.inspect(current)
        if current is not None and current.state == 'live':
            return LaunchReceipt(current.start_key, current.launch_id, 'unknown', current.container_id)
        return current

    def events(self, handle, after=0):
        current = self.inspect(handle)
        if current is None or current.state == 'unknown':
            return ()
        return self.backend.events(current.container_id, after)


@dataclass(frozen=True)
class PiPayload:
    request: object
    profile: object
    gateway_key: str = field(repr=False)
    capture: bool = False
    read_only: bool = False


class DockerBackend:
    """Use the A05 isolation and relay with retained, identity-bearing containers."""

    def __init__(self, root, *, site=None):
        self.root = Path(root)
        self.site = site

    def _docker(self, *arguments, env=None, timeout=10):
        from agentiac.agent_sandbox import DOCKER
        try:
            return subprocess.run([*DOCKER, *arguments],
                                  env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', **(env or {})},
                                  check=True, capture_output=True, timeout=timeout).stdout
        except subprocess.TimeoutExpired:
            raise TimeoutError('Docker request timed out') from None
        except subprocess.CalledProcessError:
            raise OSError('Docker request failed') from None

    @staticmethod
    def _name(launch_id):
        return 'agentiac-native-' + hash_id(launch_id, 32)

    def launch(self, spec, launch_id, resume_from):
        from agentiac import adapters, agent_sandbox

        if spec.harness != 'pi' or not isinstance(spec.payload, PiPayload):
            raise ValueError('Docker native runtime requires a pi payload')
        adapter = adapters.adapter('pi')
        adapter.require_installed()
        if adapters.tree_digest(adapters.PI_TREE) != spec.pin:
            raise ValueError('pi installation differs from the selected runtime pin')

        name = self._name(launch_id)
        previous = None
        if resume_from is not None:
            self._name(resume_from)
            path = self.root / resume_from / 'session.jsonl'
            with path.open('rb') as stream:
                previous = stream.read(8 * 1024 * 1024 + 1)
            if not previous or len(previous) > 8 * 1024 * 1024:
                raise ValueError('previous pi session is unavailable')
            header = json.loads(previous.split(b'\n', 1)[0])
            if not isinstance(header, dict) or header.get('type') != 'session':
                raise ValueError('previous pi session has an invalid header')

        self.root.mkdir(mode=0o700, exist_ok=True, parents=True)
        info = self.root.lstat()
        if self.root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('native input storage requires a private directory')
        layout = self.root / launch_id
        layout.mkdir(mode=0o700)
        payload = spec.payload
        timeout = payload.request.spec.get('timeout_s')
        if type(timeout) is not int or not 0 < timeout <= 3590:
            raise ValueError('pi payload requires a bounded runtime timeout')
        cleanups = ExitStack()
        attempted_start = False
        try:
            invocation, _, _ = cleanups.enter_context(agent_sandbox.prepare_managed(
                'pi', payload.request, enabled=True, profile=payload.profile, gateway_key=payload.gateway_key,
                root=self.site, native_layout=layout, launch_id=launch_id, resume=previous, capture=payload.capture,
                read_only=payload.read_only))
            raw_id = self._docker(*invocation.argv[len(agent_sandbox.DOCKER):], env=invocation.env)
            container_id = hash_id(raw_id.decode().strip())
            if self.inspect(launch_id) != Observation('created', container_id):
                raise OSError('created container failed identity verification')
            attempted_start = True
            self._docker('container', 'start', container_id)
        finally:
            def close_relay():
                try:
                    end = time.monotonic() + timeout + 5
                    while time.monotonic() < end:
                        try:
                            if self.inspect(launch_id).state == 'exited':
                                break
                        except (OSError, TimeoutError):
                            pass
                        time.sleep(0.25)
                finally:
                    cleanups.close()
                    shutil.rmtree(layout / 'inputs', ignore_errors=True)

            if attempted_start:
                threading.Thread(target=close_relay, daemon=True, name=name).start()
            else:
                cleanups.close()
                shutil.rmtree(layout / 'inputs', ignore_errors=True)

    def inspect(self, launch_id):
        name = self._name(launch_id)
        try:
            record, = json.loads(self._docker('container', 'inspect', name))
            labels = record['Config']['Labels']
            if record['Name'] != '/' + name or labels.get('io.agentiac.launch') != launch_id:
                return Observation('unknown')
            container_id = hash_id(record['Id'])
            state = record['State']
            if state['Status'] == 'exited' and not state['Running'] and type(state['ExitCode']) is int:
                return Observation('exited', container_id, state['ExitCode'])
            if state['Status'] == 'running' and state['Running'] and not state.get('Restarting'):
                from agentiac.operations.probe import local_identity

                identity = local_identity(state['Pid'])
                identity['start_ticks'] = int(identity['start_ticks'])
                return Observation('live', container_id, handle=RuntimeHandle(container_id, **identity))
            if state['Status'] == 'created':
                return Observation('created', container_id)
        except (KeyError, TypeError, ValueError, OSError, TimeoutError):
            pass
        return Observation('unknown')

    def candidate(self, receipt):
        if receipt.result is None or receipt.result.exit_code != 0:
            raise ValueError('candidate requires a successful confirmed exit')
        observed = self.inspect(receipt.launch_id)
        if (observed.state, observed.container_id, observed.exit_code) != ('exited', receipt.container_id, 0):
            raise ValueError('candidate identity has changed')
        return self.root / receipt.launch_id / 'candidate.tar'

    def research_result(self, receipt):
        """Read an allowlisted result from a confirmed native exit. Raw events remain private."""
        if receipt.result is None or receipt.result.exit_code != 0:
            raise ValueError('research result requires a successful confirmed exit')
        observed = self.inspect(receipt.launch_id)
        if (observed.state, observed.container_id, observed.exit_code) != ('exited', receipt.container_id, 0):
            raise ValueError('research result identity changed')
        raw = self._docker('container', 'logs', receipt.container_id)
        last = None
        for line in raw.splitlines():
            if len(line) > 65536:
                continue
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                continue
            message = event.get('message') if isinstance(event, dict) and event.get('type') == 'message_end' else None
            if not isinstance(message, dict) or message.get('role') != 'assistant':
                continue
            content = message.get('content')
            if not isinstance(content, list):
                continue
            last = ''.join(block['text'] for block in content if isinstance(block, dict)
                           and block.get('type') == 'text' and isinstance(block.get('text'), str))
        if not last or len(last.encode()) > 16384:
            raise ValueError('research result is empty or exceeds its size limit')
        return json.loads(last)

    def stop(self, container_id, deadline):
        import math

        hash_id(container_id)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            # Docker sends TERM, waits for the configured grace, then sends KILL.
            grace = max(0, min(5, math.floor(remaining - 1)))
            self._docker('container', 'stop', '--signal', 'SIGTERM', '--time', str(grace), container_id,
                         timeout=remaining)

    def events(self, container_id, after):
        hash_id(container_id)
        if type(after) is not int or after < 0:
            raise ValueError('invalid event cursor')
        raw = self._docker('container', 'logs', '--timestamps', container_id).decode(errors='replace')
        result = []
        for line in raw.splitlines():
            stamp, _, data = line.partition(' ')
            event = normalize_event(data)
            if event is None:
                continue
            try:
                second, fraction = stamp.removesuffix('Z').split('.')
                elapsed = datetime.fromisoformat(second).replace(tzinfo=timezone.utc)
                cursor = int(elapsed.timestamp()) * 10**9 + int(fraction.ljust(9, '0'))
            except ValueError:
                continue
            if cursor > after:
                result.append({'cursor': cursor, **event})
        return tuple(result)
