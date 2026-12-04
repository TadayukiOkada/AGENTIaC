"""Own serving mutations with a kernel mutex and a durable unresolved-operation fence."""
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time

LOCK = 'artifacts/locks/mutation.lock'
JOURNAL = 'artifacts/locks/journal.jsonl'
INTENT = 'artifacts/locks/intent.json'
HELD = 'AGENTIAC_MUTATION_HELD'  # stripped from child environments, never used as authority
STATE_ROOT = 'AGENTIAC_STATE_ROOT'
_ACTIVE = set()


class Busy(Exception):
    """Another mutation owns the mutex. The holder record is diagnostic."""

    def __init__(self, holder):
        self.holder = holder
        super().__init__(f"another agentiac operation holds the lock: {holder.get('operation', 'unknown')} "
                         f"(pid {holder.get('pid', '?')}, since {holder.get('started', '?')})")


class Unresolved(Busy):
    """The mutex is free, but prior serving work still needs reconciliation."""

    def __init__(self, holder):
        self.holder = holder
        Exception.__init__(self, f"unresolved serving mutation {holder.get('id', 'unknown')}: "
                           f"{holder.get('operation', 'invalid intent record')}; "
                           "verify the affected services before running ops reconcile-mutation with the intent ID and --confirmed")


def actor(env=os.environ):
    return env.get('AGENTIAC_ACTOR') or 'operator'


def state_root(root, env=os.environ):
    """Legacy claim-record test seam. Mutation ownership always uses the explicit Site root."""
    return Path(env.get(STATE_ROOT) or root)


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _journal(root, record):
    with (root / JOURNAL).open('a') as journal:
        journal.write(json.dumps(record) + '\n')
        journal.flush()
        os.fsync(journal.fileno())


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _persist(path, record):
    stream = tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(record, stream)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _pending(root):
    try:
        raw = (root / INTENT).read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        return {'id': 'corrupt:unreadable', 'operation': 'invalid intent record',
                'corrupt': True, 'corrupt_sha256': 'unreadable'}
    try:
        value = json.loads(raw)
    except ValueError:
        value = None
    if not isinstance(value, dict) or not isinstance(value.get('id'), str) or value.get('scope') != 'serving':
        digest = hashlib.sha256(raw).hexdigest()
        return {'id': f'corrupt:{digest[:16]}', 'operation': 'invalid intent record',
                'corrupt': True, 'corrupt_sha256': digest}
    return value


def _clear(root):
    path = root / INTENT
    path.unlink()
    _sync_directory(path.parent)


def _holder(fd):
    try:
        holder = json.loads(os.pread(fd, 65536, 0) or b'{}')
    except (OSError, ValueError):
        return {}
    return holder if isinstance(holder, dict) else {}


def _acquire(root, wait_s):
    path = root / LOCK
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise Busy(_holder(fd)) from None
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    except BaseException:
        os.close(fd)
        raise


def _verify_descriptor(root, fd, parent, nonce):
    opened, declared = os.fstat(fd), (root / LOCK).lstat()
    if (opened.st_dev, opened.st_ino) != (declared.st_dev, declared.st_ino):
        raise PermissionError('mutation lock descriptor does not match the Site lock')
    record = _holder(fd)
    if record.get('pid') != parent or not nonce or record.get('nonce') != nonce:
        raise PermissionError('mutation lock descriptor has the wrong parent or nonce')
    # A separately opened descriptor for an inode owned by the parent cannot acquire its flock.
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class _Ownership:
    def __init__(self, root, fd, operation, who):
        self.root = root
        self.fd = fd
        self.pid = os.getpid()
        self.nonce = secrets.token_hex(16)
        self.record = {'id': secrets.token_hex(16), 'scope': 'serving', 'operation': operation,
                       'pid': self.pid, 'actor': who, 'started': _now()}
        self.armed = False
        self.verified = False
        self.returncode = None

    def begin(self):
        """Persist intent before the first potentially asynchronous side effect."""
        require(self.root, self)
        if not self.armed:
            _persist(self.root / INTENT, self.record)
            self.armed = True

    def failed(self, returncode=1):
        self.returncode = returncode

    def settled(self):
        """Record that a failed operation's rollback completed and was verified."""
        require(self.root, self)
        self.verified = True

    def succeeded(self):
        """Record that a guarded operation completed cleanly after verification."""
        require(self.root, self)
        self.returncode = 0
        self.verified = True


def require(root, owner):
    """Check the in-process capability used by nested route changes."""
    if (not isinstance(owner, _Ownership) or owner not in _ACTIVE
            or owner.pid != os.getpid() or owner.root != Path(root).resolve()):
        raise PermissionError('an active Site mutation owner is required')
    _verify_descriptor(owner.root, owner.fd, owner.pid, owner.nonce)


@contextlib.contextmanager
def _hold(root, operation, wait_s, env, reconcile_id=None):
    root = Path(root).resolve()
    fd = _acquire(root, wait_s)
    try:
        pending = _pending(root)
        if reconcile_id is None and pending is not None:
            raise Unresolved(pending)
        if reconcile_id is not None and (pending is None or pending['id'] != reconcile_id):
            raise ValueError('the supplied intent ID does not match the current serving fence')
        owner = _Ownership(root, fd, operation, actor(env))
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps({**owner.record, 'nonce': owner.nonce}).encode(), 0)
        _journal(root, {**owner.record, 'time': _now(), 'event': 'start'})
        _ACTIVE.add(owner)
        started, normal = time.monotonic(), False
        try:
            yield owner
            normal = True
        finally:
            _ACTIVE.discard(owner)
            ok = normal and owner.returncode in (None, 0)
            uncertain = not ok and owner.armed and not owner.verified
            outcome = 'succeeded' if ok else 'uncertain' if uncertain else 'failed'
            residual = [{'id': owner.record['id'], 'scope': 'serving', 'state': 'unconfirmed'}] if outcome == 'uncertain' else []
            end = {**owner.record, 'time': _now(), 'event': 'end', 'ok': ok, 'outcome': outcome,
                   'residual': residual, 'seconds': round(time.monotonic() - started, 3)}
            if owner.returncode is not None:
                end['returncode'] = owner.returncode
            if reconcile_id is not None:
                end['reconciled_intent'] = reconcile_id
                if pending.get('corrupt'):
                    end['corrupt_intent_sha256'] = pending['corrupt_sha256']
            _journal(root, end)
            if (owner.armed and not uncertain) or (ok and reconcile_id is not None):
                _clear(root)
    finally:
        os.close(fd)  # Never unlink the lock path and never unlock a descriptor shared with a live child.


def hold(root, operation, wait_s=0.0, env=os.environ):
    return _hold(root, operation, wait_s, env)


@contextlib.contextmanager
def hold_or_exit(root, operation, wait_s=0.0):
    try:
        with hold(root, operation, wait_s) as owner:
            yield owner
    except Unresolved as error:
        raise SystemExit(str(error)) from None
    except Busy as error:
        raise SystemExit(f'{error}; wait for it to finish, then run this command again') from None


def reconcile(root, intent_id):
    """Record operator-confirmed reconciliation, serialized against any surviving owner."""
    with _hold(root, 'reconcile serving mutation', 0, os.environ, reconcile_id=intent_id):
        pass


def clean_environment(env):
    return {key: value for key, value in env.items() if key not in (HELD, STATE_ROOT)}


def discard_test_environment():
    for key in (HELD, STATE_ROOT):
        os.environ.pop(key, None)


@contextlib.contextmanager
def _forward_signals(process):
    # A terminal sends signals to the whole process group. Forwarding also covers
    # a signal addressed only to this supervisor, such as from a service manager.
    previous = {}

    def forward(signum, _frame):
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, forward)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _wait(process):
    with _forward_signals(process):
        code = process.wait()
    return code if code >= 0 else 128 - code


def _side_effect_child(root, fd, channel, argv):
    """Own the inherited open file description until the dedicated command exits."""
    with os.fdopen(channel) as proof:
        nonce = proof.read(128)
    _verify_descriptor(Path(root), fd, os.getppid(), nonce)
    os.set_inheritable(fd, False)
    with subprocess.Popen(argv, close_fds=True) as command:
        return _wait(command)


_CHILD_ENTRY = '''
import sys
from agentiac import mutation
sys.exit(mutation._side_effect_child(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]))
'''


def supervise(root, operation, argv, env, *, guard=None):
    """Run an isolated mutation child and journal its exit from the monitoring parent."""
    env = clean_environment(env)
    with hold(root, operation, env=env) as owner:
        if shutil.which(argv[0], path=env.get('PATH')) is None:
            raise FileNotFoundError(argv[0])
        with contextlib.ExitStack() as stack:
            before_child = stack.enter_context(guard(owner)) if guard is not None else None
            reader, writer = os.pipe()
            stack.callback(os.close, reader)
            with os.fdopen(writer, 'w') as proof:
                proof.write(owner.nonce)
            owner.begin()
            if before_child is not None:
                before_child()
            with subprocess.Popen([sys.executable, '-c', _CHILD_ENTRY, str(owner.root),
                                   str(owner.fd), str(reader), *argv],
                                  cwd=owner.root, env=env, pass_fds=(owner.fd, reader)) as child:
                code = _wait(child)
            if code:
                owner.failed(code)
            return code
