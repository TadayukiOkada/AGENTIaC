"""The record of the recovery-only failure automation: what it last did, and what stands down now.

The scope is **recovery-only** — re-claim the host the route already points at, never move the route. `scripts/recover.py`
is the actor and writes this record; `agentiac doctor` and `agentiac ops recover status` read it. The
record lives in the package rather than only in the script for the same reason `audit` and `backup` do: a
session must be able to see the automation's state without running it, and `doctor` reads only.

What a reader needs is one answer — *is a person required now?* — so the record names the gate that stopped
it, or what the reclaim cost, and nothing more.
"""
from __future__ import annotations

import contextlib
import datetime
import time
import json
import os
from pathlib import Path
from agentiac.errors import command as cli_name

STATE = 'artifacts/recovery/state.json'
PAUSE = 'artifacts/recovery/pause.json'
LOG = 'artifacts/recovery/log.jsonl'
SCHEMA_VERSION = 1

# A reclaim installs a front, restarts the control-side forward and loads a model: it is a repair, not a retry.
COOLDOWN_S = 20 * 60
# After this many failed reclaims in a row the host needs a person, not a fourth attempt.
MAX_FAILURES = 3
DECISIONS = ('idle', 'stand_down', 'unreachable', 'reclaimed', 'reclaim_failed', 'paused', 'resumed', 'reset')


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def stamp(at=None):
    return (at or now()).isoformat(timespec='seconds')


def _parse(at):
    """The timestamp of a record, or None when it carries none or an unreadable one."""
    try:
        return datetime.datetime.fromisoformat(at)
    except (TypeError, ValueError):
        return None


def _read(root, name):
    try:
        saved = json.loads((Path(root) / name).read_text())
    except (OSError, ValueError):
        return None
    return saved if isinstance(saved, dict) else None


def load(root):
    """The last run, or None when none has been written here yet."""
    return _read(root, STATE)


def save(root, record):
    path = Path(root) / STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    record.setdefault('schema_version', SCHEMA_VERSION)
    record['at'] = stamp()
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    os.chmod(path, 0o600)
    path = Path(root) / LOG
    with path.open('a') as handle:
        handle.write(json.dumps(record, sort_keys=True) + '\n')
    return record


def pause(root, minutes, reason='', at=None):
    """Stand down for MINUTES. `ops stop`, a release or hands-on repair are exactly the deliberate acts a
    timer must not undo, and a stand-down has to be written down rather than remembered."""
    path = Path(root) / PAUSE
    path.parent.mkdir(parents=True, exist_ok=True)
    at = at or now()
    record = {'schema_version': SCHEMA_VERSION, 'set_at': stamp(at), 'minutes': float(minutes),
              'until': stamp(at + datetime.timedelta(seconds=float(minutes) * 60)), 'reason': reason}
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    os.chmod(path, 0o600)
    return record


def paused(root, at=None):
    """The pause that is in force now, or None."""
    record = _read(root, PAUSE)
    if record is None:
        return None
    until = _parse(record.get('until'))
    return None if until is None or until <= (at or now()) else record


def resume(root):
    try:
        (Path(root) / PAUSE).unlink()
    except FileNotFoundError:
        pass


def failures(record):
    return int((record or {}).get('consecutive_failures') or 0)


def breaker_open(record):
    return failures(record) >= MAX_FAILURES


def cooldown_left(record, at=None):
    """Seconds before the next reclaim may be attempted; 0 when nothing has been attempted yet."""
    last = _parse((record or {}).get('last_action_at'))
    if last is None:
        return 0.0
    return max(0.0, COOLDOWN_S - ((at or now()) - last).total_seconds())


def age_hours(record, at=None):
    at_record = _parse((record or {}).get('at'))
    return None if at_record is None else ((at or now()) - at_record).total_seconds() / 3600


def line(record, at=None):
    """One line: what it last decided, in the words the record itself carries.

    An open breaker is said first, because it is the fact that changes what a reader does next: the automation
    is not trying again, whatever the last attempt's reason was.
    """
    body = _line(record)
    return (f'it stands down after {failures(record)} failed reclaims in a row: {body}'
            if breaker_open(record) else body)


def _line(record):
    decision = (record or {}).get('decision')
    node = (record or {}).get('node') or 'the route host'
    action = (record or {}).get('action') or {}
    if decision == 'reclaimed':
        return f"re-claimed {node} in {action.get('seconds', '?')} s; the route answers"
    if decision == 'reclaim_failed':
        return f"the reclaim on {node} failed: {action.get('detail') or 'the route still does not answer'}"
    if decision == 'unreachable':
        return f'{node} did not answer, so nothing was attempted'
    if decision == 'idle':
        return f'nothing to do: {(record or {}).get("reason") or "the route answers"}'
    if decision == 'paused':
        return f'paused: {(record or {}).get("reason") or "no reason given"}'
    if decision == 'reset':
        return 'the failure counter was reset by a person'
    return f'stands down ({(record or {}).get("gate") or "no gate named"}): {(record or {}).get("reason") or ""}'.rstrip()


def next_step(record):
    """What to run next, by the decision the record carries."""
    decision = (record or {}).get('decision')
    node = (record or {}).get('node') or 'HOST'
    if breaker_open(record):
        return f'a person: {cli_name()} status {node}, {cli_name()} reclaim, then {cli_name()} ops recover reset'
    if decision == 'reclaim_failed':
        return f'{cli_name()} ops recover status, {cli_name()} ops preflight {node}, then {cli_name()} reclaim'
    if decision == 'unreachable':
        return f'{cli_name()} ops preflight {node} once the host answers'
    if decision == 'stand_down':
        return f'{cli_name()} ops recover status'
    return None


def managed_settings(root):
    from agentiac.secrets import read_env

    path = Path(root) / 'secrets/gateway.env'
    parsed = read_env(path) if path.is_file() else {}
    return {key.strip(): value.strip().strip('\'"') for key, value in parsed.items()}


def managed_enabled(root):
    import fcntl

    if managed_settings(root).get('AGENTIAC_MANAGED_GATEWAY') == '1':
        return True
    # Detect the running mode even if the environment file has been edited.
    path = Path(root) / 'artifacts/gateway/admission.managed'
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)


@contextlib.contextmanager
def managed_drain(root, *, timeout=30, clock=time.monotonic, sleep=time.sleep):
    """Fence the managed ingress from local serving mutations."""
    import fcntl
    root = Path(root)
    settings = managed_settings(root)
    if settings.get('AGENTIAC_MANAGED_GATEWAY') != '1' and not managed_enabled(root):
        yield
        return
    path = root / 'artifacts/gateway/admission.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    gate = os.open(path.with_suffix('.gate'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    fd = None
    try:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise TimeoutError('another managed drain owns the admission gate') from error
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        deadline = clock() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if clock() >= deadline:
                    raise TimeoutError('managed ingress did not drain')
                sleep(0.05)
        before = worker_epochs(root, settings)
        yield before
    finally:
        if fd is not None:
            os.close(fd)
        os.close(gate)


def worker_epochs(root, settings=None, *, expected=None):
    """Read managed worker generations only when all report zero outstanding work."""
    import urllib.request
    from urllib.parse import urlsplit
    import yaml
    from agentiac.secrets import read_env

    root = Path(root)
    settings = read_env(root / 'secrets/gateway.env') if settings is None else settings
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    epochs = {}
    identified = expected is None
    for endpoint, worker in yaml.safe_load((root / 'infra/serving-workers.yml').read_text()).items():
        origin = urlsplit(worker['base'])
        if (origin.scheme, origin.netloc, origin.path, origin.query, origin.fragment) != (
                'http', f'127.0.0.1:{origin.port}', '', '', '') or not origin.port:
            raise ValueError('invalid managed worker origin')
        request = urllib.request.Request(worker['base'] + '/ondemand/status',
                                         headers={'Authorization': 'Bearer ' + settings[worker['key_env']]})
        with client.open(request, timeout=5) as response:
            payload = json.load(response)
        state = payload['managed']
        if expected is not None and worker['base'] == expected[0]:
            if payload.get('identity') != expected[2]:
                raise ValueError('target worker does not match the declared identity')
            identified = True
        counts = state['requests']
        epoch = state.get('admission_epoch')
        if (state.get('deploy_epoch') != worker['deploy_epoch'] or state.get('closed') is not False
                or counts.get('active') != 0 or counts.get('uncertain') != 0 or not epoch):
            raise TimeoutError(f'managed worker {endpoint} is not drained')
        epochs[endpoint] = epoch
    if not epochs or not identified:
        raise ValueError('no managed worker matches the declared target')
    return epochs


def prepare_gateway_handoff(root, owner, epochs):
    """Authorize the next Gateway startup to inherit these drained worker epochs."""
    import tempfile
    from agentiac import mutation

    mutation.require(root, owner)
    folder = Path(root) / 'artifacts/gateway'
    with tempfile.NamedTemporaryFile(dir=folder, mode='w', delete=False) as stream:
        stage = Path(stream.name)
        try:
            json.dump({'intent': owner.record['id'], 'expires_at': time.time() + 120, 'epochs': epochs}, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stage, folder / 'admission-handoff.json')
        finally:
            stage.unlink(missing_ok=True)
