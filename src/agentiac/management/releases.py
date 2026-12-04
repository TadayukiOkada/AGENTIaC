"""Prepare immutable code releases and exact, private user-service plans."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess

from .snapshots import digest, fsync
from .tls import validate_tls
from agentiac.errors import command as cli_name

MARKER = f'# Managed by {cli_name()} dashboard-v1'
ROLES = ('dashboard.service', 'dashboard-probes.service')   # the API, then the probe worker


def units(root=None):
    """The dashboard's systemd user units, named from the management root's declarations (D6.8)."""
    from agentiac import declared
    from . import paths as management_paths
    return tuple(declared.resource(role, root or management_paths.ROOT) for role in ROLES)


def __getattr__(name):
    """`releases.UNITS`, resolved on first use rather than at import (PEP 562)."""
    if name == 'UNITS':
        return units()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# Non-Python files the package reads next to itself (module-relative), so they belong to the code
# version. Listed only when present, so verifying an older release that predates one still works.
CODE_DATA = ('infra/components.schema.json', 'infra/retention.schema.json',
             'infra/backend-lifecycle.schema.json')


def code_files(root):
    return sorted([p for p in (root / 'src/agentiac').rglob('*.py')]
                  + [p for p in (root / 'dashboard/dist').rglob('*') if p.is_file()]
                  + [root / rel for rel in CODE_DATA if (root / rel).is_file()]
                  + [root / 'requirements-dashboard.lock'])


def release_id(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prepare(source, destination):
    source, destination = Path(source).resolve(), Path(destination).absolute()
    paths = code_files(source)
    if not (source / 'dashboard/dist/index.html').is_file() or not paths:
        raise ValueError('build the dashboard before preparing a release')
    if source == destination or source in destination.parents:
        raise ValueError('release destination must be outside the source checkout')
    files, total = {}, 0
    for path in paths:
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != source):
            raise ValueError('release inputs may not contain symlinks')
        rel = path.relative_to(source).as_posix()
        if '..' in Path(rel).parts or any(part.startswith('.') for part in Path(rel).parts):
            raise ValueError('unsupported release input')
        total += path.stat().st_size
        if total > 64 * 1024 * 1024:
            raise ValueError('release exceeds the supported size bound')
        files[rel] = digest(path)
    revision = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=5)
    dirty = subprocess.run(['git', '-C', str(source), 'status', '--porcelain'], capture_output=True, text=True, timeout=5)
    receipt = {'version': 1, 'id': release_id(files), 'files': files,
               'revision': revision.stdout.strip() if revision.returncode == 0 else None,
               'uncommitted': dirty.returncode != 0 or bool(dirty.stdout)}
    destination.mkdir(mode=0o700)
    (destination / '.incomplete').touch(mode=0o600)
    for rel in files:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        shutil.copyfile(source / rel, target)
        target.chmod(0o444)
    (destination / 'release.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    (destination / 'release.json').chmod(0o600)
    verify(destination, allow_incomplete=True)
    (destination / '.incomplete').unlink()
    fsync(destination)
    return receipt


def verify(release, environment=False, allow_incomplete=False):
    release = Path(release).resolve()
    if (release / '.incomplete').exists() and not allow_incomplete:
        raise ValueError('release preparation is incomplete')
    receipt = json.loads((release / 'release.json').read_text())
    files = receipt.get('files', {})
    if receipt.get('version') != 1 or receipt.get('id') != release_id(files):
        raise ValueError('invalid release receipt')
    actual = {p.relative_to(release).as_posix() for p in code_files(release)}
    if actual != set(files):
        raise ValueError('release file set changed')
    for rel, expected in files.items():
        path = release / rel
        if path.is_symlink() or '..' in Path(rel).parts or not path.is_file() or digest(path) != expected:
            raise ValueError('release content changed')
    if environment:
        venv = release / '.venv'
        if venv.is_symlink() or not (venv / 'bin/python').is_file():
            raise ValueError('provision a dedicated release environment first')
        script = ('import sys,json,importlib.metadata as m; '
                  'assert sys.version_info[:2]==(3,12); '
                  'print(json.dumps({d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()}))')
        result = subprocess.run([str(venv / 'bin/python'), '-I', '-c', script], capture_output=True,
                                text=True, timeout=15, check=True)
        installed = json.loads(result.stdout)
        for line in (release / 'requirements-dashboard.lock').read_text().splitlines():
            if not line or line.startswith('#'):
                continue
            name, version = line.split('==')
            if installed.get(name.lower().replace('_', '-')) != version:
                raise ValueError('release environment does not match its lock')
    return receipt


def provision(release, uv='uv'):
    release = Path(release).resolve()
    verify(release)
    if (release / '.venv').exists():
        raise ValueError('a release environment is never upgraded in place')
    subprocess.run([uv, 'venv', '--python', '3.12', str(release / '.venv')], cwd=release, check=True)
    subprocess.run([uv, 'pip', 'sync', '--python', str(release / '.venv/bin/python'),
                    str(release / 'requirements-dashboard.lock')], cwd=release, check=True)
    return verify(release, environment=True)


def safe_path(path):
    path = str(Path(path).absolute())
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+', path):
        raise ValueError('service paths must be absolute and contain no whitespace or shell/systemd expansions')
    return path


def execution_settings(root):
    """Local operator declarations. Missing or invalid settings disable the new surfaces."""
    from pathlib import Path

    import yaml
    from agentiac.repo_policy import names

    root = Path(root).resolve()
    path = root / 'agents/dashboard-execution.yml'
    disabled = {'enabled': False, 'run_intents': False, 'plan_approvers': [], 'apply_requesters': []}
    try:
        if path.resolve() != path or path.stat().st_size > 16384:
            return disabled
        with path.open('rb') as source:
            settings = yaml.safe_load(source.read(16385))
    except (OSError, ValueError, yaml.YAMLError):
        return disabled
    if (not isinstance(settings, dict) or set(settings) - disabled.keys()
            or any(type(settings.get(key, False)) is not bool for key in ('enabled', 'run_intents'))
            or any(not names(settings.get(key, [])) for key in ('plan_approvers', 'apply_requesters'))):
        return disabled
    return {**disabled, **settings}


def _ledger_paths(root):
    from agentiac.execution.service import STATE_PATH as execution
    from agentiac.operations.plan_store import STATE_PATH as plans

    canonical = Path(root).resolve()
    return canonical / execution, canonical / plans


def execution_unit_config(root):
    """Collect only the approved API state directories and intent gates."""
    policy = execution_settings(root)
    execution, plans = _ledger_paths(root)
    paths, intents = [], []
    if policy['enabled']:
        # A read-only SQLite connection to a WAL database may still need to initialize its sidecars.
        paths.append(safe_path(execution))
        if policy['run_intents']:
            intents.append('run-intents')
        if policy['plan_approvers'] or policy['apply_requesters']:
            paths.append(safe_path(plans))
        if policy['plan_approvers']:
            intents.append('approve-plan')
        if policy['apply_requesters']:
            intents.append('request-apply')
    result = {'paths': paths, 'intents': intents}
    _validate_execution_unit(root, result)
    return result


def _validate_execution_unit(root, execution):
    if (not isinstance(execution, dict) or set(execution) != {'paths', 'intents'}
            or not isinstance(execution['paths'], list) or not isinstance(execution['intents'], list)):
        raise ValueError('invalid Dashboard execution permissions')
    allowed = tuple(map(safe_path, _ledger_paths(root)))
    paths, intents = execution['paths'], execution['intents']
    required = {'run-intents': allowed[0], 'approve-plan': allowed[1], 'request-apply': allowed[1]}
    for value in paths:
        if value not in allowed or Path(value).resolve() != Path(value):
            raise ValueError('Dashboard ledger directory is outside its allowed location or symlinked')
    if any(action not in required or required[action] not in paths for action in intents):
        raise ValueError('Dashboard intent is missing its approved ledger directory')


def prepare_execution_paths(root, execution):
    """Provision exact planned directories without creating or migrating databases."""
    _validate_execution_unit(root, execution)
    for value in execution['paths']:
        path = Path(value)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        path.mkdir(mode=0o700, exist_ok=True)
        info = path.lstat()
        if (path.resolve() != path or not stat.S_ISDIR(info.st_mode) or
                info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError('Dashboard ledger directory must be private and owned by the operator')


def render_units(release, root, state, port, targets=(), cert=None, key=None, *, execution=None):
    release, root, state = map(safe_path, (release, root, state))
    if not 1024 <= port <= 65535:
        raise ValueError('invalid unprivileged dashboard port')
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', target) for target in targets):
        raise ValueError('invalid probe target ID')
    execution = execution_unit_config(root) if execution is None else execution
    _validate_execution_unit(root, execution)
    tls = validate_tls(cert, key)
    tls_args = (' --tls-cert ' + safe_path(cert) + ' --tls-key ' + safe_path(key)) if tls else ''
    prefix = (f'{MARKER}\n[Unit]\nDescription=agentiac private management\n'
              'After=network-online.target\nStartLimitIntervalSec=60\nStartLimitBurst=3\n\n[Service]\n'
              f'Type=simple\nWorkingDirectory={release}\nEnvironment=PYTHONPATH={release}/src\n'
              f'Environment=AGENTIAC_MANAGEMENT_ROOT={root}\nEnvironment=AGENTIAC_MANAGEMENT_STATE={state}\n'
              'Environment=PYTHONDONTWRITEBYTECODE=1\nUMask=0077\nNoNewPrivileges=yes\n'
              f'ProtectSystem=strict\nProtectHome=read-only\nReadWritePaths={state}\n'
              'MemoryMax=512M\nCPUQuota=100%\nKillMode=control-group\nTimeoutStopSec=10\n')
    api_access = ''.join(f'ReadWritePaths={path}\n' for path in execution['paths'])
    api_access += "Environment=AGENTIAC_DASHBOARD_INTENTS=" + ','.join(execution['intents']) + '\n'
    api = (prefix + api_access + f'ExecStart={release}/.venv/bin/python -m agentiac.management.main --host 127.0.0.1 --port {port}'
           + tls_args + '\nRestart=on-failure\nRestartSec=5\nPrivateTmp=yes\n\n[Install]\nWantedBy=default.target\n')
    worker = None
    if targets:
        worker = (prefix + f'ExecStart={release}/.venv/bin/python -m agentiac.operations.worker --serve '
                  + ' '.join('--target ' + target for target in sorted(set(targets)))
                  + '\nRestart=no\nKillSignal=SIGINT\n\n[Install]\nWantedBy=default.target\n')
    unit_root = root if (Path(root) / 'infra/inventory.yml').is_file() else None
    return dict(zip(units(unit_root), (api, worker)))


def check_state(release, state):
    """Ask the target release itself whether it supports the current DB schema, read-only."""
    release, state = Path(release).resolve(), Path(state).resolve()
    script = ('import sys;sys.path.insert(0,sys.argv[1]);'
              'from pathlib import Path;'
              'from agentiac.management import snapshots;'
              'from agentiac.management.paths import require_ready;'
              'state=Path(sys.argv[2]);require_ready(state);'
              '[snapshots.validate_database(state/name,signature) '
              'for name,signature in snapshots.expected_signatures().items()]')
    result = subprocess.run([str(release / '.venv/bin/python'), '-I', '-c', script,
                             str(release / 'src'), str(state)], cwd=release,
                            capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise ValueError('target release cannot read the current management schema; no downgrade will be attempted')
