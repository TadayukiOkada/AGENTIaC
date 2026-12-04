"""What a control backup covers, and what was last backed up (IP-15, T6.7).

Set **B** covers the evaluation records, kept whole, and excludes anything that a lock or a
build command reproduces. The destination is the rclone remote and path the site declares as
`backup_destination` in `all.vars` of its inventory (site-separation.md D8.2). `secrets/` is not in the
set: worker and gateway keys are reissued with `bootstrap-secrets.py --rotate`, and `secrets/chatgpt/auth.json`
needs a person either way (ADR 0005), so a copy of it on a third-party service would only widen the blast
radius. Nothing here is encrypted; `docs/operations.md` says what changes if that stops being acceptable.

**The set is written as exclusions, not as a list of folders.** A new directory under `artifacts/` is
therefore backed up by default and only leaves the set when someone names it as reproducible. That is the
safe direction: forgetting a directory here silently drops evidence.

`suite/runs` holds `trace.jsonl` and the attempt workspace trees, which are the only copy
of what an attempt changed - `state.sqlite` keeps a `git diff --stat` summary and nothing more. Those trees
keep their `.git` on purpose: the restore test reproduces patch hashes with `git diff HEAD` inside them.
"""
import datetime
import contextlib
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from agentiac import declared

SCHEMA_VERSION = 1
SET = 'B'
PREFIX = 'control-backup-'
INTERVAL_DAYS = 7                 # the weekly timer
OLD_AFTER_DAYS = 21               # three missed runs is a failure, not a note


def destination(root=None):
    """Where the archive goes: the site's declared `backup_destination` (D8.2)."""
    return declared.setting('backup_destination', root)


def __getattr__(name):
    """`backup.DESTINATION`, the instance root's destination, resolved on first use rather than at import (PEP 562)."""
    if name == 'DESTINATION':
        return destination()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
VERIFY_AFTER_DAYS = 45          # the monthly restore test may be a month late, not two
STAGING = 'artifacts/backup'
RECORD = 'artifacts/backup.json'

# Everything here comes back from a lock or a build command, so a copy of it is only spent space.
REPRODUCIBLE = ('frontends/', 'uv-cache/', 'corpora/', 'backends/', 'tmp/', 'backup/')
# A view, not a record: the documented restore rebuilds it with `agentiac evidence import`.
VIEWS = ('evidence/evidence.sqlite',)
# Private state and credentials; never export them in set B.
PRIVATE = ('management/', 'execution/', 'operation-plans/', 'locks/')
# The live database and its side files are replaced by a snapshot taken with sqlite3's own backup API.
DATABASE = 'suite/state.sqlite'
SIDES = ('suite/state.sqlite-wal', 'suite/state.sqlite-shm')
ZSTD = ('zstd', '-1', '-T4', '-q')   # -q: a timer's journal gets no progress bar
FAILURES = (OSError, ValueError, LookupError, TypeError, sqlite3.Error, subprocess.SubprocessError)


def _rel(base, path):
    return os.path.relpath(path, base).replace(os.sep, '/')


def excluded(rel):
    """`rel` is a path inside `artifacts/`, or a directory prefix ending in `/`."""
    return (any(rel.startswith(kind) for kind in (*REPRODUCIBLE, *PRIVATE)) or rel in VIEWS or rel in SIDES
            or rel.rstrip('/') == 'backup' or rel.rstrip('/') == 'tmp')


def entries(root):
    """Every path under `artifacts/` the record covers, relative to `artifacts/`, sorted."""
    base = Path(root) / 'artifacts'
    if not base.is_dir():
        raise ValueError(f'{base} is not a directory')
    found = []
    for dirpath, dirs, files in os.walk(base):
        rel_dir = _rel(base, dirpath)
        keep = []
        for name in dirs:
            rel = f'{rel_dir}/{name}/' if rel_dir != '.' else f'{name}/'
            if not excluded(rel):
                keep.append(name)
        dirs[:] = keep
        for name in files:
            rel = f'{rel_dir}/{name}' if rel_dir != '.' else name
            if not excluded(rel):
                found.append(rel)
    if not found:
        raise ValueError(f'{base} holds nothing to back up')
    return sorted(found)


def plan(root):
    """What the set covers today: counts and bytes, per top-level directory."""
    found = entries(root)
    base = Path(root) / 'artifacts'
    by_top, total = {}, 0
    for rel in found:
        try:
            size = (base / rel).stat().st_size
        except OSError:
            size = 0
        total += size
        top = rel.split('/', 1)[0]
        by_top[top] = by_top.get(top, [0, 0])
        by_top[top][0] += 1
        by_top[top][1] += size
    return {'schema_version': SCHEMA_VERSION, 'set': SET, 'files': len(found), 'bytes': total,
            'reproducible_excluded': list(REPRODUCIBLE), 'private_excluded': list(PRIVATE),
            'top': {name: {'files': counts[0], 'bytes': counts[1]} for name, counts in sorted(by_top.items())}}


def archive_name(when=None):
    when = when or datetime.datetime.now(datetime.timezone.utc)
    return f'{PREFIX}{when.strftime("%Y%m%dT%H%M%SZ")}.tar.zst'


def snapshot_database(root, dest):
    """A consistent copy of the attempt ledger. Copying the live file can capture a half-written page."""
    src = Path(root) / 'artifacts' / DATABASE
    if not src.exists():
        return False
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(src) as source, sqlite3.connect(dest) as target:
        source.backup(target)
    return True


def build(root, name=None, when=None, progress=None):
    """Write `artifacts/backup/<name>.tar.zst` from the set. Returns the record fields for it."""
    name = name or archive_name(when)
    staging = Path(root) / STAGING
    staging.mkdir(parents=True, exist_ok=True)
    os.chmod(staging, 0o700)
    out = staging / name
    snapshot = staging / f'{name}.state.sqlite'
    taken = snapshot_database(root, snapshot)
    found = entries(root)
    base = Path(root) / 'artifacts'
    zstd = subprocess.Popen([*ZSTD, '-o', str(out)], stdin=subprocess.PIPE)
    added = 0
    try:
        with tarfile.open(fileobj=zstd.stdin, mode='w|') as archive:
            for rel in found:
                source = base / rel
                if rel == DATABASE:
                    if not taken:
                        continue
                    archive.add(snapshot, arcname=f'artifacts/{DATABASE}', recursive=False)
                    added += 1
                    continue
                try:
                    archive.add(source, arcname=f'artifacts/{rel}', recursive=False)
                except FileNotFoundError:  # a file that vanished mid-run: the ledger keeps its own copy
                    continue
                added += 1
            if taken and DATABASE not in found:
                archive.add(snapshot, arcname=f'artifacts/{DATABASE}', recursive=False)
                added += 1
    finally:
        if zstd.stdin:
            with contextlib.suppress(BrokenPipeError):
                zstd.stdin.close()
        returncode = zstd.wait()
        snapshot.unlink(missing_ok=True)
    if returncode:
        out.unlink(missing_ok=True)
        raise subprocess.CalledProcessError(returncode, zstd.args)
    with out.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if progress:
        progress(f'{name}: {added} files in archive, {out.stat().st_size / 1073741824:.2f} GiB compressed')
    return {'archive': name, 'files': added, 'bytes': out.stat().st_size, 'sha256': digest}


def stamp(name):
    """The UTC time an archive name carries, or None when the name is not ours."""
    if not name.startswith(PREFIX) or not name.endswith('.tar.zst'):
        return None
    try:
        return datetime.datetime.strptime(name[len(PREFIX):-len('.tar.zst')], '%Y%m%dT%H%M%SZ')
    except ValueError:
        return None


def retention(names, keep=4, months=6, now=None):
    """Which remote archives to keep: the newest `keep`, plus the earliest one of each of the last `months`
    months. Everything else is deleted. It never keeps fewer than `keep` and never deletes a name it cannot
    read a time from, because that name is not one this script wrote."""
    mine, foreign = [], []
    for name in names:
        (mine if stamp(name) else foreign).append(name)
    mine.sort(key=stamp, reverse=True)
    keep_names = mine[:max(0, keep)]
    now = now or datetime.datetime.now(datetime.timezone.utc)
    seen_months = set()
    for name in reversed(mine):
        when = stamp(name)
        if (now.year - when.year) * 12 + (now.month - when.month) > months:
            continue
        key = (when.year, when.month)
        if key not in seen_months:
            seen_months.add(key)
            keep_names.append(name)
    keep_set = set(keep_names) | set(foreign)
    return sorted(keep_set), sorted(set(names) - keep_set)


def open_archive(path):
    """Open an archive for reading. Python's tarfile has no zstd, so the decompression is a pipe."""
    if str(path).endswith('.zst'):
        child = subprocess.Popen([ZSTD[0], '-d', '-c', '-q', str(path)], stdout=subprocess.PIPE)
        try:
            return tarfile.open(fileobj=child.stdout, mode='r|'), child
        except BaseException:
            child.stdout.close()
            child.terminate()
            child.wait()
            raise
    return tarfile.open(path, mode='r'), None


@contextlib.contextmanager
def reading(path):
    """Read and validate the entire compressed stream, closing the pipe on every path."""
    archive, child = open_archive(path)
    try:
        yield archive
        if child:
            # tar can stop at its end marker before zstd checks the trailer.
            while child.stdout.read(1 << 20):
                pass
            if child.wait():
                raise ValueError('backup decompressor exited unsuccessfully')
    finally:
        archive.close()
        if child:
            child.stdout.close()
            if child.poll() is None:
                child.terminate()
            child.wait()


def unsafe(member):
    """Why this member must not be extracted, or None when it may.  What a backup holds is files and
    directories under `artifacts/`, so anything else is not a backup - it is a way to write elsewhere."""
    name = PurePosixPath(member.name)
    if name.is_absolute() or len(name.parts) < 2 or name.parts[0] != 'artifacts':
        return f'{member.name!r} is not a path under artifacts/'
    if '.' in name.parts or '..' in name.parts:
        return f'{member.name!r} reaches outside artifacts/'
    if member.issym() or member.islnk():
        link = PurePosixPath(member.linkname)
        if link.is_absolute() or '..' in link.parts:
            return f'{member.name!r} links to {member.linkname!r}, which is outside the tree'
    if member.islnk() or member.issym() or member.isfile() or member.isdir():
        return None
    return f'{member.name!r} is neither a file, a directory, nor a link inside the tree'


def extract(archive, into):
    """Extract member by member, refusing the first one that does not belong.

    Require tarfile's data filter (also backported to maintained Python 3.10 releases), plus the
    narrower artifacts boundary. Restores must use a private directory with no concurrent writers."""
    if not hasattr(tarfile, 'data_filter'):
        raise ValueError('safe extraction needs tarfile.data_filter; use a security-patched Python or Python 3.12+')
    base = Path(into).resolve()
    boundary = base / 'artifacts'
    written = 0
    while True:
        member = archive.next()
        if member is None:
            break
        reason = unsafe(member)
        if reason:
            raise ValueError(f'the archive holds something a backup does not: {reason}')
        destinations = [base / member.name]
        if member.islnk():
            destinations.append(base / member.linkname)
        elif member.issym():
            destinations.append((base / member.name).parent / member.linkname)
        if any(not path.resolve().is_relative_to(boundary) for path in destinations):
            raise ValueError(f'{member.name!r} reaches outside artifacts/ through a path or link')
        try:
            archive.extract(member, path=into, filter='data')
        except tarfile.FilterError as error:
            raise ValueError(f'unsafe backup member: {error}') from error
        written += 1
    return written


def record_path(root):
    return Path(root) / RECORD


def save(root, record):
    path = record_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    record.setdefault('schema_version', SCHEMA_VERSION)
    record.setdefault('set', SET)
    record['at'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    os.chmod(path, 0o600)
    return path


def load(root):
    path = record_path(root)
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return saved if isinstance(saved, dict) else None


def age_days(record, now=None):
    at = record.get('at')
    if not at:
        return None
    then = datetime.datetime.fromisoformat(at)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if then.tzinfo is None:
        then = then.replace(tzinfo=datetime.timezone.utc)
    return max(0.0, (now - then).total_seconds() / 86400)


def line(record, now=None):
    """One line for `doctor`. It says what is stored, where, and how old the record is."""
    days = age_days(record, now)
    size = record.get('bytes') or 0
    age = 'no time recorded' if days is None else f'{days:.1f} days ago'
    verified = record.get('verify') or {}
    check = verified.get('at') and 'verified' if verified.get('sha256_match') else 'not verified'
    return (f"set {record.get('set', '?')}: {record.get('files', '?')} files, {size / 1073741824:.2f} GiB "
            f"compressed to {record.get('archive', '?')} at {record.get('destination', '?')}, {age}, {check}")


EXECUTION_SCOPE = 'execution-operations-v1'
_EXEC_DB = 'execution/execution.sqlite'
_LAUNCH_DB = 'execution/launches/launches.sqlite'
_PLAN_DB = 'operation-plans/plans.sqlite'
_JOB_DB = 'operations/operations.sqlite'
_DATABASES = {
    _EXEC_DB: ({1, 2}, {'runs', 'sessions', 'attempts', 'events', 'writer_leases'}),
    _LAUNCH_DB: ({0}, {'launches'}),
    _PLAN_DB: ({1}, {'plans', 'steps'}),
    _JOB_DB: ({0}, {'jobs', 'attempts', 'probe_workers'}),
}
_ARTIFACTS = {
    'execution': {'config', 'stage', 'candidate', 'workspace-checkpoint'},
    'operation-plans': {'fixtures', 'lifecycle-drafts'},
}
_LOCKS = {'execution': {'coordinator.lock'}, 'operation-plans': {'apply.lock'}}
_EXCLUSIONS = {'execution': {'workspaces', 'native'}, 'operation-plans': {'snapshots'}}


def _private(path, *, directory=False, control=False):
    import stat

    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(info.st_mode) or info.st_uid != os.getuid() or (not control and info.st_mode & 0o077)
            or (not directory and info.st_nlink != 1)):
        raise ValueError('snapshot members must be owner-only regular files or private directories')
    if path.resolve() != path:
        raise ValueError('snapshot members must not traverse symbolic links')
    return info


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _private_parents(path):
    if not path.exists():
        _private_parents(path.parent)
        path.mkdir(mode=0o700)
    _private(path, directory=True)


def _copy_private(source, target=None):
    original = _private(source)
    content = hashlib.sha256()
    size = 0
    if target is not None:
        _private_parents(target.parent)
    with contextlib.ExitStack() as stack:
        stream = stack.enter_context(os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb'))
        if _stamp(os.fstat(stream.fileno())) != _stamp(original):
            raise ValueError('snapshot source changed before opening')
        output = None
        if target is not None:
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            output = stack.enter_context(os.fdopen(fd, 'wb'))
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            content.update(chunk)
            size += len(chunk)
            if output is not None:
                output.write(chunk)
        if (_stamp(_private(source)) != _stamp(original)
                or _stamp(os.fstat(stream.fileno())) != _stamp(original) or size != original.st_size):
            raise ValueError('snapshot source changed during capture')
        if output is not None:
            output.flush()
            os.fsync(output.fileno())
    return {'bytes': size, 'sha256': content.hexdigest()}, _stamp(original)


def _private_tree(folder):
    _private(folder, directory=True)
    for entry in sorted(folder.iterdir()):
        if entry.is_dir() and not entry.is_symlink():
            yield from _private_tree(entry)
        else:
            _private(entry)
            yield entry


def _inventory(roots):
    files = {}
    missing = []
    for namespace, folder in roots.items():
        db = next(name for name in _DATABASES if name.startswith(namespace + '/'))
        db_name = Path(db).name
        if not folder.exists() and not folder.is_symlink():
            if namespace != 'operations':
                missing.append('missing:' + db)
            continue
        _private(folder, directory=True)
        names = {entry.name for entry in folder.iterdir()}
        if db_name in names:
            _private(folder / db_name)
            files[db] = folder / db_name
        else:
            missing.append('missing:' + db)
        if namespace == 'operations':
            jobs = folder / 'jobs'
            if jobs.is_symlink() or (jobs.exists() and (not jobs.is_dir() or any(jobs.iterdir()))):
                missing.append('uncovered:operations/jobs')
            continue  # Management authentication and credentials are outside this scope.
        for name in sorted(names - {db_name}):
            entry = folder / name
            if name in _LOCKS.get(namespace, ()) or name in {db_name + s for s in ('-wal', '-shm', '-journal')}:
                _private(entry, control=name in _LOCKS.get(namespace, ()))
            elif namespace == 'execution' and name == 'launches':
                _private(entry, directory=True)
                for child in sorted(entry.iterdir()):
                    if child.name == 'launches.sqlite':
                        _private(child)
                        files[_LAUNCH_DB] = child
                    elif child.name in ('launches.sqlite-wal', 'launches.sqlite-shm', 'launches.sqlite-journal'):
                        _private(child)
                    else:
                        missing.append(f'uncovered:execution/launches/{child.name}')
            elif name in _ARTIFACTS.get(namespace, ()):
                for member in _private_tree(entry):
                    files[f'{namespace}/{member.relative_to(folder).as_posix()}'] = member
            elif name in _EXCLUSIONS.get(namespace, ()):
                _private(entry, directory=True)
                if name != 'snapshots' and any(entry.iterdir()):
                    missing.append(f'quiescence-unverified:{namespace}/{name}')
            else:
                missing.append(f'uncovered:{namespace}/{name}')
    return files, missing


def _snapshot_locks(roots, stack):
    issues = []
    for namespace, lock_names in _LOCKS.items():
        for name in lock_names:
            path = roots[namespace] / name
            if not path.exists() and not path.is_symlink():
                continue
            _private(path, control=True)
            lock = stack.enter_context(os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb'))
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                issues.append(f'unquiesced:{namespace}/{name}')
    return issues


def _artifact_issues(connection, files, folder):
    from agentiac.execution.contracts import digest

    issues = []
    for (reference,) in connection.execute('SELECT DISTINCT profile_digest FROM runs'):
        name = f'execution/config/{reference}'
        path = folder / name
        if (not isinstance(reference, str) or not re.fullmatch(r'[a-f0-9]{64}', reference)
                or name not in files or files[name]['bytes'] > 131072):
            issues.append('missing-or-invalid-execution-config')
            continue
        try:
            config = json.loads(path.read_bytes())
            valid = digest(config) == reference
        except (ValueError, TypeError):
            valid = False
        if not valid:
            issues.append('execution-config-digest-mismatch')
    for name, record in files.items():
        if name.startswith('execution/candidate/') and PurePosixPath(name).name != record['sha256']:
            issues.append('execution-candidate-digest-mismatch')
    return issues


def _sqlite_snapshot_status(connection, name):
    versions, required = _DATABASES[name]
    schema = connection.execute("SELECT type, name FROM sqlite_master").fetchall()
    if (connection.execute('PRAGMA user_version').fetchone()[0] not in versions
            or not required <= {table for kind, table in schema if kind == 'table'}
            or connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)]
            or connection.execute('PRAGMA foreign_key_check').fetchone() is not None):
        raise ValueError(f'invalid SQLite snapshot: {name}')
    if name == _EXEC_DB:
        active = (connection.execute("SELECT 1 FROM sessions WHERE state != 'terminated' LIMIT 1").fetchone()
                  or connection.execute("SELECT 1 FROM writer_leases WHERE writer_active = 1 LIMIT 1").fetchone()
                  or connection.execute("SELECT 1 FROM runs WHERE state IN ('active','integrating','cancelling',"
                                        "'needs_attention') LIMIT 1").fetchone())
        handles = connection.execute('SELECT count(*) FROM sessions WHERE handle IS NOT NULL').fetchone()[0]
    elif name == _LAUNCH_DB:
        active = connection.execute('SELECT 1 FROM launches WHERE container_id IS NULL LIMIT 1').fetchone()
        handles = connection.execute('SELECT count(*) FROM launches WHERE container_id IS NOT NULL').fetchone()[0]
    elif name == _PLAN_DB:
        active = connection.execute("SELECT 1 FROM plans WHERE state IN ('applying','retryable') LIMIT 1").fetchone()
        handles = 0
    else:
        active = connection.execute("SELECT 1 FROM jobs WHERE status IN ('running','cancel_requested',"
                                    "'needs_attention') LIMIT 1").fetchone()
        handles = 0
    return bool(active), handles


def _readonly(path, *, immutable=False):
    mode = '?mode=ro' + ('&immutable=1' if immutable else '')
    conn = sqlite3.connect(path.as_uri() + mode, uri=True, timeout=5)
    conn.execute('PRAGMA trusted_schema=OFF')
    return contextlib.closing(conn)


def _new_private_destination(destination, forbidden):
    destination = Path(destination).absolute()
    if (destination.resolve() != destination or not destination.parent.is_dir()
            or any(destination.is_relative_to(path) for path in forbidden)):
        raise ValueError('snapshot destination must be a fresh local directory outside the source and Site')
    destination.mkdir(mode=0o700)
    return destination


def _snapshot_manifest(folder, data):
    from agentiac.management.snapshots import fsync, write_manifest

    for directory, _, _ in os.walk(folder, topdown=False):
        fsync(directory)
    write_manifest(folder, data)
    fsync(folder)
    fsync(folder.parent)


def _native_quiescent(execution_root, snapshot_root, manifest_files, issues):
    if _EXEC_DB not in manifest_files or _LAUNCH_DB not in manifest_files:
        return False
    if any(issue == 'source-inventory-changed'
           or issue.startswith(('unquiesced:execution/', 'unquiesced-sidecars:execution/', 'source-database-changed:execution/'))
           for issue in issues):
        return False
    with _readonly(snapshot_root / _LAUNCH_DB, immutable=True) as conn:
        if conn.execute('SELECT 1 FROM launches WHERE container_id IS NULL LIMIT 1').fetchone():
            return False
        bound = {row[0] for row in conn.execute('SELECT launch_id FROM launches WHERE container_id IS NOT NULL')}
    native_dir = execution_root / 'native'
    if native_dir.is_dir():
        for child in native_dir.iterdir():
            if child.is_symlink() or not child.is_dir() or child.name not in bound:
                return False
    return True


def execution_snapshot(root, destination, *, plan_root=None, operations=None):
    """Export an operator-selected local snapshot using a stable cut across ledgers and artifacts."""
    from agentiac.management.snapshots import fsync

    root = Path(root).resolve()
    plan_root = Path(plan_root or root).resolve()
    jobs = Path(operations).absolute() if operations is not None else root / 'private/management'
    roots = {'execution': root / 'artifacts/execution', 'operation-plans': plan_root / 'artifacts/operation-plans',
             'operations': jobs}
    for folder in roots.values():
        if folder.resolve() != folder:
            raise ValueError('snapshot source must not traverse a symbolic link')
    destination = _new_private_destination(destination, (root, plan_root, jobs))
    pending = destination / '.incomplete'
    pending.touch(mode=0o600, exist_ok=False)
    fsync(pending)
    fsync(destination)
    files, issues = _inventory(roots)
    manifest_files = {}
    original_artifacts = {}
    with contextlib.ExitStack() as stack:
        issues.extend(_snapshot_locks(roots, stack))
        observers = {}
        for name, path in files.items():
            if name not in _DATABASES:
                continue
            sidecars = [path.with_name(path.name + suffix) for suffix in ('-wal', '-shm', '-journal')]
            present = tuple(side.exists() or side.is_symlink() for side in sidecars)
            for side, exists in zip(sidecars, present):
                if exists:
                    _private(side)
            wal, shm, journal = present
            if journal or wal != shm:
                issues.append('unquiesced-sidecars:' + name)
                continue
            source = stack.enter_context(_readonly(path, immutable=not wal))
            version = source.execute('PRAGMA data_version').fetchone()[0]
            stamp = _stamp(_private(path))
            source.execute('BEGIN')
            source.execute('SELECT count(*) FROM sqlite_master').fetchone()
            observers[name] = source, version, stamp, sidecars, present
        for name, path in files.items():
            target = destination / name
            if name in _DATABASES:
                if name not in observers:
                    continue
                source = observers[name][0]
                _private_parents(target.parent)
                target.touch(mode=0o600, exist_ok=False)
                with contextlib.closing(sqlite3.connect(target)) as copy:
                    copy.execute('PRAGMA trusted_schema=OFF')
                    source.backup(copy, pages=256)
                    copy.execute('PRAGMA journal_mode=DELETE')
                    active, _ = _sqlite_snapshot_status(copy, name)
                if active:
                    issues.append('unquiesced:' + name)
                fsync(target)
                manifest_files[name] = _copy_private(target)[0]
            else:
                record, stamp = _copy_private(path, target)
                manifest_files[name] = record
                original_artifacts[name] = record, stamp
        if _EXEC_DB in manifest_files:
            with _readonly(destination / _EXEC_DB, immutable=True) as copy:
                issues.extend(_artifact_issues(copy, manifest_files, destination))
        inventory_after, issues_after = _inventory(roots)
        if files != inventory_after or set(issues_after) - set(issues):
            issues.append('source-inventory-changed')
        for name, original in original_artifacts.items():
            if _copy_private(files[name]) != original:
                issues.append('source-artifact-changed:' + name)
        for name, (source, version, stamp, sidecars, present) in observers.items():
            source.rollback()
            if (source.execute('PRAGMA data_version').fetchone()[0] != version
                    or _stamp(_private(files[name])) != stamp
                    or tuple(side.exists() or side.is_symlink() for side in sidecars) != present):
                issues.append('source-database-changed:' + name)
    if ('quiescence-unverified:execution/native' in issues
            and _native_quiescent(roots['execution'], destination, manifest_files, issues)):
        issues.remove('quiescence-unverified:execution/native')

    result = {'version': 1, 'scope': EXECUTION_SCOPE, 'status': 'incomplete' if issues else 'complete',
              'coverage': sorted(manifest_files), 'incomplete': sorted(set(issues)), 'files': manifest_files}
    _snapshot_manifest(destination, result)
    if not issues:
        pending.unlink()
        fsync(destination)
    return result


def _archive_member(name):
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (not path.is_absolute() and len(path.parts) >= 2 and name == path.as_posix()
            and all(part not in ('.', '..') for part in path.parts)
            and (name in _DATABASES or (len(path.parts) >= 3 and path.parts[1] in _ARTIFACTS.get(path.parts[0], ()))))


def _verify_execution(folder):
    if folder.resolve() != folder:
        raise ValueError('snapshot path must not traverse a symbolic link')
    _private(folder, directory=True)
    if (folder / '.incomplete').exists():
        raise ValueError('incomplete execution snapshot')
    manifest = folder / 'manifest.json'
    if _private(manifest).st_size > 16 * 1024**2:
        raise ValueError('snapshot manifest exceeds its size limit')
    result = json.loads(manifest.read_text())
    if (not isinstance(result, dict) or result.get('scope') != EXECUTION_SCOPE or type(result.get('version')) is not int
            or result['version'] != 1):
        raise ValueError('unsupported execution snapshot manifest')
    if result.get('status') != 'complete' or result.get('incomplete') != []:
        raise ValueError('incomplete execution snapshot')
    records = result.get('files')
    if (not isinstance(records, dict) or not {_EXEC_DB, _PLAN_DB} <= records.keys()
            or not all(_archive_member(name) for name in records)
            or result.get('coverage') != sorted(records)):
        raise ValueError('invalid execution snapshot coverage')
    actual = {path.relative_to(folder).as_posix() for path in _private_tree(folder)}
    if actual != {*records, 'manifest.json'}:
        raise ValueError('snapshot manifest does not match archive members')
    handles = 0
    for name, record in records.items():
        file = folder / name
        if _copy_private(file)[0] != record:
            raise ValueError('snapshot checksum or size mismatch')
        if name in _DATABASES:
            try:
                with _readonly(file, immutable=True) as conn:
                    busy, count = _sqlite_snapshot_status(conn, name)
                    if name == _EXEC_DB and _artifact_issues(conn, records, folder):
                        raise ValueError('incomplete snapshot has missing or invalid execution artifacts')
            except sqlite3.Error as error:
                raise ValueError('invalid SQLite snapshot') from error
            if busy:
                raise ValueError('incomplete snapshot contains active execution or operations')
            handles += count
    return result, handles


def restore_execution(snapshot, destination, *, root=None):
    """Materialize only in a fresh quarantine and validate the copy against its own manifest."""
    snapshot = Path(snapshot).absolute()
    result, handles = _verify_execution(snapshot)
    forbidden = (snapshot,) if root is None else (snapshot, Path(root).resolve())
    into = _new_private_destination(destination, forbidden)
    quarantine = into / 'quarantine'
    quarantine.mkdir(mode=0o700)
    for name, record in result['files'].items():
        if _copy_private(snapshot / name, quarantine / name)[0] != record:
            raise ValueError('archive changed during restore')
    _snapshot_manifest(quarantine, result)
    restored, restored_handles = _verify_execution(quarantine)
    if restored != result or restored_handles != handles:
        raise ValueError('restored data differs from the snapshot')
    report = {'status': 'verified', 'scope': EXECUTION_SCOPE, 'members': len(result['files']),
              'execution_handles_quarantined': handles, 'activation': 'owner-review-required'}
    from agentiac.management.snapshots import fsync
    path = into / 'verification.json'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(report, stream, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fsync(into)
    return report
