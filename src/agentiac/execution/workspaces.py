"""Isolated Git worktrees, scoped deltas, and immutable candidate publication."""
from collections import defaultdict
from dataclasses import dataclass, replace
import fcntl
import heapq
import os
from pathlib import Path
import subprocess
import tempfile

from .contracts import Conflict, IntegrationIntent, digest, hash_id, request_key, text_id
from .graph import covered, path_id


_REGULAR = frozenset(('100644', '100755'))
_GIT_CONFIG = (
    '-c', 'core.hooksPath=/dev/null', '-c', 'core.fsmonitor=false',
    '-c', 'commit.gpgsign=false', '-c', 'rerere.enabled=false',
    '-c', 'submodule.recurse=false', '-c', 'core.autocrlf=false',
)
_GIT_AUTHOR = {
    'GIT_AUTHOR_NAME': 'AGENTIaC', 'GIT_AUTHOR_EMAIL': 'candidate@agentiac.invalid',
    'GIT_COMMITTER_NAME': 'AGENTIaC', 'GIT_COMMITTER_EMAIL': 'candidate@agentiac.invalid',
    'GIT_AUTHOR_DATE': '2000-01-01T00:00:00Z', 'GIT_COMMITTER_DATE': '2000-01-01T00:00:00Z',
}


@dataclass(frozen=True)
class Change:
    id: str
    scope: tuple[str, ...]
    depends_on: tuple[str, ...] = ()

    def __post_init__(self):
        text_id(self.id)
        if (not self.scope or len(self.scope) > 32 or len(set(self.scope)) != len(self.scope)
                or len(set(self.depends_on)) != len(self.depends_on)):
            raise ValueError('invalid worktree scope or dependencies')
        for path in self.scope:
            path_id(path)
        for parent in self.depends_on:
            text_id(parent)


@dataclass(frozen=True)
class FrozenChange:
    change: Change
    parent: str
    commit: str
    delta_digest: str


def _intersect(a, b):
    return any(covered(path, b) for path in a) or any(covered(path, a) for path in b)


def ordered_changes(changes, *, serialize_overlaps=False):
    """Sort by dependency/task ID and require a serial order for overlapping writers."""
    nodes = tuple(changes)
    by_id = {change.id: change for change in nodes}
    if not nodes or len(nodes) != len(by_id) or len(nodes) > 8:
        raise ValueError('worktree graph requires distinct bounded writers')
    successor = defaultdict(list)
    missing = {}
    for item in nodes:
        if not set(item.depends_on) <= by_id.keys():
            raise ValueError('unknown worktree dependency')
        missing[item.id] = len(item.depends_on)
        for dependency in item.depends_on:
            successor[dependency].append(item.id)
    ready = [name for name, count in missing.items() if not count]
    heapq.heapify(ready)
    result, preceding = [], {}
    while ready:
        key = heapq.heappop(ready)
        current = by_id[key]
        predecessors = set(current.depends_on)
        for parent in current.depends_on:
            predecessors.update(preceding[parent])
        for earlier in result:
            if earlier.id not in predecessors and _intersect(earlier.scope, current.scope):
                if not serialize_overlaps:
                    raise ValueError('overlapping writer scopes require a dependency')
                current = replace(current, depends_on=(*current.depends_on, earlier.id))
                predecessors.add(earlier.id)
                predecessors.update(preceding[earlier.id])
        preceding[key] = predecessors
        result.append(current)
        for child in successor[key]:
            missing[child] -= 1
            if not missing[child]:
                heapq.heappush(ready, child)
    if len(result) != len(nodes):
        raise ValueError('worktree dependency cycle')
    return tuple(result)


class WorkspaceManager:
    def __init__(self, root, repo, run_id, base):
        request_key(run_id)
        if len(base) not in (40, 64):
            raise ValueError('invalid base commit length')
        hash_id(base, len(base))
        self.root = Path(root).absolute()
        self.repo = Path(repo).absolute()
        self.private = self.root / 'git'
        self.run_id = run_id
        self.base = base
        self.ref = f'refs/agentiac/candidates/{run_id}'
        self.ref_id = f'candidate:{run_id}'

    @staticmethod
    def _git(path, *args, data=None, env=None, allowed=(0,)):
        environment = {name: value for name, value in os.environ.items() if not name.startswith('GIT_')}
        environment.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null',
                           GIT_TERMINAL_PROMPT='0', LC_ALL='C')
        environment.update(_GIT_AUTHOR)
        environment.update(env or {})
        proc = subprocess.run(['git', '-C', str(path), *_GIT_CONFIG, *args], input=data,
                              capture_output=True, timeout=30, env=environment)
        if proc.returncode not in allowed:
            raise ValueError(f'Git {args[0]} failed in the candidate workspace')
        return proc

    def _oid(self, data):
        return hash_id(data.decode().strip(), len(self.base))

    def prepare(self):
        self.root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.parent.is_symlink():
            raise ValueError('candidate worktrees require a private directory')
        self.root.parent.chmod(0o700)
        self.root.mkdir(exist_ok=True, mode=0o700)
        info = self.root.lstat()
        if self.root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('candidate worktrees require a private directory')
        with os.fdopen(os.open(self.root / 'prepare.lock', os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._prepare_git()

    def _prepare_git(self):
        if self.private.is_symlink():
            raise ValueError('private Git directory is a symlink')
        self.private.mkdir(mode=0o700, exist_ok=True)
        if not (self.private / '.git').is_dir():
            format_name = 'sha1' if len(self.base) == 40 else 'sha256'
            self._git(self.private, 'init', '--quiet', '--template=', f'--object-format={format_name}')
        if self._git(self.private, 'cat-file', '-e', self.base + '^{commit}', allowed=(0, 1, 128)).returncode:
            self._git(self.private, '-c', 'protocol.file.allow=always', 'fetch', '--quiet',
                      '--no-write-fetch-head', '--no-tags', '--no-recurse-submodules', str(self.repo), self.base)
        self._git(self.private, 'cat-file', '-e', self.base + '^{commit}')

    def _checkout(self, label, base):
        text_id(label)
        path = self.root / label
        if path.is_symlink():
            raise ValueError('workspace checkout is a symlink')
        if not path.exists():
            with (self.root / 'prepare.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists():
                    self._git(self.private, 'worktree', 'add', '--quiet', '--detach', str(path), base)
        else:
            # Only reuse a worktree registered in the private repository.
            common = self._git(path, 'rev-parse', '--path-format=absolute', '--git-common-dir').stdout
            if Path(os.fsdecode(common.rstrip(b'\n'))) != self.private / '.git':
                raise ValueError('worktree is not registered in the private Git repository')
        return path

    def snapshot(self, label, base):
        """Create a private worktree inode for the role's frozen input."""
        path = self._checkout(label, base)
        if self._oid(self._git(path, 'rev-parse', 'HEAD').stdout) != base:
            raise ValueError('snapshot moved from its checkpoint')
        return path

    def freeze(self, task, base, files, scope, *, depends_on=(), workspace=None):
        """Build a commit from scoped file changes using a private, temporary index."""
        self.prepare()
        change = Change(task, tuple(scope), tuple(depends_on))
        path = self._checkout(workspace or f'driver-{task}', base)
        prior_head = self._oid(self._git(path, 'rev-parse', 'HEAD').stdout)
        if not files or any(not covered(path_id(name), change.scope) for name in files):
            raise ValueError('candidate contains out-of-scope changes')
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            env = {'GIT_INDEX_FILE': str(Path(directory) / 'index')}
            self._git(path, 'read-tree', base, env=env)
            for name, entry in sorted(files.items()):
                if entry is None:
                    self._git(path, 'update-index', '--force-remove', '--', name, env=env)
            for name, entry in sorted(files.items()):
                if entry is not None:
                    data, executable = entry
                    blob = self._oid(self._git(path, 'hash-object', '-w', '--no-filters', '--stdin', data=data).stdout)
                    mode = '100755' if executable else '100644'
                    self._git(path, 'update-index', '--add', '--cacheinfo', mode, blob, name, env=env)
            tree = self._oid(self._git(path, 'write-tree', env=env).stdout)
        commit = self._commit(path, tree, base, f'Candidate {task}')
        interface = self._delta(base, commit, change.scope)
        if prior_head not in (base, commit) or self._git(path, 'status', '--porcelain').stdout:
            raise Conflict('writer checkout moved from its clean checkpoint')
        if prior_head != commit:
            self._git(path, 'reset', '--hard', commit)
        return FrozenChange(change, base, commit, interface)

    def _commit(self, path, tree, parent, message):
        return self._oid(self._git(path, 'commit-tree', tree, '-p', parent, '-m', message).stdout)

    def _delta(self, parent, commit, scope):
        result = self._git(self.private, 'diff-tree', '--no-commit-id', '--raw', '-r', '-z',
                           '--no-renames', '--no-abbrev', parent, commit).stdout
        items = result.rstrip(b'\0').split(b'\0') if result else []
        if not items or len(items) % 2:
            raise ValueError('candidate has no or invalid Git changes')
        bounded = []
        for header, raw_name in zip(items[::2], items[1::2]):
            name = path_id(raw_name.decode('utf-8'))
            old, new, old_oid, new_oid, status = header.decode().removeprefix(':').split()
            if not covered(name, scope) or {old, new} - (_REGULAR | {'000000'}):
                raise ValueError('candidate contains an out-of-scope or unsupported Git object')
            if status not in ('A', 'D', 'M'):
                raise ValueError('candidate has an unsupported Git delta')
            bounded.append((name, old, new, old_oid, new_oid))
        return digest(bounded)

    def integrate(self, changes, *, workspace="integration"):
        self.prepare()
        nodes = tuple(changes)
        by_id = {item.change.id: item for item in nodes}
        order = ordered_changes(item.change for item in nodes)
        path = self._checkout(workspace, self.base)
        # Only this dedicated workspace is reset. A durable intent is always recovered by publish().
        self._git(path, 'cherry-pick', '--abort', allowed=(0, 128))
        self._git(path, 'reset', '--hard', self.base)
        parent = self.base
        for change in order:
            item = by_id[change.id]
            parents = self._git(self.private, 'rev-list', '--parents', '-n', '1', item.commit).stdout.decode().split()
            if parents != [item.commit, item.parent] or self._delta(item.parent, item.commit, change.scope) != item.delta_digest:
                raise ValueError('candidate commit or interface delta changed')
            try:
                self._git(path, 'cherry-pick', '--no-commit', item.commit)
                tree = self._oid(self._git(path, 'write-tree').stdout)
                combined = self._commit(path, tree, parent, f'Integrate {change.id}')
                self._delta(parent, combined, change.scope)
                self._git(path, 'reset', '--hard', combined)
                parent = combined
            except (ValueError, subprocess.SubprocessError):
                self._git(path, 'cherry-pick', '--abort', allowed=(0, 128))
                self._git(path, 'reset', '--hard', parent)
                raise
        return parent

    def tree(self, commit):
        hash_id(commit, len(self.base))
        return self._oid(self._git(self.private, 'rev-parse', commit + '^{tree}').stdout)

    def assert_handoff(self, store, session_id, path, checkpoint):
        """A role can take the next writer only after the old process and checkout settle."""
        session = store.session(session_id)
        lease = store.lease(session_id)
        if session is None or session.state != 'terminated' or lease is None or lease.writer_active:
            raise Conflict('workspace writer has not been stopped and released')
        common = self._git(path, 'rev-parse', '--path-format=absolute', '--git-common-dir').stdout
        if Path(os.fsdecode(common.rstrip(b'\n'))) != self.private / '.git':
            raise Conflict('handoff checkout is outside the registered workspace')
        if (self._oid(self._git(path, 'rev-parse', 'HEAD').stdout) != checkpoint or
                self._git(path, 'status', '--porcelain', '--untracked-files=normal').stdout):
            raise Conflict('handoff requires the exact clean checkpoint')

    def current(self):
        if self._git(self.repo, 'symbolic-ref', '-q', self.ref, allowed=(0, 1)).returncode == 0:
            raise Conflict('candidate ref must not be symbolic')
        result = self._git(self.repo, 'rev-parse', '--verify', '--quiet', self.ref, allowed=(0, 1))
        return self._oid(result.stdout) if result.returncode == 0 else None

    def intent(self, commit, *, expected=None):
        hash_id(commit, len(self.base))
        current = self.current()
        if current != expected:
            raise Conflict('candidate ref changed before integration intent')
        return IntegrationIntent(self.ref_id, expected or '0' * len(self.base), commit)

    def publish(self, store, run, *, owner, epoch):
        """Compare old/new/other strictly against the durable Run intent."""
        intent = store.integration_intent(run.run_id)
        if intent is None or intent.ref_id != self.ref_id or run.run_id != self.run_id or run.state != 'integrating':
            raise Conflict('no matching integration intent')
        store.assert_integration(run.run_id, run.revision, owner=owner, epoch=epoch)
        previous = intent.old_commit if intent.old_commit != '0' * len(self.base) else None
        try:
            current = self.current()
            if current == previous:
                self.prepare()
                self._git(self.repo, '-c', 'protocol.file.allow=always', 'fetch', '--quiet',
                          '--no-write-fetch-head', '--no-tags', '--no-recurse-submodules',
                          str(self.private), intent.new_commit)
                store.assert_integration(run.run_id, run.revision, owner=owner, epoch=epoch)
                self._git(self.repo, 'update-ref', '--no-deref', self.ref, intent.new_commit, intent.old_commit)
                current = self.current()
        except (ValueError, subprocess.SubprocessError):
            try:
                current = self.current()
            except (ValueError, subprocess.SubprocessError):
                current = None
        state = 'succeeded' if current == intent.new_commit else 'needs_attention'
        reason = 'candidate_published' if state == 'succeeded' else 'candidate_ref_changed'
        return store.cas_transition(run.run_id, run.revision, state, owner=owner, epoch=epoch,
                                    artifact=intent.new_commit, reason=reason)
