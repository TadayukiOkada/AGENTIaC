"""Version-one execution declarations and legal state transitions."""
from dataclasses import asdict, dataclass
from enum import StrEnum
import hashlib
from pathlib import PurePosixPath
import re
from uuid import UUID

from agentiac.identities import canonical_json

VERSION = 1


class Conflict(ValueError):
    """A request key, revision, epoch or state no longer matches."""


class SchemaError(ValueError):
    """The database cannot be opened by this version."""


class RunState(StrEnum):
    QUEUED = 'queued'
    ACTIVE = 'active'
    INTEGRATING = 'integrating'
    CANCELLING = 'cancelling'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    CANCELLED = 'cancelled'
    NEEDS_ATTENTION = 'needs_attention'


class TaskState(StrEnum):
    BLOCKED = 'blocked'
    READY = 'ready'
    RUNNING = 'running'
    VERIFYING = 'verifying'
    CANCELLING = 'cancelling'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    SKIPPED = 'skipped'
    CANCELLED = 'cancelled'
    NEEDS_ATTENTION = 'needs_attention'


class SessionState(StrEnum):
    PREPARED = 'prepared'
    STARTING = 'starting'
    LIVE = 'live'
    STOPPING = 'stopping'
    SUSPENDED = 'suspended'
    TERMINATED = 'terminated'
    UNKNOWN = 'unknown'


RUN_EDGES = {
    'queued': ('active', 'cancelling'), 'active': ('integrating', 'succeeded', 'failed', 'cancelling', 'needs_attention'),
    'integrating': ('succeeded', 'needs_attention'), 'cancelling': ('cancelled', 'needs_attention'),
    'needs_attention': ('active', 'failed', 'cancelling'),
}
TASK_EDGES = {
    'blocked': ('ready', 'skipped', 'cancelled'), 'ready': ('running', 'cancelled'),
    'running': ('verifying', 'cancelling', 'needs_attention', 'ready', 'failed'),
    'verifying': ('succeeded', 'failed', 'ready', 'cancelling'),
    'cancelling': ('cancelled', 'needs_attention'), 'needs_attention': ('ready', 'failed', 'cancelled'),
}
SESSION_EDGES = {
    'prepared': ('starting', 'terminated'), 'starting': ('live', 'unknown', 'terminated'),
    'live': ('suspended', 'stopping', 'terminated', 'unknown'),
    'suspended': ('live', 'terminated'), 'stopping': ('terminated', 'unknown'),
    'unknown': ('live', 'terminated'),
}


def text_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,191}', value):
        raise ValueError('expected a canonical metadata identifier')
    return value


def request_key(value):
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError('expected a canonical request UUID')
    return value


def hash_id(value, size=64):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{' + str(size) + '}', value):
        raise ValueError('expected canonical lowercase hex identifier')
    return value


def document(value):
    return canonical_json(value)


def digest(value):
    return hashlib.sha256(document(value).encode()).hexdigest()


def bounded_int(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('integer is outside execution bounds')
    return value


@dataclass(frozen=True)
class RunSpecV1:
    repo_id: str
    base_commit: str
    profile: str
    goal_ref: str
    mode: str
    deadline_s: int
    schema_version: int = VERSION

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != VERSION:
            raise ValueError('unsupported run spec version')
        for value in (self.repo_id, self.profile, self.goal_ref):
            text_id(value)
        if not isinstance(self.base_commit, str) or len(self.base_commit) not in (40, 64):
            raise ValueError('invalid base commit')
        hash_id(self.base_commit, len(self.base_commit))
        if self.mode not in ('read_only', 'workspace_write'):
            raise ValueError('invalid execution mode')
        bounded_int(self.deadline_s, 1, 86400)


@dataclass(frozen=True)
class TaskSpecV1:
    id: str
    depends_on: tuple[str, ...]
    role: str
    inputs: tuple[str, ...]
    expected_outputs: tuple[str, ...]
    verification_id: str
    write_scope: tuple[str, ...]
    timeout_s: int

    def __post_init__(self):
        text_id(self.id)
        text_id(self.role)
        text_id(self.verification_id)
        bounded_int(self.timeout_s, 1, 86400)
        for items in (self.depends_on, self.inputs, self.expected_outputs, self.write_scope):
            if type(items) is not tuple or len(items) > 32 or len(set(items)) != len(items):
                raise ValueError('invalid or duplicate task list')
        for value in (*self.depends_on, *self.inputs, *self.expected_outputs):
            text_id(value)
        for value in self.write_scope:
            if not isinstance(value, str) or '\\' in value or '\0' in value:
                raise ValueError('invalid write scope')
            path = PurePosixPath(value)
            if path.is_absolute() or not path.parts or '..' in path.parts or str(path) != value or '.git' in path.parts:
                raise ValueError('write scope must be a canonical repo-relative prefix')


@dataclass(frozen=True)
class Run:
    run_id: str
    spec: RunSpecV1
    actor_id: str
    profile_digest: str
    policy_rev: str
    state: RunState
    revision: int
    owner_epoch: int
    deadline_at: float


@dataclass(frozen=True)
class Event:
    seq: int
    ts: str
    kind: str
    run_id: str
    actor_id: str
    task_id: str | None = None
    attempt_id: int | None = None
    state_from: str | None = None
    state_to: str | None = None
    reason_code: str | None = None
    artifact_ref: str | None = None
    v: int = VERSION


@dataclass(frozen=True)
class EventPage:
    items: tuple[Event, ...]
    next_after: int


def graph_document(tasks, spec, roles, recipes):
    by_id = {task.id: task for task in tasks}
    if not tasks or len(tasks) != len(by_id):
        raise ValueError('missing or duplicate graph tasks')
    dependencies = {}
    for task in tasks:
        if (task.role not in roles or task.verification_id not in recipes
                or task.timeout_s > spec.deadline_s or spec.mode == 'read_only' and task.write_scope):
            raise ValueError('task exceeds its resolved execution profile')
        dependencies[task.id] = set(task.depends_on)
        if not dependencies[task.id] <= by_id.keys():
            raise ValueError('unknown graph dependency')
    from graphlib import CycleError, TopologicalSorter
    try:
        tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise ValueError('cyclic graph dependencies') from error
    result = [asdict(task) for task in sorted(tasks, key=lambda task: task.id)]
    if len(document(result).encode()) > 65536:
        raise ValueError('graph exceeds 64 KiB')
    return result


@dataclass(frozen=True)
class RuntimeHandle:
    native_id: str
    boot_id: str
    uid: int
    pid: int
    start_ticks: int

    def __post_init__(self):
        text_id(self.native_id)
        text_id(self.boot_id)
        bounded_int(self.uid, 0, 2**32 - 1)
        bounded_int(self.pid, 1, 2**31 - 1)
        bounded_int(self.start_ticks, 1, 2**63 - 1)


@dataclass(frozen=True)
class Attempt:
    run_id: str
    task_id: str
    attempt_no: int
    graph_rev: int
    owner_epoch: int
    runtime_pin: str
    config_id: str
    workspace_id: str | None
    start_key: str
    state: str
    revision: int


@dataclass(frozen=True)
class Session:
    session_id: str
    run_id: str | None
    task_id: str | None
    attempt_no: int | None
    state: SessionState
    workspace_id: str | None
    revision: int
    handle: RuntimeHandle | None
    config_ref: str


@dataclass(frozen=True)
class WriterLease:
    session_id: str
    workspace_id: str
    epoch: int
    deadline_at: float
    writer_active: bool


@dataclass(frozen=True)
class IntegrationIntent:
    ref_id: str
    old_commit: str
    new_commit: str

    def __post_init__(self):
        text_id(self.ref_id)
        for value in (self.old_commit, self.new_commit):
            if not isinstance(value, str) or len(value) not in (40, 64):
                raise ValueError('invalid integration commit')
            hash_id(value, len(value))
        if len(self.old_commit) != len(self.new_commit) or self.old_commit == self.new_commit:
            raise ValueError('integration requires two distinct commits in the same object format')
