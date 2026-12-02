"""Validation and deterministic scheduling of bounded read-only graphs."""
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import PurePosixPath

from .contracts import TaskSpecV1, bounded_int, graph_document


ROLES = ('researcher', 'reviewer', 'selector', 'integrator')
RECIPES = ('inspect',)
SERIAL_IDS = frozenset(('planner', 'executor', 'verifier', 'reviewer'))
TERMINAL = frozenset(('succeeded', 'failed', 'skipped', 'cancelled'))


@dataclass(frozen=True)
class GraphLimits:
    max_tasks: int = 16
    max_depth: int = 4
    max_live: int = 1
    max_attempts: int = 2
    max_replans: int = 2
    max_messages_per_task: int = 8
    wall_time_s: int = 3600
    role_live: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        for field, maximum, minimum in (
            ('max_tasks', 32, 1), ('max_depth', 16, 1), ('max_live', 4, 1),
            ('max_attempts', 4, 1), ('max_replans', 4, 0), ('max_messages_per_task', 16, 1),
            ('wall_time_s', 86400, 1),
        ):
            bounded_int(getattr(self, field), minimum, maximum)
        seen = set()
        for role, count in self.role_live:
            if role not in ROLES or role in seen:
                raise ValueError('invalid or duplicate role budget')
            bounded_int(count, 1, self.max_live)
            seen.add(role)

    def cap(self, role):
        return dict(self.role_live).get(role, self.max_live)


def path_id(value):
    if not isinstance(value, str) or len(value) > 512 or '\\' in value or any(ord(c) < 32 for c in value):
        raise ValueError('invalid repository path')
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or set(path.parts) & {'..', '.git'} or str(path) != value:
        raise ValueError('path must be canonical and repo-relative')
    return value


def covered(path, scope):
    return any(path == prefix or path.startswith(prefix + '/') for prefix in scope)


@dataclass(frozen=True)
class GraphPlan:
    tasks: tuple[TaskSpecV1, ...]
    limits: GraphLimits
    scopes: tuple[tuple[str, tuple[str, ...]], ...]

    def scope(self, task_id):
        return dict(self.scopes)[task_id]

    def runnable(self, states, live, *, after_role=None):
        # Round-robin across roles; preserve topological order within each role.
        groups = {}
        running = Counter(live)
        for task in self.tasks:
            if states.get(task.id) in ('ready', 'blocked') and all(states[p] == 'succeeded' for p in task.depends_on):
                groups.setdefault(task.role, deque()).append(task)
        order = tuple(dict.fromkeys(task.role for task in self.tasks))
        if after_role in order:
            next_index = order.index(after_role) + 1
            order = (*order[next_index:], *order[:next_index])
        available = self.limits.max_live - sum(running.values())
        selected = []
        while available > 0 and groups:
            for role in order:
                if role not in groups:
                    continue
                if running[role] >= self.limits.cap(role):
                    del groups[role]
                    continue
                selected.append(groups[role].popleft())
                running[role] += 1
                available -= 1
                if not groups[role]:
                    del groups[role]
                if available == 0:
                    break
        return tuple(selected)


def validate_graph(tasks, spec, limits, scopes=None, *, parent_scope=None, roles=('researcher',)):
    tasks = tuple(tasks)
    if spec.mode != 'read_only' or not 1 <= len(tasks) <= limits.max_tasks:
        raise ValueError('graph requires a bounded read-only run')
    if spec.deadline_s > limits.wall_time_s or any(task.write_scope for task in tasks):
        raise ValueError('graph exceeds the wall-time or write budget')
    # An A16 coordinator must never mistake an investigation for its fixed workflow on rollback.
    if any(task.id in SERIAL_IDS for task in tasks):
        raise ValueError('task ID is reserved for serial execution')
    graph_document(tasks, spec, roles, RECIPES)
    by_id = {task.id: task for task in tasks}
    if scopes is None:
        scopes = {task.id: () for task in tasks}
    if set(scopes) != set(by_id):
        raise ValueError('every task requires an explicit read scope')
    scopes = {key: tuple(path_id(path) for path in items) for key, items in scopes.items()}
    children = {task.id: [] for task in tasks}
    indegree = {task.id: len(task.depends_on) for task in tasks}
    depth = dict.fromkeys(indegree, 1)
    for task in tasks:
        scope = scopes[task.id]
        if len(scope) > 32 or len(set(scope)) != len(scope):
            raise ValueError('invalid task read scope')
        if parent_scope is not None and any(not covered(path, parent_scope) for path in scope):
            raise ValueError('task read scope exceeds the approved profile')
        for parent in task.depends_on:
            if any(not covered(path, scopes[parent]) for path in scope):
                raise ValueError('child read scope exceeds a dependency scope')
            children[parent].append(task.id)
    ready = deque(key for key in by_id if indegree[key] == 0)
    ordered = []
    while ready:
        key = ready.popleft()
        if depth[key] > limits.max_depth:
            raise ValueError('graph exceeds maximum depth')
        ordered.append(by_id[key])
        for child in children[key]:
            depth[child] = max(depth[child], depth[key] + 1)
            indegree[child] -= 1
            if not indegree[child]:
                ready.append(child)
    if len(ordered) != len(tasks):
        raise ValueError('graph contains a cycle')
    return GraphPlan(tuple(ordered), limits, tuple(scopes.items()))


def restore_plan(document, spec, *, roles=('researcher',)):
    limits = dict(document['limits'])
    limits['role_live'] = tuple(tuple(item) for item in limits['role_live'])
    nodes = []
    for item in document['tasks']:
        row = dict(item)
        for key in ('depends_on', 'inputs', 'expected_outputs', 'write_scope'):
            row[key] = tuple(row[key])
        nodes.append(TaskSpecV1(**row))
    return validate_graph(nodes, spec, GraphLimits(**limits), dict(document['scopes']), roles=roles)
