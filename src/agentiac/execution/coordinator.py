"""Fenced coordinator for the four-stage serial workflow."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from uuid import UUID, uuid4, uuid5

from .contracts import Conflict, TaskSpecV1, digest
from .graph import TERMINAL, restore_plan, validate_graph
from .messages import Message, VerifiedEvidence


ROLES = ('planner', 'executor', 'verifier', 'reviewer')


@dataclass(frozen=True)
class StageResult:
    passed: bool | None
    artifact: str | None = None
    evidence: tuple[VerifiedEvidence, ...] = ()
    retryable: bool = False
    pair_kind: str | None = None
    proof: str | None = None


class Coordinator:
    states = ('queued', 'active', 'cancelling', 'needs_attention')

    def __init__(self, store, lock, run_stage, reconcile, *, runtime_pin='fixture', scope=('src',), route=None):
        self.store = store
        self.lock = Path(lock)
        self.run_stage = run_stage
        self.reconcile = reconcile
        self.runtime_pin = runtime_pin
        self.scope = tuple(scope)
        self.route = route

    def run(self, run_id, *, resume=False):
        self.lock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600), 'a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return self.store.get(run_id)
            run = self.store.get(run_id)
            if run is None or run.state not in self.states:
                return run
            if run.state == 'queued' and self.store.unsettled_other(run_id):
                return run
            if run.state == 'needs_attention' and not resume:
                return run
            owner = str(uuid4())
            try:
                epoch = self.store.claim_owner(run_id, owner=owner, expected_epoch=run.owner_epoch)
            except Conflict:
                epoch = self.store.takeover_owner(run_id, owner=owner, expected_epoch=run.owner_epoch,
                                                  prior_fenced=True)
            owned = {'owner': owner, 'epoch': epoch}
            try:
                return self._execute(run_id, owned)
            except Conflict:
                current = self.store.get(run_id)
                if current.state == 'cancelling':
                    return self._cancel(current, owned)
                raise
            finally:
                if not any(session.state != 'terminated' for _, session in self._attempt_pairs(run_id)):
                    self.store.release_owner(run_id, **owned)

    def _attempt_pairs(self, run_id):
        revision = self.store.graph_revision(run_id)
        return tuple(pair for role in ROLES
                     if (pair := self.store.latest_attempt(run_id, revision, role)) is not None)

    def _start(self, run, graph_rev, task_id, role, revision, owned, **fields):
        key = str(uuid4())
        decision = self.route(run, graph_rev, task_id, role) if self.route else None
        if decision is not None and decision.chosen is None:
            self.store.reject_route(run.run_id, graph_rev, task_id, key, decision, **owned)
            return None
        pin = decision.chosen.pin if decision is not None else self.runtime_pin
        config_id = decision.chosen.config_id if decision is not None else run.profile_digest
        return self.store.start_attempt(run.run_id, graph_rev, task_id, revision, **owned,
            start_key=key, runtime_pin=pin, config_id=config_id, config_ref=run.profile_digest,
            route_decision=decision, **fields)

    def _transition(self, run, state, owned, **fields):
        return self.store.cas_transition(run.run_id, run.revision, state, **owned, **fields)

    def _cancel(self, run, owned):
        graph_rev = self.store.graph_revision(run.run_id)
        for role in ROLES:
            previous = self.store.latest_attempt(run.run_id, graph_rev, role)
            if not previous:
                continue
            attempt, session = previous
            if session.state == 'terminated':
                continue
            result = self.reconcile(attempt.start_key) if session.state != 'prepared' else StageResult(False)
            if result is None or result.passed is None:
                return self._transition(run, 'needs_attention', owned, reason='stop_unconfirmed')
            self._terminate(session, owned)
        return self._transition(run, 'cancelled', owned)

    def _terminate(self, session, owned, *, proof=None):
        if session.state != 'terminated':
            self.store.transition_session(session.session_id, session.revision, 'terminated', **owned,
                                          proof=None if session.state == 'prepared' else (proof or 'exited'))

    def _execute(self, run_id, owned):
        run = self.store.get(run_id)
        if run.state == 'cancelling':
            return self._cancel(run, owned)
        if run.state in ('queued', 'needs_attention'):
            run = self._transition(run, 'active', owned)
        graph_rev = self.store.graph_revision(run_id)
        if not graph_rev:
            graph_rev = 1
            self._accept(run, graph_rev, owned, 'serial')
        return self._run_graph(run_id, graph_rev, owned)

    def _accept(self, run, graph_rev, owned, reason):
        tasks = tuple(TaskSpecV1(role, ROLES[i-1:i] if i else (), role, (), ('result',),
                                 'serial', self.scope if role == 'executor' else (),
                                 run.spec.deadline_s)
                      for i, role in enumerate(ROLES))
        self.store.accept_graph(run.run_id, graph_rev, tasks, **owned,
                                roles=ROLES, recipes=('serial',), reason=reason)

    def _rejected(self, run, role, graph_rev, owned):
        if role == 'reviewer' and graph_rev == 1 and self.store.clock() < run.deadline_at:
            self._accept(run, 2, owned, 'review_changes_requested')
            return self._run_graph(run.run_id, 2, owned)
        return self._transition(run, 'failed', owned, reason='stage_rejected')

    def _run_graph(self, run_id, graph_rev, owned):
        role_index = 0
        while role_index < len(ROLES):
            role = ROLES[role_index]
            run = self.store.get(run_id)
            if run.state == 'cancelling':
                return self._cancel(run, owned)
            task = self.store.task(run_id, graph_rev, role)
            if task['state'] == 'succeeded':
                role_index += 1
                continue
            if task['state'] == 'failed':
                return self._rejected(run, role, graph_rev, owned)
            previous = self.store.latest_attempt(run_id, graph_rev, role)
            if self.store.clock() >= run.deadline_at and (not previous or task['state'] == 'ready'):
                return self._transition(run, 'failed', owned, reason='deadline')
            if task['state'] == 'blocked':
                self.store.transition_task(run_id, graph_rev, role, task['revision'], 'ready', **owned)
                task = self.store.task(run_id, graph_rev, role)
            if not previous or task['state'] == 'ready':
                workspace = {'workspace_id': run_id, 'common_dir_id': run.spec.repo_id,
                             'lease_s': run.spec.deadline_s} if role == 'executor' else {}
                previous = self._start(run, graph_rev, role, role, task['revision'], owned, **workspace)
                if previous is None:
                    return self._transition(run, 'needs_attention', owned, reason='route_unavailable')
                task = self.store.task(run_id, graph_rev, role)
            attempt, session = previous
            candidate = self.store.task_artifact(run_id, 'executor') if role in ('verifier', 'reviewer') else None
            if session.state == 'prepared':
                if self.store.clock() >= run.deadline_at:
                    self._terminate(session, owned)
                    return self._transition(run, 'failed', owned, reason='deadline')
                session = self.store.transition_session(session.session_id, session.revision, 'starting', **owned)
                result = self.run_stage(role, attempt, candidate, run.deadline_at)
            else:
                result = self.reconcile(attempt.start_key)
            run = self.store.get(run_id)
            if run.state == 'cancelling':
                return self._cancel(run, owned)
            if result is None or result.passed is None:
                return self._transition(run, 'needs_attention', owned, reason='runtime_unknown')
            self._terminate(session, owned)
            prior_candidate = (self.store.task_artifact(run_id, 'executor', graph_rev=1)
                               if role == 'executor' and graph_rev == 2 else None)
            if not result.passed or (role == 'executor' and (
                    result.artifact is None or result.artifact == prior_candidate)):
                if (self.route and result.retryable and task['state'] == 'running'
                        and len(self.store.route_history(run_id, graph_rev, role)) == 1):
                    self.store.transition_task(run_id, graph_rev, role, task['revision'], 'ready', **owned)
                    continue
                self.store.transition_task(run_id, graph_rev, role, task['revision'], 'failed', **owned)
                return self._rejected(run, role, graph_rev, owned)
            revision = task['revision']
            if task['state'] == 'running':
                revision = self.store.transition_task(run_id, graph_rev, role, revision, 'verifying', **owned)
            self.store.transition_task(run_id, graph_rev, role, revision, 'succeeded', **owned, artifact=result.artifact)
            role_index += 1
        return self._transition(run, 'succeeded', owned, artifact=self.store.task_artifact(run_id, 'executor'))


class InvestigationCoordinator(Coordinator):
    """Run a bounded read-only graph. External capabilities remain explicit handlers."""

    def __init__(self, store, lock, run_stage, reconcile, *, plan, runtime_pin='fixture',
                 handlers=None, replan=None, route=None):
        super().__init__(store, lock, run_stage, reconcile, runtime_pin=runtime_pin, route=route)
        self.plan = plan
        self.handlers = {'researcher': run_stage, **(handlers or {})}
        self.replan = replan

    def _load(self, run, revision):
        saved = self.store.investigation_plan(run.run_id, revision)
        if saved is None:
            return self.plan
        return restore_plan(saved, run.spec, roles=self.handlers)

    def _attempt_pairs(self, run_id):
        run = self.store.get(run_id)
        revision = self.store.graph_revision(run_id)
        return tuple(pair for task in self._load(run, revision).tasks
                     if (pair := self.store.latest_attempt(run_id, revision, task.id)) is not None)

    def _cancel(self, run, owned):
        revision = self.store.graph_revision(run.run_id)
        unknown = False
        for attempt, session in self._attempt_pairs(run.run_id):
            if session.state == 'terminated':
                continue
            outcome = self.reconcile(attempt.start_key) if session.state != 'prepared' else StageResult(False)
            if outcome is None or outcome.passed is None:
                unknown = True
                continue
            self._terminate(session, owned)
        for task in self._load(run, revision).tasks:
            row = self.store.task(run.run_id, revision, task.id)
            if row is None:
                continue
            state = row['state']
            if state in ('ready', 'blocked', 'needs_attention'):
                self.store.transition_task(run.run_id, revision, task.id, row['revision'], 'cancelled', **owned)
            elif state in ('running', 'verifying', 'cancelling'):
                pair = self.store.latest_attempt(run.run_id, revision, task.id)
                updated = row['revision']
                if state != 'cancelling':
                    updated = self.store.transition_task(run.run_id, revision, task.id, updated, 'cancelling', **owned)
                if not pair or pair[1].state == 'terminated':
                    self.store.transition_task(run.run_id, revision, task.id, updated, 'cancelled', **owned)
        return self._transition(run, 'needs_attention' if unknown else 'cancelled', owned,
                                reason='stop_unconfirmed' if unknown else None)

    def _execute(self, run_id, owned):
        run = self.store.get(run_id)
        if run.state == 'cancelling':
            return self._cancel(run, owned)
        revision = self.store.graph_revision(run_id)
        if run.state == 'needs_attention' and revision:
            if any(self.store.task(run_id, revision, task.id)['state'] == 'cancelling'
                   for task in self._load(run, revision).tasks):
                return self._cancel(self._transition(run, 'cancelling', owned), owned)
        if run.state in ('queued', 'needs_attention'):
            run = self._transition(run, 'active', owned)
        if not revision:
            revision = 1
            plan = validate_graph(self.plan.tasks, run.spec, self.plan.limits, dict(self.plan.scopes),
                                  roles=self.handlers)
            self.store.accept_investigation(run_id, revision, plan, **owned, reason='investigation')
        while True:
            plan = self._load(run, revision)
            outcome = self._schedule(run, revision, plan, owned)
            run = self.store.get(run_id)
            if run.state == 'cancelling':
                return self._cancel(run, owned)
            if outcome in ('unknown', 'route'):
                reason = 'runtime_unknown' if outcome == 'unknown' else 'route_unavailable'
                return self._transition(run, 'needs_attention', owned, reason=reason)
            if outcome == 'deadline':
                return self._transition(run, 'failed', owned, reason='deadline')
            messages = self.store.investigation_messages(run_id)
            claims = {}
            for envelope, report in messages:
                if report is not None:
                    claims.setdefault(report['claim_id'], set()).add(report['result'])
            contradictions = tuple(sorted(claim for claim, results in claims.items()
                                          if {'supports', 'refutes'} <= results))
            for claim in contradictions:
                self.store.record_contradiction(run_id, revision, claim, **owned)
            if contradictions or outcome == 'failed':
                if self.replan is not None and revision <= plan.limits.max_replans:
                    replacement = self.replan(plan, revision, contradictions, messages)
                    if replacement is not None:
                        revision += 1
                        self.store.accept_investigation(run_id, revision, replacement, **owned,
                                                        reason='evidence_followup' if contradictions else 'dependency_failure')
                        continue
                if contradictions:
                    return self._transition(run, 'needs_attention', owned, reason='evidence_contradicted')
                return self._transition(run, 'failed', owned, reason='dependency_failure')
            return self._transition(run, 'succeeded', owned)

    def _rows(self, run_id, revision, plan, owned):
        rows = {task.id: self.store.task(run_id, revision, task.id) for task in plan.tasks}
        for task in plan.tasks:
            row = rows[task.id]
            if row['state'] == 'blocked' and any(rows[parent]['state'] in TERMINAL - {'succeeded'}
                                                 for parent in task.depends_on):
                self.store.transition_task(run_id, revision, task.id, row['revision'], 'skipped', **owned)
                row['state'] = 'skipped'
        return rows

    def _schedule(self, run, revision, plan, owned):
        active = {}
        last_role = None
        lost = False
        no_route = False
        pending_recovery = {
            task.id for task in plan.tasks if self.store.task(run.run_id, revision, task.id)['state']
            in ('running', 'verifying', 'needs_attention')
        }
        with ThreadPoolExecutor(max_workers=plan.limits.max_live) as pool:
            while True:
                current = self.store.get(run.run_id)
                if current.state == 'cancelling':
                    return 'cancelled'
                expired = self.store.clock() >= run.deadline_at
                rows = self._rows(run.run_id, revision, plan, owned)
                if pending_recovery:
                    # Reconcile persisted attempts before admitting new ones.
                    for task in plan.tasks:
                        if task.id not in pending_recovery:
                            continue
                        if len(active) >= plan.limits.max_live:
                            break
                        if sum(item[0].role == task.role for item in active.values()) >= plan.limits.cap(task.role):
                            continue
                        pending_recovery.remove(task.id)
                        pair = self.store.latest_attempt(run.run_id, revision, task.id)
                        if pair is None:
                            lost = True
                            continue
                        attempt, session = pair
                        if session.state == 'prepared' and expired:
                            self._terminate(session, owned)
                            self.store.transition_task(run.run_id, revision, task.id, rows[task.id]['revision'],
                                                       'failed', **owned)
                            continue
                        active[self._dispatch(pool, run, task, attempt, session, owned)] = (task, attempt, session)
                elif not (lost or expired or no_route):
                    states = {key: row['state'] for key, row in rows.items()}
                    live = tuple(task.role for task, _, _ in active.values())
                    for task in plan.runnable(states, live, after_role=last_role):
                        last_role = task.role
                        rev = rows[task.id]['revision']
                        if states[task.id] == 'blocked':
                            rev = self.store.transition_task(run.run_id, revision, task.id, rev, 'ready', **owned)
                        pair = self._start(run, revision, task.id, task.role, rev, owned)
                        if pair is None:
                            no_route = True
                            break
                        attempt, session = pair
                        active[self._dispatch(pool, run, task, attempt, session, owned)] = (task, attempt, session)
                if not active:
                    if lost:
                        return 'unknown'
                    if no_route:
                        return 'route'
                    if expired:
                        return 'deadline'
                    return 'succeeded' if all(row['state'] == 'succeeded' for row in rows.values()) else 'failed'
                done, _ = wait(active, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    task, attempt, session = active.pop(future)
                    try:
                        result = future.result()
                    except (OSError, ValueError, TimeoutError):
                        result = StageResult(None)
                    if self.store.get(run.run_id).state == 'cancelling':
                        return 'cancelled'
                    if result is None or result.passed is None:
                        lost = True
                        continue
                    self._settle(run, revision, plan, task, attempt, session, result, owned)

    def _dispatch(self, pool, run, task, attempt, session, owned):
        if session.state == 'prepared':
            self.store.transition_session(session.session_id, session.revision, 'starting', **owned)
            deadline = min(run.deadline_at, self.store.clock() + task.timeout_s)
            return pool.submit(self.handlers[task.role], task, attempt, deadline)
        return pool.submit(self.reconcile, attempt.start_key)

    def _settle(self, run, revision, plan, task, attempt, session, result, owned):
        session = self.store.session(session.session_id)
        passed = result.passed and len(result.evidence) <= plan.limits.max_messages_per_task
        if passed and session.state != 'terminated':
            try:
                entries = tuple((Message(str(uuid5(UUID(attempt.start_key), str(index))), run.run_id,
                                         revision, task.id, attempt.attempt_no, task.id,
                                         'evidence', item.evidence.artifact_sha256), item)
                                for index, item in enumerate(result.evidence))
                if entries:
                    self.store.publish_evidence(entries, **owned)
            except (Conflict, ValueError):
                passed = False
        self._terminate(session, owned, proof=result.proof)
        row = self.store.task(run.run_id, revision, task.id)
        rev = row['revision']
        if not passed:
            if row['state'] == 'running' and attempt.attempt_no < plan.limits.max_attempts:
                self.store.transition_task(run.run_id, revision, task.id, rev, 'ready', **owned)
            else:
                self.store.transition_task(run.run_id, revision, task.id, rev, 'failed', **owned)
            return
        if row['state'] == 'running':
            rev = self.store.transition_task(run.run_id, revision, task.id, rev, 'verifying', **owned)
        artifact = result.artifact or (digest([item.evidence.artifact_sha256 for item in result.evidence])
                                       if result.evidence else None)
        self.store.transition_task(run.run_id, revision, task.id, rev, 'succeeded', artifact=artifact, **owned)


class WorkspaceCoordinator(InvestigationCoordinator):
    """Use the same fenced scheduler for distinct writer workspaces and paired readers."""

    states = (*Coordinator.states, 'integrating')

    def __init__(self, store, lock, run_stage, reconcile, *, plan, manager, resolve_commit,
                 workspace_binding, runtime_pin, route=None):
        super().__init__(store, lock, run_stage, reconcile, plan=plan, runtime_pin=runtime_pin, route=route,
                         handlers={role: run_stage for role in ('executor', 'navigator', 'verifier', 'reviewer')})
        self.manager = manager
        self.resolve_commit = resolve_commit
        self.workspace_binding = workspace_binding

    def _load(self, run, revision):
        return self.plan

    def _start(self, run, graph_rev, task_id, role, revision, owned, **fields):
        if role == 'executor':
            fields = {**fields, 'workspace_id': digest([run.run_id, task_id]), 'common_dir_id': self.workspace_binding,
                      'lease_s': run.spec.deadline_s}
        return super()._start(run, graph_rev, task_id, role, revision, owned, **fields)

    def _settle(self, run, revision, plan, task, attempt, session, result, owned):
        if result.passed and result.pair_kind and result.artifact and self.store.session(session.session_id).state != 'terminated':
            from .messages import pair_peer

            key = str(uuid5(UUID(attempt.start_key), 'pair'))
            message = Message(key, run.run_id, revision, task.id, attempt.attempt_no, pair_peer(task.id),
                              result.pair_kind, result.artifact)
            try:
                self.store.publish_pair_message(message, **owned)
            except (Conflict, ValueError):
                result = StageResult(False)
        super()._settle(run, revision, plan, task, attempt, session, result, owned)

    def _execute(self, run_id, owned):
        run = self.store.get(run_id)
        if run.state == 'integrating':
            return self.manager.publish(self.store, run, **owned)
        if run.state == 'cancelling':
            return self._cancel(run, owned)
        if run.state == 'needs_attention' and self.store.integration_intent(run_id):
            return run
        revision = self.store.graph_revision(run_id)
        if run.state == 'needs_attention' and revision and any(
                self.store.task(run_id, revision, task.id)['state'] == 'cancelling' for task in self.plan.tasks):
            return self._cancel(self._transition(run, 'cancelling', owned), owned)
        if run.state in ('queued', 'needs_attention'):
            run = self._transition(run, 'active', owned)
        if not revision:
            revision = 1
            self._accept_workspaces(run, revision, owned, 'workspaces')
        while True:
            outcome = self._schedule(run, revision, self.plan, owned)
            run = self.store.get(run_id)
            if run.state == 'cancelling':
                return self._cancel(run, owned)
            if outcome in ('unknown', 'route'):
                return self._transition(run, 'needs_attention', owned,
                                        reason='runtime_unknown' if outcome == 'unknown' else 'route_unavailable')
            if outcome != 'succeeded':
                review = self.store.task(run_id, revision, 'workspace-review')
                if (revision == 1 and review['state'] == 'failed' and
                        self.store.clock() < run.deadline_at):
                    revision = 2
                    self._accept_workspaces(run, revision, owned, 'review_changes_requested')
                    continue
                return self._transition(run, 'failed', owned,
                                        reason='deadline' if outcome == 'deadline' else 'workspace_stage_rejected')
            verified = self.store.task_artifact(run_id, 'workspace-verify')
            reviewed = self.store.task_artifact(run_id, 'workspace-review')
            if not verified or verified != reviewed:
                return self._transition(run, 'needs_attention', owned, reason='candidate_receipts_differ')
            try:
                intent = self.manager.intent(self.resolve_commit(verified))
            except (OSError, ValueError):
                return self._transition(run, 'needs_attention', owned, reason='candidate_ref_changed')
            run = self._transition(run, 'integrating', owned, integration=intent)
            return self.manager.publish(self.store, run, **owned)

    def _accept_workspaces(self, run, revision, owned, reason):
        self.store.accept_graph(run.run_id, revision, self.plan.tasks, **owned,
                                roles=('executor', 'navigator', 'verifier', 'reviewer'),
                                recipes=('workspace',), reason=reason)
