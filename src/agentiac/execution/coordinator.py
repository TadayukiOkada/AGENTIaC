"""Fenced coordinator for the four-stage serial workflow."""
from dataclasses import dataclass
import fcntl
from pathlib import Path
from uuid import uuid4

from .contracts import Conflict, TaskSpecV1


ROLES = ('planner', 'executor', 'verifier', 'reviewer')


@dataclass(frozen=True)
class StageResult:
    passed: bool | None
    artifact: str | None = None


class Coordinator:
    def __init__(self, store, lock, run_stage, reconcile, *, runtime_pin='fixture', scope=('src',)):
        self.store = store
        self.lock = Path(lock)
        self.run_stage = run_stage
        self.reconcile = reconcile
        self.runtime_pin = runtime_pin
        self.scope = tuple(scope)

    def run(self, run_id, *, resume=False):
        self.lock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.lock.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return self.store.get(run_id)
            run = self.store.get(run_id)
            if run is None or run.state not in ('queued', 'active', 'cancelling', 'needs_attention'):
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
                graph_rev = self.store.graph_revision(run_id)
                if not any(pair and pair[1].state != 'terminated' for pair in
                           (self.store.latest_attempt(run_id, graph_rev, role) for role in ROLES)):
                    self.store.release_owner(run_id, **owned)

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

    def _terminate(self, session, owned):
        if session.state != 'terminated':
            self.store.transition_session(session.session_id, session.revision, 'terminated', **owned,
                                          proof=None if session.state == 'prepared' else 'exited')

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
        for role in ROLES:
            run = self.store.get(run_id)
            if run.state == 'cancelling':
                return self._cancel(run, owned)
            task = self.store.task(run_id, graph_rev, role)
            if task['state'] == 'succeeded':
                continue
            if task['state'] == 'failed':
                return self._rejected(run, role, graph_rev, owned)
            previous = self.store.latest_attempt(run_id, graph_rev, role)
            if self.store.clock() >= run.deadline_at and not previous:
                return self._transition(run, 'failed', owned, reason='deadline')
            if task['state'] == 'blocked':
                self.store.transition_task(run_id, graph_rev, role, task['revision'], 'ready', **owned)
                task = self.store.task(run_id, graph_rev, role)
            if not previous:
                workspace = {'workspace_id': run_id, 'common_dir_id': run.spec.repo_id,
                             'lease_s': run.spec.deadline_s} if role == 'executor' else {}
                previous = self.store.start_attempt(run_id, graph_rev, role, task['revision'], **owned,
                    start_key=str(uuid4()), runtime_pin=self.runtime_pin, config_id=run.profile_digest,
                    config_ref=run.profile_digest, **workspace)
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
                self.store.transition_task(run_id, graph_rev, role, task['revision'], 'failed', **owned)
                return self._rejected(run, role, graph_rev, owned)
            revision = task['revision']
            if task['state'] == 'running':
                revision = self.store.transition_task(run_id, graph_rev, role, revision, 'verifying', **owned)
            self.store.transition_task(run_id, graph_rev, role, revision, 'succeeded', **owned, artifact=result.artifact)
        return self._transition(run, 'succeeded', owned, artifact=self.store.task_artifact(run_id, 'executor'))
