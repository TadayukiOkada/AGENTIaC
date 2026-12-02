"""SQLite intent and receipt ledger for immutable operations."""
from contextlib import closing, contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import uuid

from agentiac.operations.plan import EffectNotStarted, FixtureExecutor, FixtureStep, Plan, RoutePlan, SCHEMA, canonical, private_dir

STATE_PATH = Path('artifacts/operation-plans')
DATABASE = 'plans.sqlite'
DIGEST = re.compile(r'[a-f0-9]{64}')
MAX_APPROVAL_SECONDS = 86400
TERMINAL = ('verified', 'stale', 'needs-attention', 'compensated')

DDL = """
CREATE TABLE plans (
    digest TEXT PRIMARY KEY, document TEXT NOT NULL, state TEXT NOT NULL,
    approved_by TEXT, expires_at REAL, receipt TEXT
);
CREATE TABLE steps (
    digest TEXT NOT NULL REFERENCES plans(digest), position INTEGER NOT NULL,
    state TEXT NOT NULL, token TEXT, PRIMARY KEY (digest, position)
);
"""


class PlanStore:
    def __init__(self, root, *, clock=time.time):
        root = Path(root).resolve()
        self.directory = root / STATE_PATH
        self.path = self.directory / DATABASE
        self.executor = FixtureExecutor(self.directory / 'fixtures')
        self.clock = clock

    @contextmanager
    def _locked(self, *, create=False):
        if create:
            private_dir(self.directory.parent)
            private_dir(self.directory)
        elif not self.path.is_file():
            raise ValueError('operation plan ledger does not exist')
        if self.directory.resolve() != self.directory or self.path.is_symlink():
            raise ValueError('operation plan ledger path must be local and must not be a symbolic link')
        lock = os.open(self.directory / 'apply.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock, 'rb') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            if create:
                fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                os.close(fd)
            with closing(sqlite3.connect(self.path)) as db:
                db.row_factory = sqlite3.Row
                db.execute('PRAGMA foreign_keys = ON')
                db.execute('PRAGMA synchronous = FULL')
                version = db.execute('PRAGMA user_version').fetchone()[0]
                if create and version == 0:
                    db.executescript(f'BEGIN IMMEDIATE; {DDL} PRAGMA user_version = {SCHEMA}; COMMIT;')
                elif version != SCHEMA:
                    raise ValueError(f'unsupported operation plan ledger schema: {version}')
                yield db

    def _load(self, db, digest):
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ValueError('an exact SHA-256 operation plan digest is required')
        row = db.execute('SELECT * FROM plans WHERE digest = ?', (digest,)).fetchone()
        if row is None:
            raise ValueError('operation plan digest was not found')
        document = json.loads(row['document'])
        plan = RoutePlan.parse(document) if document.get('scope') == 'route' else Plan.parse(document)
        if plan.digest != digest:
            raise ValueError('operation plan digest does not match its document')
        return row, plan

    def _steps(self, db, digest):
        return db.execute('SELECT position, state, token FROM steps WHERE digest = ? ORDER BY position',
                          (digest,)).fetchall()

    def _view(self, db, row, plan):
        result = {'schema_version': SCHEMA, 'digest': row['digest'], 'state': row['state'],
                  'plan': plan.document(), 'steps': [{'position': step['position'], 'state': step['state']}
                                                     for step in self._steps(db, row['digest'])]}
        if isinstance(plan, RoutePlan):
            for step in result['steps']:
                step['phase'] = plan.steps[step['position']]
        if row['expires_at'] is not None:
            result['approval'] = {'actor': row['approved_by'], 'expires_at': row['expires_at']}
        return result

    def prepare(self, markers):
        return self._prepare(Plan(tuple(FixtureStep(marker) for marker in markers)))

    def prepare_route(self, plan):
        if not isinstance(plan, RoutePlan):
            raise ValueError('expected a route plan')
        return self._prepare(plan)

    def _prepare(self, plan):
        with self._locked(create=True) as db:
            digest = plan.digest
            existing = db.execute('SELECT 1 FROM plans WHERE digest = ?', (digest,)).fetchone()
            if not existing:
                if isinstance(plan, Plan) and any(self.executor.observe(step) != 'absent' for step in plan.steps):
                    raise ValueError('fixture baseline requires every marker to be absent')
                with db:
                    db.execute("INSERT INTO plans (digest, document, state) VALUES (?, ?, 'planned')",
                               (digest, canonical(plan.document())))
                    db.executemany("INSERT INTO steps VALUES (?, ?, 'pending', NULL)",
                                   ((digest, index) for index in range(len(plan.steps))))
            row, _ = self._load(db, digest)
            return self._view(db, row, plan)

    def approve(self, digest, *, actor, expires_at):
        with self._locked() as db:
            now = self.clock()
            if (not isinstance(actor, str) or not actor.strip() or len(actor) > 128
                    or type(expires_at) not in (int, float) or not math.isfinite(expires_at)
                    or not now < expires_at <= now + MAX_APPROVAL_SECONDS):
                raise ValueError('approval requires an actor and an expiry within the next 24 hours')
            row, plan = self._load(db, digest)
            with db:
                if row['state'] != 'planned':
                    if (row['state'] != 'approved' or row['approved_by'] != actor
                            or row['expires_at'] != expires_at):
                        raise ValueError('operation plan cannot accept a different approval')
                else:
                    db.execute("UPDATE plans SET state = 'approved', approved_by = ?, expires_at = ? WHERE digest = ?",
                               (actor, expires_at, digest))
            return self._view(db, self._load(db, digest)[0], plan)

    def _result(self, db, digest, state, reason=None):
        row, plan = self._load(db, digest)
        result = self._view(db, row, plan)
        result['state'] = state
        if reason:
            result['reason'] = reason
        receipt = None
        if state in TERMINAL:
            result['recorded_at'] = self.clock()
            receipt = canonical(result)
        with db:
            db.execute('UPDATE plans SET state = ?, receipt = ? WHERE digest = ?', (state, receipt, digest))
        return result

    def apply(self, digest, *, route_executor=None):
        with self._locked() as db:
            row, plan = self._load(db, digest)
            if row['receipt'] is not None:
                return json.loads(row['receipt'])
            if row['state'] not in ('approved', 'applying', 'retryable'):
                raise ValueError('operation plan requires explicit approval')
            if isinstance(plan, RoutePlan):
                if route_executor is None:
                    raise ValueError('route plan requires a route executor')
                return self._apply_route(db, row, plan, route_executor)
            steps = self._steps(db, digest)
            if ([step['position'] for step in steps] != list(range(len(plan.steps)))
                    or any(step['state'] not in ('pending', 'intent', 'verified')
                           or (step['token'] is None) != (step['state'] == 'pending') for step in steps)):
                raise ValueError('operation step ledger does not match the plan')

            def outcome(state, reason):
                return self._result(db, digest, state, reason)

            started = any(step['state'] != 'pending' for step in steps)
            for step, record in zip(plan.steps, steps):
                status = self.executor.observe(step, record['token'])
                if record['state'] == 'pending' and status != 'absent':
                    return outcome('needs-attention' if started else 'stale', f'marker {step.marker} appeared')
                if record['state'] in ('intent', 'verified') and status != 'owned':
                    return outcome('needs-attention', f'ownership of marker {step.marker} cannot be verified')

            for step, record in zip(plan.steps, steps):
                position, status, token = record
                if status == 'verified':
                    continue
                if status == 'pending':
                    if self.clock() >= row['expires_at']:
                        if started:
                            return outcome('needs-attention', 'approval expired after a step started')
                        raise ValueError('operation plan approval expired')
                    token = uuid.uuid4().hex
                    with db:
                        db.execute("UPDATE plans SET state = 'applying' WHERE digest = ?", (digest,))
                        db.execute("UPDATE steps SET state = 'intent', token = ? WHERE digest = ? AND position = ?",
                                   (token, digest, position))
                    try:
                        self.executor.effect(step, token)
                    except EffectNotStarted:
                        if self.executor.observe(step, token) != 'absent':
                            return outcome('needs-attention', f'marker {step.marker} has an unexpected owner')
                        with db:
                            db.execute("UPDATE steps SET state = 'pending', token = NULL "
                                       'WHERE digest = ? AND position = ?', (digest, position))
                        return outcome('retryable', f'marker {step.marker} could not be published')
                    started = True

                if self.executor.observe(step, token) != 'owned':
                    return outcome('needs-attention', f'marker {step.marker} could not be verified')
                try:
                    self.executor.sync()
                except OSError:
                    return outcome('retryable', f'marker {step.marker} could not be synced')
                with db:
                    db.execute("UPDATE steps SET state = 'verified' WHERE digest = ? AND position = ?",
                               (digest, position))
            for step, record in zip(plan.steps, self._steps(db, digest)):
                if self.executor.observe(step, record['token']) != 'owned':
                    return outcome('needs-attention', f'marker {step.marker} changed before final verification')
            return self._result(db, digest, 'verified')

    def _apply_route(self, db, row, plan, executor):
        digest = row['digest']
        if row['state'] == 'applying' and any(step['position'] > 0 and step['state'] != 'pending'
                                              for step in self._steps(db, digest)):
            return self._result(db, digest, 'needs-attention', 'interrupted route apply needs manual reconciliation')
        if self.clock() >= row['expires_at']:
            raise ValueError('operation plan approval expired')

        def phase(name, state):
            with db:
                db.execute("UPDATE plans SET state = 'applying' WHERE digest = ?", (digest,))
                db.execute("UPDATE steps SET state = ? WHERE digest = ? AND position = ?",
                           (state, digest, plan.steps.index(name)))

        outcome, reason = executor(plan, phase, lambda: self.clock() < row['expires_at'])
        if outcome not in ('verified', 'stale', 'retryable', 'needs-attention', 'compensated'):
            raise ValueError('route executor returned an invalid outcome')
        return self._result(db, digest, outcome, reason)

    def snapshot(self):
        """Make a consistent SQLite copy while no apply can change the ledger."""
        with self._locked() as db:
            snapshots = private_dir(self.directory / 'snapshots')
            path = snapshots / f'{uuid.uuid4().hex}.sqlite'
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.close(fd)
            try:
                with closing(sqlite3.connect(path)) as copy:
                    db.backup(copy)
            except (OSError, sqlite3.Error):
                path.unlink(missing_ok=True)
                raise
            return path
