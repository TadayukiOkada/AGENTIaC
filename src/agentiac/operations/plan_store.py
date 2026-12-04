"""SQLite intent and receipt ledger for immutable operations."""
from contextlib import closing, contextmanager
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import uuid

from agentiac.operations.plan import (AdoptionPlan, CalibrationPlan, EffectNotStarted, FixtureExecutor, FixtureStep,
                                      LifecyclePlan, Plan, RoutePlan, SCHEMA, canonical, private_dir)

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
        schemas = {'route': RoutePlan, 'calibrate': CalibrationPlan, 'adopt-profile': AdoptionPlan,
                   'lifecycle-update': LifecyclePlan}
        plan = schemas.get(document.get('scope'), Plan).parse(document)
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
        if not isinstance(plan, Plan):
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

    def prepare_calibration(self, plan):
        if not isinstance(plan, CalibrationPlan):
            raise ValueError('expected a calibration plan')
        return self._prepare(plan)

    def calibration_permit(self, digest):
        from agentiac.serving.capacity import CalibrationPermit

        with self._locked() as db:
            row, plan = self._load(db, digest)
            if not isinstance(plan, CalibrationPlan) or row['receipt'] is None:
                raise ValueError('calibration permit has not been issued')
            return CalibrationPermit.parse(json.loads(row['receipt']))

    def register_calibration(self, digest, report, *, credential):
        """Store an evidence summary under the already issued permit."""
        from agentiac.serving.capacity import CalibrationPermit

        with self._locked() as db:
            row, plan = self._load(db, digest)
            if not isinstance(plan, CalibrationPlan) or row['receipt'] is None:
                raise ValueError('calibration permit has not been issued')
            permit = CalibrationPermit.parse(json.loads(row['receipt']))
            if (not isinstance(credential, str) or not hmac.compare_digest(
                    hashlib.sha256(credential.encode()).hexdigest(), permit.credential_digest)):
                raise ValueError('calibration evidence requires its dedicated credential')
            metadata = report.get('calibration') or {}
            claimed = report.get('evidence_digest')
            measured = hashlib.sha256(canonical({key: value for key, value in report.items()
                                                  if key not in ('evidence_digest', 'calibration_signature')}).encode()).hexdigest()
            signature = hmac.new(credential.encode(), measured.encode(), hashlib.sha256).hexdigest()
            if (not hmac.compare_digest(str(report.get('calibration_signature', '')), signature)
                    or report.get('schema_version') != 1 or claimed != measured
                    or metadata.get('permit_digest') != digest or metadata.get('profile_digest') != permit.profile_digest
                    or metadata.get('endpoint') != permit.endpoint
                    or not permit.issued_at <= metadata.get('started_at', -1)
                    <= metadata.get('finished_at', -1) < permit.expires_at):
                raise ValueError('measurement does not match the permit')
            rows = report.get('results')
            if not isinstance(rows, list) or not rows:
                raise ValueError('empty calibration report')
            def bucket(block):
                return tuple(block.get(key) for key in ('context', 'temperature', 'workload', 'repetition'))

            baseline = {bucket(block) for block in rows if block.get('concurrency') == 1
                        and block.get('completed') == 1 and not block.get('errors')}
            candidates = [block for block in rows if block.get('concurrency') == permit.max_concurrency]
            eligible = bool(candidates) and all(
                bucket(block) in baseline and
                block.get('completed') == permit.max_concurrency and not block.get('errors')
                and block.get('parallel', {}).get('state') == 'observed' for block in candidates)
            if any(type(block.get('concurrency')) is not int or not 1 <= block['concurrency'] <= permit.max_concurrency
                   for block in rows):
                raise ValueError('calibration exceeded its permitted concurrency')
            # Keep the permit receipt immutable. Store registration as an independent ledger record.
            db.execute("""CREATE TABLE IF NOT EXISTS calibration_evidence
                          (digest TEXT PRIMARY KEY, permit_digest TEXT NOT NULL, eligible INTEGER NOT NULL)""")
            existing = db.execute('SELECT permit_digest FROM calibration_evidence WHERE digest = ?', (claimed,)).fetchone()
            if existing and existing[0] != digest:
                raise ValueError('evidence digest is already associated with another permit')
            with db:
                db.execute('INSERT OR IGNORE INTO calibration_evidence VALUES (?, ?, ?)',
                           (claimed, digest, int(eligible)))
            return {'state': 'registered', 'permit_digest': digest, 'evidence_digest': claimed,
                    'parallel_candidate': eligible}

    def prepare_adoption(self, plan, review):
        if not isinstance(plan, AdoptionPlan):
            raise ValueError('expected a profile adoption plan')
        if (not isinstance(review, dict) or review.get('quality_passed') is not True
                or review.get('slo_passed') is not True
                or review.get('profile_digest') != plan.profile_digest
                or review.get('evidence_digest') != plan.evidence_digest
                or hashlib.sha256(canonical(review).encode()).hexdigest() != plan.owner_review_digest):
            raise ValueError('profile adoption requires a matching positive quality and SLO review')
        with self._locked() as db:
            self._adoption_evidence(db, plan)
        return self._prepare(plan)

    def _adoption_evidence(self, db, plan):
        row, calibration = self._load(db, plan.permit_digest)
        if not isinstance(calibration, CalibrationPlan) or calibration.profile_digest != plan.profile_digest or not row['receipt']:
            raise ValueError('adoption profile does not match the permit')
        if db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='calibration_evidence'").fetchone() is None:
            raise ValueError('no calibration evidence was registered')
        found = db.execute('SELECT eligible FROM calibration_evidence WHERE digest=? AND permit_digest=?',
                           (plan.evidence_digest, plan.permit_digest)).fetchone()
        if not found or not found[0]:
            raise ValueError('registered evidence does not support the requested parallel profile')

    def prepare_lifecycle(self, plan):
        if not isinstance(plan, LifecyclePlan):
            raise ValueError('expected a lifecycle update proposal')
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

    @contextmanager
    def _reading(self):
        if self.directory.resolve() != self.directory or self.path.is_symlink():
            raise ValueError('operation plan ledger path must not be a symbolic link')
        if not self.path.is_file():
            yield None
            return
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA query_only=ON')
            db.execute('BEGIN')
            if db.execute('PRAGMA user_version').fetchone()[0] != SCHEMA:
                raise ValueError('unsupported operation plan ledger schema')
            yield db

    def _revision(self, db, row):
        state = [row['digest'], row['state'], row['approved_by'], row['expires_at'],
                 [step['state'] for step in self._steps(db, row['digest'])]]
        return hashlib.sha256(canonical(state).encode()).hexdigest()

    def _preview(self, db, digest):
        row, plan = self._load(db, digest)
        return {**self._view(db, row, plan), 'revision': self._revision(db, row)}

    def read_preview(self, digest):
        with self._reading() as db:
            if db is None or not db.execute('SELECT 1 FROM plans WHERE digest=?', (digest,)).fetchone():
                return None
            return self._preview(db, digest)

    def list_previews(self, *, after='', limit=50):
        if after and not DIGEST.fullmatch(after) or type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError('invalid operation plan page')
        with self._reading() as db:
            if db is None:
                return ()
            rows = db.execute('SELECT digest FROM plans WHERE digest>? ORDER BY digest LIMIT ?', (after, limit))
            return tuple(self._preview(db, row[0]) for row in rows)

    def approve(self, digest, *, actor, expires_at, expected_revision=None):
        with self._locked() as db:
            now = self.clock()
            if (not isinstance(actor, str) or not actor.strip() or len(actor) > 128
                    or type(expires_at) not in (int, float) or not math.isfinite(expires_at)
                    or not now < expires_at <= now + MAX_APPROVAL_SECONDS):
                raise ValueError('approval requires an actor and an expiry within the next 24 hours')
            row, plan = self._load(db, digest)
            replay = row['state'] == 'approved' and row['approved_by'] == actor and row['expires_at'] == expires_at
            if expected_revision is not None and not replay and not hmac.compare_digest(
                    self._revision(db, row), expected_revision):
                raise ValueError('operation plan preview changed')
            with db:
                if row['state'] != 'planned':
                    if (row['state'] != 'approved' or row['approved_by'] != actor
                            or row['expires_at'] != expires_at):
                        raise ValueError('operation plan cannot accept a different approval')
                else:
                    db.execute("UPDATE plans SET state = 'approved', approved_by = ?, expires_at = ? WHERE digest = ?",
                               (actor, expires_at, digest))
            return self._view(db, self._load(db, digest)[0], plan)

    def request_apply(self, digest, *, actor, expected_revision, request_id):
        """Record a separately authorized request. Only the explicit CLI can apply it."""
        from agentiac.execution.contracts import request_key

        request_key(request_id)
        with self._locked() as db, db:
            row, plan = self._load(db, digest)
            if isinstance(plan, LifecyclePlan):
                raise ValueError('lifecycle update plans are proposals only')
            db.execute("CREATE TABLE IF NOT EXISTS apply_requests (request_id TEXT PRIMARY KEY, digest TEXT NOT NULL, "
                       "actor TEXT NOT NULL, revision TEXT NOT NULL, created_at REAL NOT NULL)")
            prior = db.execute('SELECT digest,actor,revision FROM apply_requests WHERE request_id=?',
                               (request_id,)).fetchone()
            if prior is not None:
                if tuple(prior) != (digest, actor, expected_revision):
                    raise ValueError('apply request ID has a different body')
                return request_id
            if not hmac.compare_digest(self._revision(db, row), expected_revision):
                raise ValueError('operation plan preview changed')
            if row['state'] != 'approved' or row['expires_at'] is None or row['expires_at'] <= self.clock():
                raise ValueError('operation plan requires a current approval')
            db.execute('INSERT INTO apply_requests VALUES (?,?,?,?,?)',
                       (request_id, digest, actor, expected_revision, self.clock()))
            return request_id

    def list_apply_requests(self, digest=None):
        with self._reading() as db:
            if db is None:
                return ()
            has_table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='apply_requests'").fetchone()
            if not has_table:
                return ()
            if digest is None:
                rows = db.execute(
                    'SELECT request_id, digest, actor, revision, created_at FROM apply_requests ORDER BY created_at')
            else:
                rows = db.execute(
                    'SELECT request_id, digest, actor, revision, created_at FROM apply_requests '
                    'WHERE digest=? ORDER BY created_at', (digest,))
            return tuple({'request_id': r[0], 'digest': r[1], 'actor': r[2], 'revision': r[3], 'created_at': r[4]}
                         for r in rows)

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
            if isinstance(plan, LifecyclePlan):
                raise ValueError('lifecycle update plans are proposals only')
            if row['receipt'] is not None:
                return json.loads(row['receipt'])
            if row['state'] not in ('approved', 'applying', 'retryable'):
                raise ValueError('operation plan requires explicit approval')
            if isinstance(plan, (CalibrationPlan, AdoptionPlan)):
                return self._apply_calibration(db, row, plan)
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

    def _apply_calibration(self, db, row, plan):
        now = self.clock()
        if now >= row['expires_at']:
            raise ValueError('operation plan approval expired')
        if isinstance(plan, AdoptionPlan):
            self._adoption_evidence(db, plan)
        with db:
            db.execute("UPDATE steps SET state='verified' WHERE digest=? AND position=0", (row['digest'],))
            result = self._view(db, row, plan)
            result.update(state='verified', recorded_at=now)
            if isinstance(plan, CalibrationPlan):
                result['permit'] = {'issued_at': now, 'expires_at': min(now + plan.ttl_s, row['expires_at'])}
            else:
                result['decision'] = 'approved-candidate'
            db.execute("UPDATE plans SET state='verified', receipt=? WHERE digest=?",
                       (canonical(result), row['digest']))
        return result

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
