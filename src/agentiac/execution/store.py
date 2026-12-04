"""Local SQLite v1 store. The coordinator and external runtimes are separate callers."""
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import stat
import time
from uuid import uuid4

from .contracts import (Attempt, Conflict, Event, EventPage, IntegrationIntent, RUN_EDGES, SESSION_EDGES, TASK_EDGES, Run, RunSpecV1,
                        RunState, RuntimeHandle, SchemaError, Session, SessionState, WriterLease, bounded_int, digest, document, graph_document,
                        hash_id, request_key, text_id)

from .graph import TERMINAL, covered
from .messages import Message, VerifiedEvidence

DATABASE_VERSION = 2

ROUTING_DDL = (
    """CREATE TABLE route_decisions (
        start_key TEXT PRIMARY KEY, run_id TEXT NOT NULL, graph_rev INTEGER NOT NULL, task_id TEXT NOT NULL,
        decision TEXT NOT NULL, FOREIGN KEY(run_id,graph_rev,task_id) REFERENCES tasks(run_id,graph_rev,task_id))""",
    """CREATE INDEX route_decisions_task ON route_decisions(run_id,graph_rev,task_id)""",
    """CREATE TABLE cloud_charges (
        charge_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, period TEXT NOT NULL,
        intent_digest TEXT NOT NULL, intent TEXT NOT NULL, reserve INTEGER NOT NULL CHECK(reserve > 0), actual INTEGER,
        state TEXT NOT NULL CHECK(state IN ('reserved','dispatching','settled','unknown','denied')),
        response_digest TEXT, CHECK(actual IS NULL OR (actual >= 0 AND actual <= reserve)))""",
    """CREATE INDEX cloud_charges_period ON cloud_charges(period,run_id)""",
    """CREATE INDEX cloud_charges_run ON cloud_charges(run_id)""",
)

INVESTIGATION_DDL = (
    """CREATE TABLE IF NOT EXISTS investigation_plans (
        run_id TEXT NOT NULL, graph_rev INTEGER NOT NULL, spec TEXT NOT NULL,
        PRIMARY KEY(run_id, graph_rev), FOREIGN KEY(run_id, graph_rev) REFERENCES graph_revisions(run_id, revision))""",
    """CREATE TABLE IF NOT EXISTS investigation_artifacts (
        run_id TEXT NOT NULL REFERENCES runs, sha256 TEXT NOT NULL, size INTEGER NOT NULL,
        visibility TEXT NOT NULL CHECK(visibility='run'), PRIMARY KEY(run_id,sha256))""",
    """CREATE TABLE IF NOT EXISTS investigation_messages (
        message_id TEXT PRIMARY KEY REFERENCES messages, run_id TEXT NOT NULL REFERENCES runs,
        graph_rev INTEGER NOT NULL, task_id TEXT NOT NULL, depth INTEGER NOT NULL, envelope TEXT NOT NULL,
        evidence TEXT, FOREIGN KEY(run_id,graph_rev,task_id) REFERENCES tasks(run_id,graph_rev,task_id))""",
    """CREATE TABLE IF NOT EXISTS pair_envelopes (
        message_id TEXT PRIMARY KEY REFERENCES messages, run_id TEXT NOT NULL REFERENCES runs,
        graph_rev INTEGER NOT NULL, task_id TEXT NOT NULL, envelope TEXT NOT NULL,
        FOREIGN KEY(run_id,graph_rev,task_id) REFERENCES tasks(run_id,graph_rev,task_id))""",
    """CREATE INDEX IF NOT EXISTS investigation_sender
        ON investigation_messages(run_id,graph_rev,task_id)""",
)

DDL = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, spec TEXT NOT NULL, actor_id TEXT NOT NULL,
    profile_digest TEXT NOT NULL, policy_rev TEXT NOT NULL, state TEXT NOT NULL,
    revision INTEGER NOT NULL, owner_epoch INTEGER NOT NULL DEFAULT 0, owner TEXT,
    deadline_at REAL NOT NULL
);
CREATE TABLE integration_intents (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id), revision INTEGER NOT NULL, document TEXT NOT NULL
);
CREATE TABLE graph_revisions (
    run_id TEXT NOT NULL REFERENCES runs(run_id), revision INTEGER NOT NULL,
    digest TEXT NOT NULL, reason TEXT NOT NULL, PRIMARY KEY(run_id, revision)
);
CREATE TABLE tasks (
    run_id TEXT NOT NULL, graph_rev INTEGER NOT NULL, task_id TEXT NOT NULL, spec TEXT NOT NULL,
    state TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(run_id, graph_rev, task_id),
    FOREIGN KEY(run_id, graph_rev) REFERENCES graph_revisions(run_id, revision)
);
CREATE TABLE dependencies (
    run_id TEXT NOT NULL, graph_rev INTEGER NOT NULL, task_id TEXT NOT NULL, predecessor TEXT NOT NULL,
    PRIMARY KEY(run_id, graph_rev, task_id, predecessor),
    FOREIGN KEY(run_id, graph_rev, task_id) REFERENCES tasks(run_id, graph_rev, task_id),
    FOREIGN KEY(run_id, graph_rev, predecessor) REFERENCES tasks(run_id, graph_rev, task_id)
);
CREATE TABLE workspaces (
    workspace_id TEXT PRIMARY KEY, repo_id TEXT NOT NULL, common_dir_id TEXT NOT NULL, base_commit TEXT NOT NULL
);
CREATE TABLE attempts (
    run_id TEXT NOT NULL, task_id TEXT NOT NULL, attempt_no INTEGER NOT NULL, graph_rev INTEGER NOT NULL,
    owner_epoch INTEGER NOT NULL, runtime_pin TEXT NOT NULL, config_id TEXT NOT NULL,
    workspace_id TEXT REFERENCES workspaces(workspace_id), start_key TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0, request_digest TEXT NOT NULL,
    PRIMARY KEY(run_id, task_id, attempt_no),
    FOREIGN KEY(run_id, graph_rev, task_id) REFERENCES tasks(run_id, graph_rev, task_id)
);
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY, run_id TEXT, task_id TEXT, attempt_no INTEGER, state TEXT NOT NULL,
    workspace_id TEXT REFERENCES workspaces(workspace_id),
    revision INTEGER NOT NULL DEFAULT 0, handle TEXT, config_ref TEXT NOT NULL,
    FOREIGN KEY(run_id, task_id, attempt_no) REFERENCES attempts(run_id, task_id, attempt_no),
    CHECK((run_id IS NULL AND task_id IS NULL AND attempt_no IS NULL) OR
          (run_id IS NOT NULL AND task_id IS NOT NULL AND attempt_no IS NOT NULL))
);
CREATE TABLE writer_leases (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id), workspace_id TEXT NOT NULL REFERENCES workspaces,
    epoch INTEGER NOT NULL, deadline_at REAL NOT NULL, writer_active INTEGER NOT NULL CHECK(writer_active IN (0, 1))
);
CREATE UNIQUE INDEX one_writer ON writer_leases(workspace_id) WHERE writer_active = 1;
CREATE TABLE request_keys (
    actor_id TEXT NOT NULL, command TEXT NOT NULL, request_id TEXT NOT NULL, body_digest TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs, PRIMARY KEY(actor_id, command, request_id)
);
CREATE TABLE events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, kind TEXT NOT NULL, run_id TEXT NOT NULL REFERENCES runs,
    actor_id TEXT NOT NULL, task_id TEXT, attempt_id INTEGER, state_from TEXT, state_to TEXT,
    reason_code TEXT, artifact_ref TEXT
);
CREATE INDEX run_events ON events(run_id, seq);
CREATE TRIGGER immutable_event_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'immutable event'); END;
CREATE TRIGGER immutable_event_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'immutable event'); END;
CREATE TABLE messages (
    message_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, payload_digest TEXT NOT NULL
);
"""

ATTEMPT_EDGES = {'prepared': ('starting', 'terminated'), 'starting': ('live', 'unknown', 'terminated'),
                 'live': ('unknown', 'terminated'), 'unknown': ('live', 'terminated')}


class ExecutionStore:
    def __init__(self, path, *, clock=time.time):
        self.path = Path(path).absolute()
        self.clock = clock

    @contextmanager
    def _connection(self, *, write=False):
        if self.path.is_symlink():
            raise SchemaError('execution DB path must not be a symlink')
        if not write and not self.path.is_file():
            yield None
            return
        if write:
            self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            parent_info = self.path.parent.lstat()
            file_info = self.path.lstat()
            if (not stat.S_ISDIR(parent_info.st_mode) or parent_info.st_uid != os.getuid()
                    or not stat.S_ISREG(file_info.st_mode) or file_info.st_uid != os.getuid()):
                raise SchemaError('execution DB must be private and owned by the operator')
            if file_info.st_mode & 0o077:
                os.chmod(self.path, 0o600)
        uri = self.path.as_uri() + ('?mode=rw' if write else '?mode=ro')
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if write and version in (0, 1):
                if version == 1:
                    backup_path = self.path.with_name(self.path.name + '.v1.bak')
                    if not backup_path.exists() and not backup_path.is_symlink():
                        try:
                            os.close(os.open(backup_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
                            with closing(sqlite3.connect(backup_path)) as copy:
                                db.backup(copy)
                        except FileExistsError:
                            pass
                db.execute('BEGIN IMMEDIATE')
                try:
                    version = db.execute('PRAGMA user_version').fetchone()[0]
                    if version == 0:
                        if db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is not None:
                            raise SchemaError('unversioned execution database is not empty')
                        sql = ''
                        for line in DDL.splitlines():
                            sql += line + '\n'
                            if sqlite3.complete_statement(sql):
                                db.execute(sql)
                                sql = ''
                    if version in (0, 1):
                        for statement in ROUTING_DDL:
                            db.execute(statement)
                        db.execute(f'PRAGMA user_version={DATABASE_VERSION}')
                        version = DATABASE_VERSION
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
            if version != DATABASE_VERSION and not (not write and version == 1):
                if not write and version == 0 and db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is None:
                    yield None
                    return
                raise SchemaError(f'unsupported execution DB schema {version}')
            if write:
                deadline = time.monotonic() + 5
                while True:
                    try:
                        if db.execute('PRAGMA journal_mode=WAL').fetchone()[0] != 'wal':
                            raise SchemaError('execution DB requires WAL support')
                        break
                    except sqlite3.OperationalError as error:
                        code = error.sqlite_errorcode & 0xff
                        if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.01)
                db.execute('PRAGMA synchronous=FULL')
                db.execute('BEGIN IMMEDIATE')
            try:
                yield db
            except BaseException:
                if write:
                    db.rollback()
                raise
            else:
                if write:
                    db.commit()

    @staticmethod
    def _run(db, run_id):
        if db is None:
            return None
        return db.execute('SELECT * FROM runs WHERE run_id=?', (run_id,)).fetchone()

    @staticmethod
    def _dto(row):
        return Run(row['run_id'], RunSpecV1(**json.loads(row['spec'])), row['actor_id'], row['profile_digest'],
                   row['policy_rev'], RunState(row['state']), row['revision'], row['owner_epoch'], row['deadline_at'])

    def get(self, run_id):
        with self._connection() as db:
            row = self._run(db, run_id)
            return self._dto(row) if row is not None else None

    def visible_runs(self, *, actor, repos, after='', limit=50):
        text_id(actor)
        if after:
            request_key(after)
        bounded_int(limit, 1, 200)
        if not repos:
            return ()
        with self._connection() as db:
            if db is None:
                return ()
            rows = db.execute(
                "SELECT * FROM runs WHERE actor_id=? AND run_id>? AND "
                "json_extract(spec,'$.repo_id') IN (SELECT value FROM json_each(?)) ORDER BY run_id LIMIT ?",
                (actor, after, document(tuple(repos)), limit))
            return tuple(self._dto(row) for row in rows)

    def events(self, run_id, *, after=0, limit=50, anchor=None):
        bounded_int(after, 0, 2**63 - 1)
        bounded_int(limit, 1, 200)
        with self._connection() as db:
            if db is not None and anchor is not None:
                db.execute('BEGIN')
            if anchor is not None:
                row = None if db is None else db.execute('SELECT * FROM events WHERE run_id=? AND seq=?',
                                                         (run_id, after)).fetchone()
                if row is None or digest(asdict(Event(**dict(row)))) != anchor:
                    raise Conflict('event cursor no longer belongs to this run snapshot')
            rows = () if db is None else db.execute(
                'SELECT * FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?', (run_id, after, limit))
            events = tuple(Event(**dict(row)) for row in rows)
        return EventPage(events, events[-1].seq if events else after)

    def _event(self, db, run_id, actor, kind, *, before=None, after=None, task_id=None, attempt=None,
               reason=None, artifact=None):
        ts = datetime.fromtimestamp(self.clock(), timezone.utc).isoformat()
        db.execute("""INSERT INTO events(ts,kind,run_id,actor_id,task_id,attempt_id,state_from,state_to,
                                        reason_code,artifact_ref) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                   (ts, kind, run_id, actor, task_id, attempt, before, after, reason, artifact))

    def submit(self, spec, *, actor, request_id, profile_digest, policy_rev):
        if not isinstance(spec, RunSpecV1):
            raise ValueError('expected RunSpecV1')
        text_id(actor)
        text_id(policy_rev)
        request_key(request_id)
        hash_id(profile_digest)
        body = digest({'spec': asdict(spec), 'profile_digest': profile_digest, 'policy_rev': policy_rev})
        with self._connection(write=True) as db:
            existing = db.execute("SELECT * FROM request_keys WHERE actor_id=? AND command='submit' AND request_id=?",
                                  (actor, request_id)).fetchone()
            if existing is not None:
                if existing['body_digest'] != body:
                    raise Conflict('request key was used with another body')
                return self._dto(self._run(db, existing['run_id']))
            run_id = str(uuid4())
            db.execute("""INSERT INTO runs(run_id,spec,actor_id,profile_digest,policy_rev,state,revision,deadline_at)
                          VALUES(?,?,?,?,?,'queued',0,?)""",
                       (run_id, document(asdict(spec)), actor, profile_digest, policy_rev,
                        self.clock() + spec.deadline_s))
            db.execute("INSERT INTO request_keys VALUES(?,'submit',?,?,?)", (actor, request_id, body, run_id))
            self._event(db, run_id, actor, 'run.state', after='queued')
            return self._dto(self._run(db, run_id))

    def cancel(self, run_id, expected_revision, *, actor, request_id):
        """Persist an authenticated submitter's cancellation intent atomically."""
        text_id(actor)
        request_key(request_id)
        body = digest({'run_id': run_id, 'expected_revision': expected_revision})
        with self._connection(write=True) as db:
            row = self._run(db, run_id)
            if row is None or row['actor_id'] != actor:
                raise Conflict('run is not available to this actor')
            existing = db.execute("SELECT body_digest FROM request_keys WHERE actor_id=? AND command='cancel' "
                                  'AND request_id=?', (actor, request_id)).fetchone()
            if existing is not None:
                if existing['body_digest'] != body:
                    raise Conflict('request key was used with another body')
                return self._dto(row)
            if row['state'] == 'integrating' or db.execute(
                    'SELECT 1 FROM integration_intents WHERE run_id=?', (run_id,)).fetchone():
                raise Conflict('integration_committed')
            self._edge(RUN_EDGES, row, expected_revision, 'cancelling')
            db.execute("INSERT INTO request_keys VALUES(?,'cancel',?,?,?)", (actor, request_id, body, run_id))
            db.execute("UPDATE runs SET state='cancelling',revision=revision+1 WHERE run_id=?", (run_id,))
            self._event(db, run_id, actor, 'run.state', before=row['state'], after='cancelling')
            return self._dto(self._run(db, run_id))

    def claim_owner(self, run_id, *, owner, expected_epoch):
        text_id(owner)
        bounded_int(expected_epoch, 0, 2**63 - 2)
        with self._connection(write=True) as db:
            row = self._run(db, run_id)
            if row is None or row['owner_epoch'] != expected_epoch or row['owner'] is not None:
                raise Conflict('coordinator ownership changed')
            if row['state'] not in RUN_EDGES:
                raise Conflict('terminal run cannot be claimed')
            epoch = expected_epoch + 1
            db.execute('UPDATE runs SET owner=?,owner_epoch=? WHERE run_id=?', (owner, epoch, run_id))
            self._event(db, run_id, owner, 'runtime.gap', reason='owner_claimed')
            return epoch

    def takeover_owner(self, run_id, *, owner, expected_epoch, prior_fenced):
        """After external fencing, move coordination ownership without freeing a writer."""
        text_id(owner)
        bounded_int(expected_epoch, 1, 2**63 - 2)
        if prior_fenced is not True:
            raise Conflict('prior coordinator has not been fenced')
        with self._connection(write=True) as db:
            row = self._run(db, run_id)
            if row is None or row['owner'] is None or row['owner_epoch'] != expected_epoch or row['state'] not in RUN_EDGES:
                raise Conflict('coordinator ownership changed')
            epoch = expected_epoch + 1
            db.execute('UPDATE runs SET owner=?,owner_epoch=? WHERE run_id=?', (owner, epoch, run_id))
            for session in db.execute("SELECT * FROM sessions WHERE run_id=? AND state NOT IN ('prepared','terminated')",
                                      (run_id,)).fetchall():
                key = run_id, session['task_id'], session['attempt_no']
                attempt = db.execute('SELECT state FROM attempts WHERE (run_id,task_id,attempt_no)=(?,?,?)', key).fetchone()
                if attempt['state'] != 'unknown':
                    db.execute("UPDATE attempts SET state='unknown',revision=revision+1 "
                               "WHERE (run_id,task_id,attempt_no)=(?,?,?)", key)
                    self._event(db, run_id, owner, 'attempt.state', before=attempt['state'], after='unknown',
                                task_id=session['task_id'], attempt=session['attempt_no'])
                if session['state'] != 'unknown':
                    db.execute("UPDATE sessions SET state='unknown',revision=revision+1 WHERE session_id=?",
                               (session['session_id'],))
                    self._event(db, run_id, owner, 'session.state', before=session['state'], after='unknown',
                                task_id=session['task_id'], attempt=session['attempt_no'])
            db.execute("UPDATE attempts SET owner_epoch=? WHERE run_id=? AND state!='terminated'", (epoch, run_id))
            db.execute('UPDATE writer_leases SET epoch=? WHERE writer_active=1 AND session_id IN '
                       '(SELECT session_id FROM sessions WHERE run_id=?)', (epoch, run_id))
            self._event(db, run_id, owner, 'runtime.gap', reason='owner_fenced')
            return epoch

    def _owned(self, db, run_id, owner, epoch):
        text_id(owner)
        bounded_int(epoch, 1, 2**63 - 1)
        row = self._run(db, run_id)
        if row is None or row['owner'] != owner or row['owner_epoch'] != epoch:
            raise Conflict('coordinator epoch or owner changed')
        return row

    def release_owner(self, run_id, *, owner, epoch):
        with self._connection(write=True) as db:
            self._owned(db, run_id, owner, epoch)
            if db.execute("SELECT 1 FROM attempts WHERE run_id=? AND state!='terminated'", (run_id,)).fetchone():
                raise Conflict('attempts require reconciliation before owner release')
            db.execute('UPDATE runs SET owner=NULL WHERE run_id=?', (run_id,))
            self._event(db, run_id, owner, 'runtime.gap', reason='owner_released')

    def accept_graph(self, run_id, graph_rev, tasks, *, owner, epoch, roles, recipes, reason):
        bounded_int(graph_rev, 1, 2**31 - 1)
        text_id(reason)
        with self._connection(write=True) as db:
            row = self._owned(db, run_id, owner, epoch)
            if row['state'] != 'active':
                raise Conflict('graph requires an active run')
            graph = graph_document(tuple(tasks), self._dto(row).spec, roles, recipes)
            checksum = digest(graph)
            previous = db.execute('SELECT MAX(revision) FROM graph_revisions WHERE run_id=?', (run_id,)).fetchone()[0]
            if graph_rev != (previous or 0) + 1:
                raise Conflict('graph revision is stale')
            if db.execute("SELECT 1 FROM attempts WHERE run_id=? AND state!='terminated'", (run_id,)).fetchone():
                raise Conflict('previous graph still has an unsettled attempt')
            db.execute('INSERT INTO graph_revisions VALUES(?,?,?,?)', (run_id, graph_rev, checksum, reason))
            db.executemany('INSERT INTO tasks(run_id,graph_rev,task_id,spec,state) VALUES(?,?,?,?,?)',
                           ((run_id, graph_rev, task['id'], document(task), 'blocked' if task['depends_on'] else 'ready')
                            for task in graph))
            db.executemany('INSERT INTO dependencies VALUES(?,?,?,?)',
                           ((run_id, graph_rev, task['id'], parent) for task in graph for parent in task['depends_on']))
            self._event(db, run_id, owner, 'graph.accepted', reason=reason, artifact=checksum)
            return checksum

    @staticmethod
    def _investigation_tables(db):
        # Additive v1 storage. An A16 reader can keep reading all preexisting rows.
        for statement in INVESTIGATION_DDL:
            db.execute(statement)

    def investigation_plan(self, run_id, graph_rev):
        with self._connection() as db:
            if db is None or not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='investigation_plans'").fetchone():
                return None
            row = db.execute('SELECT spec FROM investigation_plans WHERE run_id=? AND graph_rev=?',
                             (run_id, graph_rev)).fetchone()
            return None if row is None else json.loads(row['spec'])

    def accept_investigation(self, run_id, graph_rev, plan, *, owner, epoch, reason):
        from .graph import ROLES, validate_graph

        with self._connection(write=True) as db:
            run = self._owned(db, run_id, owner, epoch)
            if run['state'] != 'active':
                raise Conflict('investigation requires an active run')
            if graph_rev > 1 + plan.limits.max_replans:
                raise Conflict('investigation replan budget exhausted')
            plan = validate_graph(plan.tasks, self._dto(run).spec, plan.limits, dict(plan.scopes), roles=ROLES)
            previous = db.execute('SELECT COALESCE(MAX(revision),0) FROM graph_revisions WHERE run_id=?',
                                  (run_id,)).fetchone()[0]
            if graph_rev != previous + 1:
                raise Conflict('investigation revision is stale')
            if db.execute("SELECT 1 FROM attempts WHERE run_id=? AND state!='terminated'", (run_id,)).fetchone():
                raise Conflict('prior investigation has unsettled attempts')
            self._investigation_tables(db)
            descriptor = asdict(plan)
            definitions = {task.id: asdict(task) for task in plan.tasks}
            retained = {}
            if previous:
                old_plan = db.execute('SELECT spec FROM investigation_plans WHERE run_id=? AND graph_rev=?',
                                      (run_id, previous)).fetchone()
                if old_plan is None:
                    raise Conflict('cannot replace a serial graph with an investigation')
                old = json.loads(old_plan[0])
                if old['limits'] != json.loads(document(asdict(plan.limits))):
                    raise Conflict('cannot change the investigation budget during replan')
                prior_scopes = dict(old['scopes'])
                approved_scope = tuple(path for scope in prior_scopes.values() for path in scope)
                if any(not covered(path, approved_scope) for task in plan.tasks for path in plan.scope(task.id)):
                    raise Conflict('replan exceeds prior read scope')
                previous_event = db.execute(
                    "SELECT MAX(seq) FROM events WHERE run_id=? AND kind='graph.accepted'", (run_id,)).fetchone()[0]
                rows = db.execute('SELECT * FROM tasks WHERE run_id=? AND graph_rev=?',
                                  (run_id, previous)).fetchall()
                for row in rows:
                    task = row['task_id']
                    started = db.execute(
                        'SELECT 1 FROM attempts WHERE run_id=? AND graph_rev<=? AND task_id=?',
                        (run_id, previous, task)).fetchone()
                    if not started and row['state'] != 'succeeded':
                        continue
                    if (task not in definitions or document(definitions[task]) != document(json.loads(row['spec']))
                            or tuple(prior_scopes[task]) != plan.scope(task) or row['state'] not in TERMINAL):
                        raise Conflict('replan may only replace untouched tasks')
                    artifact = db.execute(
                        "SELECT artifact_ref FROM events WHERE run_id=? AND task_id=? AND seq>? "
                        "AND kind='task.state' AND state_to='succeeded' ORDER BY seq DESC LIMIT 1",
                        (run_id, task, previous_event)).fetchone()
                    retained[task] = (row['state'], artifact[0] if artifact else None)
            checksum = digest(descriptor)
            db.execute('INSERT INTO graph_revisions VALUES (?,?,?,?)', (run_id, graph_rev, checksum, reason))
            db.execute('INSERT INTO investigation_plans VALUES (?,?,?)', (run_id, graph_rev, document(descriptor)))
            self._event(db, run_id, owner, 'graph.accepted', reason=reason, artifact=checksum)
            for task in plan.tasks:
                state, artifact = retained.get(task.id, ('blocked' if task.depends_on else 'ready', None))
                db.execute('INSERT INTO tasks(run_id,graph_rev,task_id,spec,state) VALUES (?,?,?,?,?)',
                           (run_id, graph_rev, task.id, document(definitions[task.id]), state))
                if task.id in retained:
                    self._event(db, run_id, owner, 'task.state', task_id=task.id, after=state, artifact=artifact,
                                reason='carried_forward')
            for task in plan.tasks:
                db.executemany('INSERT INTO dependencies VALUES (?,?,?,?)',
                               ((run_id, graph_rev, task.id, parent) for parent in task.depends_on))
            return checksum

    def publish_message(self, message, *, owner, epoch, evidence=None):
        with self._connection(write=True) as db:
            self._investigation_tables(db)
            return self._publish_message(db, message, owner=owner, epoch=epoch, evidence=evidence)

    def publish_evidence(self, entries, *, owner, epoch):
        with self._connection(write=True) as db:
            self._investigation_tables(db)
            for message, evidence in entries:
                self._publish_message(db, message, owner=owner, epoch=epoch, evidence=evidence)

    def _publish_message(self, db, message, *, owner, epoch, evidence):
        if not isinstance(message, Message):
            raise ValueError('expected a typed message')
        if (message.kind == 'evidence') != isinstance(evidence, VerifiedEvidence):
            raise ValueError('evidence messages require verified metadata')
        body = document(asdict(message))
        report = document(asdict(evidence.evidence)) if evidence is not None else None
        checksum = digest([body, report, evidence.size if evidence is not None else None])
        run = self._owned(db, message.run_id, owner, epoch)
        existing = db.execute('SELECT run_id,payload_digest FROM messages WHERE message_id=?',
                              (message.message_id,)).fetchone()
        if existing is not None:
            if tuple(existing) != (message.run_id, checksum):
                raise Conflict('message ID was used with another body')
            return checksum
        graph = db.execute(
            'SELECT spec FROM investigation_plans WHERE run_id=? AND graph_rev=?',
            (message.run_id, message.graph_rev)).fetchone()
        latest = db.execute('SELECT MAX(revision) FROM graph_revisions WHERE run_id=?',
                            (message.run_id,)).fetchone()[0]
        if graph is None or latest != message.graph_rev or run['state'] != 'active':
            raise Conflict('message revision is not active')
        source = db.execute(
            'SELECT state,owner_epoch FROM attempts WHERE (run_id,graph_rev,task_id,attempt_no)=(?,?,?,?)',
            (message.run_id, message.graph_rev, message.from_task, message.from_attempt)).fetchone()
        if source is None or source['owner_epoch'] != epoch or source['state'] not in ('starting', 'live', 'unknown'):
            raise Conflict('message sender is not an active attempt')
        target = db.execute('SELECT 1 FROM tasks WHERE (run_id,graph_rev,task_id)=(?,?,?)',
                            (message.run_id, message.graph_rev, message.to_task)).fetchone()
        edge = db.execute('SELECT 1 FROM dependencies WHERE (run_id,graph_rev,task_id,predecessor)=(?,?,?,?)',
                          (message.run_id, message.graph_rev, message.to_task, message.from_task)).fetchone()
        reverse = db.execute('SELECT 1 FROM dependencies WHERE (run_id,graph_rev,task_id,predecessor)=(?,?,?,?)',
                             (message.run_id, message.graph_rev, message.from_task, message.to_task)).fetchone()
        if target is None or (message.to_task != message.from_task and edge is None and reverse is None):
            raise Conflict('message recipient is outside the permitted graph edges')
        limits = json.loads(graph[0])['limits']
        count = db.execute('SELECT COUNT(*) FROM investigation_messages WHERE (run_id,task_id)=(?,?)',
                           (message.run_id, message.from_task)).fetchone()[0]
        if count >= limits['max_messages_per_task']:
            raise Conflict('message budget exhausted')
        depth = 1
        if message.reply_to is not None:
            parent = db.execute('SELECT envelope,depth FROM investigation_messages WHERE run_id=? AND message_id=?',
                                (message.run_id, message.reply_to)).fetchone()
            if parent is None:
                raise Conflict('unknown reply parent')
            parent_body = json.loads(parent['envelope'])
            if (parent_body['to_task'], parent_body['from_task']) != (message.from_task, message.to_task):
                raise Conflict('reply is outside the original message edge')
            depth += parent['depth']
        if depth > limits['max_depth']:
            raise Conflict('message depth exhausted')
        if evidence is not None:
            item = evidence.evidence
            spec = self._dto(run).spec

            scope = dict(json.loads(graph[0])['scopes'])[message.from_task]
            if ((item.repo_id, item.base_commit, item.artifact_sha256) !=
                    (spec.repo_id, spec.base_commit, message.artifact_ref) or item.verifier != message.from_task
                    or not covered(item.path, scope)):
                raise Conflict('evidence does not match the approved artifact or task scope')
            bounded_int(evidence.size, 0, 8 * 1024 * 1024)
            db.execute('INSERT OR IGNORE INTO investigation_artifacts VALUES (?,?,?,?)',
                       (message.run_id, item.artifact_sha256, evidence.size, 'run'))
        elif not db.execute('SELECT 1 FROM investigation_artifacts WHERE run_id=? AND sha256=?',
                            (message.run_id, message.artifact_ref)).fetchone():
            raise Conflict('artifact is not visible to this run')
        db.execute('INSERT INTO messages VALUES (?,?,?)', (message.message_id, message.run_id, checksum))
        db.execute('INSERT INTO investigation_messages VALUES (?,?,?,?,?,?,?)',
                   (message.message_id, message.run_id, message.graph_rev, message.from_task, depth, body, report))
        self._event(db, message.run_id, owner, 'message.accepted', task_id=message.from_task,
                    attempt=message.from_attempt, artifact=message.artifact_ref, reason=message.kind)
        return checksum

    def publish_pair_message(self, message, *, owner, epoch):
        from .messages import PAIR_KINDS, pair_peer

        if not isinstance(message, Message) or message.kind not in PAIR_KINDS:
            raise ValueError('expected a typed Pair message')
        body = asdict(message)
        checksum = digest(body)
        with self._connection(write=True) as db:
            run = self._owned(db, message.run_id, owner, epoch)
            self._investigation_tables(db)
            previous = db.execute('SELECT run_id,payload_digest FROM messages WHERE message_id=?',
                                  (message.message_id,)).fetchone()
            if previous is not None:
                if tuple(previous) != (message.run_id, checksum):
                    raise Conflict('Pair message ID was used with another body')
                return checksum
            if self._dto(run).spec.mode != 'workspace_write' or run['state'] != 'active':
                raise Conflict('Pair messages require an active workspace run')
            latest = db.execute('SELECT MAX(revision) FROM graph_revisions WHERE run_id=?',
                                (message.run_id,)).fetchone()[0]
            if latest != message.graph_rev or pair_peer(message.from_task) != message.to_task:
                raise Conflict('Pair message is outside its active pair or graph')
            source = db.execute(
                "SELECT a.state,a.owner_epoch,s.session_id FROM attempts a JOIN sessions s "
                "ON (a.run_id,a.task_id,a.attempt_no)=(s.run_id,s.task_id,s.attempt_no) "
                "WHERE (a.run_id,a.graph_rev,a.task_id,a.attempt_no)=(?,?,?,?)",
                (message.run_id, message.graph_rev, message.from_task, message.from_attempt)).fetchone()
            target = db.execute('SELECT 1 FROM tasks WHERE (run_id,graph_rev,task_id)=(?,?,?)',
                                (message.run_id, message.graph_rev, message.to_task)).fetchone()
            if (source is None or target is None or source['owner_epoch'] != epoch
                    or source['state'] not in ('starting', 'live', 'unknown')):
                raise Conflict('Pair message is missing its active sender or recipient')
            if message.from_task.startswith('driver-') and not db.execute(
                    'SELECT 1 FROM writer_leases WHERE session_id=? AND epoch=? AND writer_active=1',
                    (source['session_id'], epoch)).fetchone():
                raise Conflict('Pair driver no longer owns its writer epoch')
            if db.execute("SELECT COUNT(*) FROM pair_envelopes WHERE run_id=? AND task_id=?",
                          (message.run_id, message.from_task)).fetchone()[0] >= 8:
                raise Conflict('Pair message budget exhausted')
            if message.reply_to is not None:
                reply = db.execute("SELECT envelope FROM pair_envelopes WHERE run_id=? AND graph_rev=? AND message_id=?",
                                   (message.run_id, message.graph_rev, message.reply_to)).fetchone()
                if reply is None or json.loads(reply[0])['from_task'] != message.to_task:
                    raise Conflict('Pair reply is outside its active pair')
            db.execute('INSERT INTO messages VALUES (?,?,?)', (message.message_id, message.run_id, checksum))
            db.execute('INSERT INTO pair_envelopes VALUES (?,?,?,?,?)',
                       (message.message_id, message.run_id, message.graph_rev, message.from_task, document(body)))
            self._event(db, message.run_id, owner, 'message.accepted', task_id=message.from_task,
                        attempt=message.from_attempt, artifact=message.artifact_ref, reason=message.kind)
            return checksum

    def pair_messages(self, run_id, graph_rev, to_task):
        with self._connection() as db:
            if db is None or not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='pair_envelopes'").fetchone():
                return ()
            return tuple(body for row in db.execute(
                'SELECT envelope FROM pair_envelopes WHERE run_id=? AND graph_rev=? ORDER BY rowid',
                (run_id, graph_rev)) if (body := json.loads(row[0]))['to_task'] == to_task)

    def record_contradiction(self, run_id, graph_rev, claim_id, *, owner, epoch):
        text_id(claim_id)
        with self._connection(write=True) as db:
            run = self._owned(db, run_id, owner, epoch)
            if run['state'] != 'active':
                raise Conflict('investigation is not active')
            artifact = digest([graph_rev, claim_id])
            if not db.execute("SELECT 1 FROM events WHERE run_id=? AND kind='verify.result' AND artifact_ref=?",
                              (run_id, artifact)).fetchone():
                self._event(db, run_id, owner, 'verify.result', reason='evidence_contradicted', artifact=artifact)

    def investigation_messages(self, run_id):
        with self._connection() as db:
            if db is None or not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='investigation_messages'").fetchone():
                return ()
            return tuple((json.loads(row[0]), json.loads(row[1]) if row[1] else None)
                         for row in db.execute("SELECT envelope,evidence FROM investigation_messages "
                                               "WHERE run_id=? ORDER BY rowid", (run_id,)))

    def cas_transition(self, run_id, expected_revision, state, *, owner, epoch, reason=None, artifact=None,
                       integration=None):
        """Run-level CAS. Integration requires a durable immutable intent reference."""
        if reason is not None:
            text_id(reason)
        if artifact is not None:
            text_id(artifact)
        if (state == 'integrating') != isinstance(integration, IntegrationIntent):
            raise ValueError('integration requires a typed intent')
        with self._connection(write=True) as db:
            row = self._owned(db, run_id, owner, epoch)
            self._edge(RUN_EDGES, row, expected_revision, state)
            if state in ('succeeded', 'failed', 'cancelled', 'integrating') and db.execute(
                    "SELECT 1 FROM attempts WHERE run_id=? AND state!='terminated'", (run_id,)).fetchone():
                raise Conflict('unsettled attempts prevent this transition')
            if integration is not None:
                if self._dto(row).spec.mode != 'workspace_write':
                    raise Conflict('read-only run cannot integrate')
                db.execute('INSERT INTO integration_intents VALUES(?,?,?)',
                           (run_id, expected_revision + 1, document(asdict(integration))))
                artifact = digest(asdict(integration))
            db.execute('UPDATE runs SET state=?,revision=revision+1 WHERE run_id=?', (state, run_id))
            self._event(db, run_id, owner, 'run.state', before=row['state'], after=state, reason=reason, artifact=artifact)
            return self._dto(self._run(db, run_id))

    def assert_integration(self, run_id, revision, *, owner, epoch):
        with self._connection() as db:
            row = self._owned(db, run_id, owner, epoch)
            if row['state'] != 'integrating' or row['revision'] != revision:
                raise Conflict('integration is no longer owned at this revision')

    def integration_intent(self, run_id):
        with self._connection() as db:
            row = None if db is None else db.execute(
                'SELECT document FROM integration_intents WHERE run_id=?', (run_id,)).fetchone()
            return None if row is None else IntegrationIntent(**json.loads(row['document']))

    @staticmethod
    def _edge(edges, row, expected_revision, state):
        bounded_int(expected_revision, 0, 2**63 - 2)
        if row is None or row['revision'] != expected_revision or state not in edges.get(row['state'], ()):
            raise Conflict('stale revision or illegal execution transition')

    def transition_task(self, run_id, graph_rev, task_id, revision, state, *, owner, epoch, artifact=None):
        if artifact is not None:
            hash_id(artifact)
            if state != 'succeeded':
                raise ValueError('only a successful task can publish an artifact')
        if state == 'running':
            raise Conflict('a running task requires an atomic attempt start')
        with self._connection(write=True) as db:
            run = self._owned(db, run_id, owner, epoch)
            latest = db.execute('SELECT MAX(revision) FROM graph_revisions WHERE run_id=?', (run_id,)).fetchone()[0]
            if run['state'] not in ('active', 'cancelling', 'needs_attention') or graph_rev != latest:
                raise Conflict('task graph or run state is stale')
            if run['state'] == 'cancelling' and state not in ('cancelling', 'cancelled', 'needs_attention'):
                raise Conflict('run is cancelling')
            key = (run_id, graph_rev, task_id)
            row = db.execute('SELECT * FROM tasks WHERE run_id=? AND graph_rev=? AND task_id=?', key).fetchone()
            self._edge(TASK_EDGES, row, revision, state)
            if state == 'ready' and db.execute("""SELECT 1 FROM dependencies d JOIN tasks t ON
                    (d.run_id,d.graph_rev,d.predecessor)=(t.run_id,t.graph_rev,t.task_id)
                    WHERE (d.run_id,d.graph_rev,d.task_id)=(?,?,?) AND t.state!='succeeded'""", key).fetchone():
                raise Conflict('task dependencies have not succeeded')
            if state in ('ready', 'verifying', 'succeeded', 'failed', 'cancelled') and db.execute(
                    "SELECT 1 FROM attempts WHERE run_id=? AND task_id=? AND state!='terminated'",
                    (run_id, task_id)).fetchone():
                raise Conflict('task has an unsettled attempt')
            db.execute('UPDATE tasks SET state=?,revision=revision+1 WHERE (run_id,graph_rev,task_id)=(?,?,?)',
                       (state, *key))
            self._event(db, run_id, owner, 'task.state', before=row['state'], after=state, task_id=task_id, artifact=artifact)
            return revision + 1

    def task(self, run_id, graph_rev, task_id):
        with self._connection() as db:
            if db is None:
                return None
            row = db.execute('SELECT * FROM tasks WHERE (run_id,graph_rev,task_id)=(?,?,?)',
                             (run_id, graph_rev, task_id)).fetchone()
            if row is not None:
                return {**dict(row), 'spec': json.loads(row['spec'])}
            return None

    def pending(self):
        with self._connection() as db:
            if db is None:
                return ()
            return tuple(row[0] for row in db.execute(
                "SELECT run_id FROM runs WHERE state IN ('queued','active','cancelling','integrating') ORDER BY rowid"))

    def graph_revision(self, run_id):
        with self._connection() as db:
            return 0 if db is None else db.execute(
                'SELECT COALESCE(MAX(revision), 0) FROM graph_revisions WHERE run_id=?', (run_id,)
            ).fetchone()[0]

    def unsettled_other(self, run_id):
        with self._connection() as db:
            return db is not None and db.execute(
                "SELECT 1 FROM attempts WHERE run_id!=? AND state!='terminated' LIMIT 1", (run_id,)
            ).fetchone() is not None

    def task_artifact(self, run_id, task_id, *, graph_rev=None):
        with self._connection() as db:
            if db is None:
                return None
            accepted = db.execute(
                "SELECT seq FROM events WHERE run_id=? AND kind='graph.accepted' ORDER BY seq", (run_id,)
            ).fetchall()
            revision = len(accepted) if graph_rev is None else graph_rev
            if not 1 <= revision <= len(accepted):
                return None
            after = accepted[revision - 1][0]
            before = accepted[revision][0] if revision < len(accepted) else 2**63 - 1
            row = db.execute(
                "SELECT artifact_ref FROM events WHERE run_id=? AND task_id=? AND kind='task.state' "
                "AND state_to='succeeded' AND seq>? AND seq<? ORDER BY seq DESC LIMIT 1",
                (run_id, task_id, after, before)).fetchone()
            return None if row is None else row[0]

    def latest_attempt(self, run_id, graph_rev, task_id):
        with self._connection() as db:
            row = None if db is None else db.execute(
                "SELECT * FROM attempts WHERE run_id=? AND graph_rev=? AND task_id=? "
                "ORDER BY attempt_no DESC LIMIT 1", (run_id, graph_rev, task_id)).fetchone()
            if row is None:
                return None
            session = db.execute(
                "SELECT * FROM sessions WHERE (run_id,task_id,attempt_no)=(?,?,?)",
                (run_id, task_id, row['attempt_no'])).fetchone()
            return self._attempt(row), self._session(session)

    @staticmethod
    def _attempt(row):
        return Attempt(**{key: row[key] for key in Attempt.__dataclass_fields__})

    @staticmethod
    def _session(row):
        return Session(**{**dict(row), 'state': SessionState(row['state']),
                          'handle': RuntimeHandle(**json.loads(row['handle'])) if row['handle'] else None})

    def session(self, session_id):
        with self._connection() as db:
            row = None if db is None else db.execute('SELECT * FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            return None if row is None else self._session(row)

    def lease(self, session_id):
        with self._connection() as db:
            row = None if db is None else db.execute('SELECT * FROM writer_leases WHERE session_id=?', (session_id,)).fetchone()
            return None if row is None else WriterLease(**{**dict(row), 'writer_active': bool(row['writer_active'])})

    def route_history(self, run_id, graph_rev, task_id):
        with self._connection() as db:
            if db is None or db.execute('PRAGMA user_version').fetchone()[0] < DATABASE_VERSION:
                return ()
            return tuple(json.loads(row[0]) for row in db.execute(
                'SELECT decision FROM route_decisions WHERE run_id=? AND graph_rev=? AND task_id=? ORDER BY rowid',
                (run_id, graph_rev, task_id)))

    def route_decision(self, start_key):
        with self._connection() as db:
            if db is None or db.execute('PRAGMA user_version').fetchone()[0] < DATABASE_VERSION:
                return None
            row = db.execute('SELECT decision FROM route_decisions WHERE start_key=?', (start_key,)).fetchone()
            return None if row is None else json.loads(row[0])

    def _route(self, db, run_id, graph_rev, task_id, start_key, decision, owner):
        from .selection import RouteDecision

        if not isinstance(decision, RouteDecision):
            raise ValueError('expected an auditable route decision')
        body = asdict(decision)
        db.execute('INSERT INTO route_decisions VALUES (?,?,?,?,?)',
                   (start_key, run_id, graph_rev, task_id, document(body)))
        self._event(db, run_id, owner, 'route.decision', task_id=task_id, artifact=digest(body),
                    reason='selected' if decision.chosen else 'no_eligible_candidate')

    def reject_route(self, run_id, graph_rev, task_id, start_key, decision, *, owner, epoch):
        if decision.chosen is not None:
            raise ValueError('expected a rejected route')
        with self._connection(write=True) as db:
            run = self._owned(db, run_id, owner, epoch)
            latest = db.execute('SELECT MAX(revision) FROM graph_revisions WHERE run_id=?', (run_id,)).fetchone()[0]
            if run['state'] != 'active' or graph_rev != latest:
                raise Conflict('route decision has a stale graph or run state')
            self._route(db, run_id, graph_rev, task_id, start_key, decision, owner)

    def cloud_charge(self, charge_id, *, intent_digest):
        request_key(charge_id)
        with self._connection() as db:
            if db is None or db.execute('PRAGMA user_version').fetchone()[0] < DATABASE_VERSION:
                return None
            row = db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone()
            if row is not None and row['intent_digest'] != intent_digest:
                raise Conflict('charge ID was used with another intent')
            return dict(row) if row is not None else None

    def begin_cloud_charge(self, *, charge_id, intent_digest, run_id, repo, actor, base, reserve,
                           site_limit, run_limit, deadline, intent):
        request_key(charge_id)
        hash_id(intent_digest)
        if digest(intent) != intent_digest:
            raise ValueError('cloud intent digest mismatch')
        bounded_int(reserve, 1, 10**12)
        bounded_int(site_limit, 1, 10**12)
        bounded_int(run_limit, 1, site_limit)
        with self._connection(write=True) as db:
            prior = db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone()
            if prior is not None:
                if prior['intent_digest'] != intent_digest:
                    raise Conflict('charge ID was used with another intent')
                return dict(prior), False
            run = self._run(db, run_id)
            if run is None or run['actor_id'] != actor:
                raise Conflict('cloud charge has no matching run')
            spec = self._dto(run).spec
            now = self.clock()
            if ((spec.repo_id, spec.base_commit) != (repo, base) or run['state'] not in ('queued', 'active')
                    or min(run['deadline_at'], deadline) <= now):
                raise Conflict('cloud charge has no active matching Git snapshot')
            period = datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m')
            site_total = db.execute('SELECT COALESCE(SUM(COALESCE(actual,reserve)),0) FROM cloud_charges WHERE period=?',
                                    (period,)).fetchone()[0]
            run_total = db.execute('SELECT COALESCE(SUM(COALESCE(actual,reserve)),0) FROM cloud_charges WHERE run_id=?',
                                   (run_id,)).fetchone()[0]
            if reserve > min(site_limit - site_total, run_limit - run_total):
                raise Conflict('cloud budget exhausted')
            db.execute("INSERT INTO cloud_charges VALUES (?,?,?,?,?,?,NULL,'reserved',NULL)",
                       (charge_id, run_id, period, intent_digest, document(intent), reserve))
            self._event(db, run_id, actor, 'charge.intent', artifact=intent_digest)
            row = db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone()
            return dict(row), True

    def dispatch_cloud_charge(self, charge_id, *, deadline):
        with self._connection(write=True) as db:
            row = db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone()
            if row is None or row['state'] != 'reserved':
                raise Conflict('cloud charge was already dispatched')
            run = self._run(db, row['run_id'])
            if run['state'] not in ('queued', 'active') or min(run['deadline_at'], deadline) <= self.clock():
                raise Conflict('cloud run is no longer active')
            db.execute("UPDATE cloud_charges SET state='dispatching' WHERE charge_id=?", (charge_id,))

    def deny_cloud_charge(self, charge_id):
        with self._connection(write=True) as db:
            row = db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone()
            if row is None or row['state'] != 'reserved':
                raise Conflict('cloud charge can no longer be denied without reconciliation')
            db.execute("UPDATE cloud_charges SET state='denied',actual=0 WHERE charge_id=?", (charge_id,))
            actor = self._run(db, row['run_id'])['actor_id']
            self._event(db, row['run_id'], actor, 'charge.receipt', reason='denied', artifact=row['intent_digest'])
            return dict(db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone())

    def end_cloud_charge(self, charge_id, *, actual=None, response_digest=None):
        with self._connection(write=True) as db:
            row = db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone()
            if row is None or row['state'] != 'dispatching':
                raise Conflict('cloud charge is not awaiting settlement')
            if actual is not None:
                bounded_int(actual, 0, row['reserve'])
                hash_id(response_digest)
            elif response_digest is not None:
                raise ValueError('unverified charges cannot record a response')
            state = 'unknown' if actual is None else 'settled'
            db.execute('UPDATE cloud_charges SET state=?,actual=?,response_digest=? WHERE charge_id=?',
                       (state, actual, response_digest, charge_id))
            actor = self._run(db, row['run_id'])['actor_id']
            self._event(db, row['run_id'], actor, 'charge.receipt', reason=state,
                        artifact=response_digest or row['intent_digest'])
            return dict(db.execute('SELECT * FROM cloud_charges WHERE charge_id=?', (charge_id,)).fetchone())

    def start_attempt(self, run_id, graph_rev, task_id, revision, *, owner, epoch, start_key,
                      runtime_pin, config_id, config_ref, workspace_id=None, common_dir_id=None, lease_s=None, route_decision=None):
        request_key(start_key)
        for field in (runtime_pin, config_id, config_ref):
            text_id(field)
        if workspace_id is not None:
            text_id(workspace_id)
            text_id(common_dir_id)
            bounded_int(lease_s, 1, 86400)
        with self._connection(write=True) as db:
            run = self._owned(db, run_id, owner, epoch)
            prior = db.execute('SELECT * FROM attempts WHERE start_key=?', (start_key,)).fetchone()
            body = [run_id, graph_rev, task_id, revision, runtime_pin, config_id,
                    config_ref, workspace_id, common_dir_id, lease_s]
            if route_decision is not None:
                if route_decision.chosen is None or route_decision.chosen.pin != runtime_pin:
                    raise ValueError('route decision does not pin this attempt')
                body.append(asdict(route_decision))
            request_digest = digest(body)
            if prior is not None:
                if prior['request_digest'] != request_digest:
                    raise Conflict('attempt start key was used with another body')
                session = db.execute('SELECT * FROM sessions WHERE (run_id,task_id,attempt_no)=(?,?,?)',
                                     (prior['run_id'], prior['task_id'], prior['attempt_no'])).fetchone()
                return self._attempt(prior), self._session(session)
            if run['state'] != 'active' or run['deadline_at'] <= self.clock():
                raise Conflict('run cannot start another attempt')
            latest = db.execute('SELECT MAX(revision) FROM graph_revisions WHERE run_id=?', (run_id,)).fetchone()[0]
            if graph_rev != latest:
                raise Conflict('attempt graph revision is stale')
            key = run_id, graph_rev, task_id
            task = db.execute('SELECT * FROM tasks WHERE (run_id,graph_rev,task_id)=(?,?,?)', key).fetchone()
            self._edge(TASK_EDGES, task, revision, 'running')
            if db.execute("SELECT 1 FROM attempts WHERE run_id=? AND task_id=? AND state!='terminated'",
                          (run_id, task_id)).fetchone():
                raise Conflict('prior attempt requires reconciliation')
            if bool(json.loads(task['spec'])['write_scope']) != (workspace_id is not None):
                raise Conflict('workspace writer lease must match the task write scope')
            if workspace_id is not None:
                spec = RunSpecV1(**json.loads(run['spec']))
                identity = spec.repo_id, common_dir_id, spec.base_commit
                db.execute('INSERT OR IGNORE INTO workspaces VALUES(?,?,?,?)', (workspace_id, *identity))
                recorded = db.execute('SELECT repo_id,common_dir_id,base_commit FROM workspaces WHERE workspace_id=?',
                                      (workspace_id,)).fetchone()
                if tuple(recorded) != identity:
                    raise Conflict('workspace identity changed')
            number = db.execute('SELECT COALESCE(MAX(attempt_no),0)+1 FROM attempts WHERE run_id=? AND task_id=?',
                                (run_id, task_id)).fetchone()[0]
            session_id = str(uuid4())
            db.execute("""INSERT INTO attempts(run_id,task_id,attempt_no,graph_rev,owner_epoch,runtime_pin,config_id,
                                               workspace_id,start_key,state,request_digest) VALUES(?,?,?,?,?,?,?,?,?,'prepared',?)""",
                       (run_id, task_id, number, graph_rev, epoch, runtime_pin, config_id, workspace_id, start_key,
                        request_digest))
            db.execute("""INSERT INTO sessions(session_id,run_id,task_id,attempt_no,state,workspace_id,config_ref)
                          VALUES(?,?,?,?,'prepared',?,?)""",
                       (session_id, run_id, task_id, number, workspace_id, config_ref))
            if workspace_id is not None:
                try:
                    db.execute('INSERT INTO writer_leases VALUES(?,?,?,?,1)',
                               (session_id, workspace_id, epoch, min(run['deadline_at'], self.clock() + lease_s)))
                except sqlite3.IntegrityError as error:
                    raise Conflict('workspace already has a writer') from error
            if route_decision is not None:
                self._route(db, run_id, graph_rev, task_id, start_key, route_decision, owner)
            db.execute("UPDATE tasks SET state='running',revision=revision+1 WHERE (run_id,graph_rev,task_id)=(?,?,?)",
                       key)
            self._event(db, run_id, owner, 'task.state', before=task['state'], after='running', task_id=task_id)
            self._event(db, run_id, owner, 'attempt.state', after='prepared', task_id=task_id, attempt=number)
            self._event(db, run_id, owner, 'session.state', after='prepared', task_id=task_id, attempt=number)
            attempt = db.execute('SELECT * FROM attempts WHERE start_key=?', (start_key,)).fetchone()
            session = db.execute('SELECT * FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            return self._attempt(attempt), self._session(session)

    def transition_session(self, session_id, revision, state, *, owner, epoch, handle=None, proof=None):
        """Persist start intent and only release a writer after confirmed termination."""
        if handle is not None and not isinstance(handle, RuntimeHandle):
            raise ValueError('expected a runtime handle with process identity')
        with self._connection(write=True) as db:
            row = db.execute('SELECT * FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            self._edge(SESSION_EDGES, row, revision, state)
            if row['run_id'] is None:
                raise Conflict('session is not managed by a run')
            run = self._owned(db, row['run_id'], owner, epoch)
            if state in ('starting', 'live') and (run['state'] != 'active' or run['deadline_at'] <= self.clock()):
                raise Conflict('run cannot launch or resume a session')
            original = self._session(row).handle
            if state == 'live' and (handle is None or original is not None and original != handle):
                raise Conflict('runtime handle is absent or changed')
            if handle is not None and state != 'live':
                raise Conflict('runtime identity must be bound when entering live')
            if state == 'terminated' and row['state'] != 'prepared' and proof not in ('exited', 'stopped', 'never-started'):
                raise Conflict('terminating a started session requires evidence')
            if proof == 'never-started' and (original is not None or row['state'] not in ('starting', 'unknown')):
                raise Conflict('never-started proof contradicts runtime identity')
            if state == 'starting':
                lease = db.execute('SELECT deadline_at FROM writer_leases WHERE session_id=?', (session_id,)).fetchone()
                if lease and lease['deadline_at'] <= self.clock():
                    raise Conflict('writer lease expired before launch intent')
            db.execute('UPDATE sessions SET state=?,revision=revision+1,handle=COALESCE(?,handle) WHERE session_id=?',
                       (state, document(asdict(handle)) if handle else None, session_id))
            key = row['run_id'], row['task_id'], row['attempt_no']
            attempt = db.execute('SELECT state FROM attempts WHERE (run_id,task_id,attempt_no)=(?,?,?)', key).fetchone()
            if state in ATTEMPT_EDGES.get(attempt['state'], ()):
                db.execute('UPDATE attempts SET state=?,revision=revision+1 WHERE (run_id,task_id,attempt_no)=(?,?,?)',
                           (state, *key))
                self._event(db, row['run_id'], owner, 'attempt.state', before=attempt['state'], after=state,
                            task_id=row['task_id'], attempt=row['attempt_no'])
            if state == 'terminated':
                db.execute('UPDATE writer_leases SET writer_active=0 WHERE session_id=?', (session_id,))
            self._event(db, row['run_id'], owner, 'session.state', before=row['state'], after=state,
                        task_id=row['task_id'], attempt=row['attempt_no'], reason=proof)
            return self._session(db.execute('SELECT * FROM sessions WHERE session_id=?', (session_id,)).fetchone())

    def backup(self, destination):
        """Make an independent SQLite snapshot before a future schema migration."""
        path = Path(destination)
        with self._connection() as source:
            if source is None:
                raise ValueError('no Execution database to back up')
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            try:
                with closing(sqlite3.connect(path)) as target:
                    source.backup(target)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return path
