"""Management API: localhost-only, authenticated, P2b/P2c/P3.

Every GET requires an opaque server-side session cookie. No credential is put in a URL.
POST /session is rate-limited and origin/Host allowlisted. DELETE /session requires the
CSRF token. Probe jobs are accepted explicitly; configure, apply and destructive
operations remain registered and unimplemented. The built dashboard assets are served
from the same localhost origin.
"""
from dataclasses import asdict
import datetime
import os
import stat
import re
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from .dto import (ErrorDTO, SessionDTO, SessionLoginDTO, CapabilitiesDTO, OverviewDTO, now_iso,
                  NodeDTO, NodeListDTO, ProbeSnapshotDTO, ModelTargetDTO, ModelListDTO, AgentDTO, AgentListDTO,
                  ConfigurationResourceDTO, ConfigurationResourcesDTO, ConfigurationHistoryDTO, RelatedDTO,
                  EngineDTO, EngineListDTO, DeploymentsDTO, DashboardDeploymentDTO,
                  RunSummaryDTO, RunPageDTO, RunViewDTO, RunEventsDTO, RunEventDTO, SubmitRunDTO, CancelRunDTO,
                  PlanPreviewDTO, PlanPageDTO, ApprovePlanDTO, RequestApplyDTO, ApplyRequestDTO, CapacityViewDTO)
from .errors import ApiError
from .operations import (OPERATIONS, execution_actor, execution_operations,
                         intent_access, operations_for)
from .releases import execution_settings
from .cache import SnapshotCache, SnapshotUnavailable, decode_cursor, encode_cursor, page
from .reads import SNAPSHOTS
from .relations import related as related_resources
from .engines import build_engine_snapshot
from . import deployments as deployment_records
from agentiac.operations.dto import JobRequestDTO, JobAcceptedDTO, JobDTO, JobListDTO, EventsDTO, LogChunkDTO
from agentiac.operations import ledger as ledger_module
from agentiac.operations.ledger import Ledger
from agentiac.operations.plan_store import PlanStore
from agentiac.execution.contracts import Conflict, SchemaError, digest, hash_id, request_key
from agentiac.execution.service import ExecutionService
from agentiac import repo_policy
from .session import SessionStore

from .paths import ROOT, SOURCE_ROOT, SESSION_PATH, DEPLOYMENT_HISTORY, require_ready
from .lifecycle import StateLock


@asynccontextmanager
async def lifespan(application):
    with StateLock(SESSION_PATH.parent):
        require_ready(SESSION_PATH.parent)
        from .snapshots import validate_startup
        validate_startup(SESSION_PATH.parent)
        yield

app = FastAPI(title='agentiac management API', version='0.1', lifespan=lifespan,
              responses={code: {'model': ErrorDTO} for code in (400, 401, 403, 404, 409, 410, 413, 415, 422, 429, 503)})


async def security_headers(request, call_next):
    host = request.headers.get('host', '')
    if not LOCAL_HOST.fullmatch(host):
        response = await api_error_handler(request, ApiError(400, 'host_not_allowed', 'localhost Host is required'))
    elif request.method in {'POST', 'PATCH', 'PUT', 'DELETE'} and not origin_allowed(request):
        response = await api_error_handler(request, ApiError(403, 'origin_not_allowed', 'same origin is required'))
    elif request.method in {'POST', 'PATCH', 'PUT'}:
        if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
            response = await api_error_handler(request, ApiError(415, 'content_type', 'JSON content type is required'))
        else:
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > 16384:
                    break
            if len(body) > 16384:
                response = await api_error_handler(request, ApiError(413, 'body_size', 'request body exceeds 16 KiB'))
            else:
                request._body = bytes(body)
                response = await call_next(request)
    else:
        response = await call_next(request)
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; form-action 'self'; "
        "frame-ancestors 'none'; base-uri 'self'")
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=()'
    return response


app.add_middleware(BaseHTTPMiddleware, dispatch=security_headers)

LOCAL_HOST = re.compile(r'(127\.0\.0\.1|localhost)(?::\d{1,5})?')


# State files whose directory, permissions and schema this process has already prepared.
# Later requests open them without DDL/chmod and refuse a missing file instead of recreating it.
_PREPARED = set()
_PREPARED_LOCK = threading.Lock()


def _prepared(key, factory):
    with _PREPARED_LOCK:
        fresh = key not in _PREPARED
        store = factory(create=fresh)
        _PREPARED.add(key)
    return store


def operation_ledger():
    ledger = _prepared(('ledger', str(ledger_module.DB_PATH), str(ROOT)),
                       lambda create: Ledger(ROOT, create=create))
    try:
        yield ledger
    finally:
        ledger.close()


def session_store():
    return _prepared(('session', str(SESSION_PATH)), lambda create: SessionStore(SESSION_PATH, create=create))


def origin_allowed(request: Request):
    origin = request.headers.get('origin')
    host = request.headers.get('host')
    return bool(origin and host and LOCAL_HOST.fullmatch(host)
                and origin == f'{request.url.scheme}://{host}')


def require_session(request: Request):
    sid = request.cookies.get('management_session')
    if not sid:
        raise ApiError(401, 'unauthorized', 'no server-side session cookie', retryable=False)
    session = session_store().read(sid)
    if session is None:
        raise ApiError(401, 'unauthorized', 'session is missing or expired', retryable=False)
    return session


def check_permission(session, required):
    rank = {'viewer': 0, 'operator': 1, 'admin': 2}
    if rank[session['permission']] < rank[required]:
        raise ApiError(403, 'permission', f'{required} permission is required', retryable=False)


def require_csrf(request: Request, session):
    token = request.headers.get('x-csrf-token')
    if token != session['csrf_token']:
        raise ApiError(403, 'csrf', 'CSRF token does not match the session', retryable=False)
    if not origin_allowed(request):
        raise ApiError(403, 'origin_not_allowed', 'only localhost origin is allowed', retryable=False)


@app.exception_handler(ApiError)
async def api_error_handler(request, error):
    return JSONResponse(status_code=error.status,
                        content=ErrorDTO(code=error.code, message=error.message,
                                   request_id=uuid4().hex, retryable=error.retryable,
                                   details=error.details).model_dump())


@app.exception_handler(sqlite3.Error)
@app.exception_handler(SchemaError)
async def sqlite_error_handler(request, error):
    return await api_error_handler(request, ApiError(503, 'state_unavailable', 'Saved state is unavailable'))


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, error):
    # Pydantic errors can contain the complete submitted password/body; never echo them.
    return await api_error_handler(request, ApiError(422, 'schema_error', 'request validation failed'))


@app.get('/api/v1/capabilities', response_model=CapabilitiesDTO)
def capabilities(request: Request, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    return CapabilitiesDTO(schema_version=1, as_of=now_iso(), operations=[*operations_for(ledger), *execution_operations(execution_settings(ROOT), session)])


# Resource lists and details read per-process snapshots of the declaration files (cache.py).
SNAPSHOT_CACHE = SnapshotCache()


def snapshot(kind):
    build, row_id = ((build_engine_snapshot, lambda row: row['id']) if kind == 'engines'
                     else SNAPSHOTS[kind])
    try:
        return SNAPSHOT_CACHE.get(kind, str(ROOT), lambda: build(ROOT), row_id)
    except SnapshotUnavailable:
        raise ApiError(503, 'snapshot_unavailable', f'{kind} declarations could not be read; see the API journal',
                       retryable=True) from None


def listing(kind, limit, cursor):
    current = snapshot(kind)
    try:
        rows, next_cursor = page(current, limit, cursor)
    except ValueError as error:
        raise ApiError(422, 'schema_error', str(error), retryable=False) from None
    return current, rows, {'schema_version': 1, 'as_of': now_iso(), 'next_cursor': next_cursor,
                           'snapshot': SNAPSHOT_CACHE.describe(current)}


def target_names():
    """Route key -> node-first display name, for responses that mention route targets. Retired keys
    (naming stage 2) map to their new target's name, so saved logs and history read in today's names."""
    current = snapshot('models').extra['names']
    retired = snapshot('models').extra.get('retired', {})
    return {**{old: current.get(new, new) for old, new in retired.items()}, **current}


def with_probe(row, ledger):
    # model_copy does not validate; build the DTO so the ledger record is checked as before.
    probe = ledger.probe_snapshot(row.id)
    return row.model_copy(update={'probe': ProbeSnapshotDTO.model_validate(probe) if probe else None})


@app.get('/api/v1/overview', response_model=OverviewDTO)
def overview(request: Request, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    declared = SNAPSHOT_CACHE.freshness(str(ROOT)) or {'declared': 'no snapshot read yet'}
    return OverviewDTO(schema_version=1, as_of=now_iso(), operations=[*operations_for(ledger), *execution_operations(execution_settings(ROOT), session)],
                       freshness={**declared, 'hardware': 'artifact freshness unknown', 'status': 'unknown'})


@app.get('/api/v1/nodes', response_model=NodeListDTO)
def nodes(request: Request, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None, ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    _, rows, body = listing('nodes', limit, cursor)
    return {**body, 'nodes': [with_probe(row, ledger) for row in rows]}


@app.get('/api/v1/nodes/{node_id}', response_model=NodeDTO)
def node(request: Request, node_id: str, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    row = snapshot('nodes').by_id(node_id)
    if row is None:
        raise ApiError(404, 'unknown_node', 'node is not declared in inventory', retryable=False)
    return with_probe(row, ledger)


@app.get('/api/v1/models', response_model=ModelListDTO)
def models(request: Request, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None):
    check_permission(session, 'viewer')
    current, rows, body = listing('models', limit, cursor)
    return {**body, 'current': current.extra['current'], 'current_name': current.extra['names'].get(current.extra['current']),
            'targets': rows}


@app.get('/api/v1/models/{target}', response_model=ModelTargetDTO)
def model(request: Request, target: str, session=Depends(require_session)):
    check_permission(session, 'viewer')
    models = snapshot('models')
    row = models.by_id(models.extra.get('retired', {}).get(target, target))  # a retired key still finds its target
    if row is None:
        raise ApiError(404, 'unknown_model', 'model target is not in the catalogue', retryable=False)
    return row


@app.get('/api/v1/engines', response_model=EngineListDTO)
def engines(request: Request, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None):
    check_permission(session, 'viewer')
    current, rows, body = listing('engines', limit, cursor)
    return {**body, 'engines': rows, 'lifecycle_issues': current.extra.get('lifecycle_issues', []),
            'target_names': current.extra.get('names', {})}


@app.get('/api/v1/engines/{engine_id}', response_model=EngineDTO)
def engine(request: Request, engine_id: str, session=Depends(require_session)):
    check_permission(session, 'viewer')
    row = snapshot('engines').by_id(engine_id)
    if row is None:
        raise ApiError(404, 'unknown_engine', 'no declared backend pins this engine release', retryable=False)
    return row


@app.get('/api/v1/deployments', response_model=DeploymentsDTO)
def deployments(request: Request, session=Depends(require_session)):
    """Control deploy, route and dashboard release history from local files (bounded; no command runs)."""
    check_permission(session, 'viewer')
    history = deployment_records.dashboard(DEPLOYMENT_HISTORY)
    return {'schema_version': 1, 'as_of': now_iso(), 'control': deployment_records.control(ROOT),
            'route': deployment_records.route(ROOT, snapshot('models').extra['current']),
            'dashboard_current': history['current'], 'dashboard': history['entries'], 'target_names': target_names()}


@app.get('/api/v1/deployments/{deployment_id}', response_model=DashboardDeploymentDTO)
def deployment(request: Request, deployment_id: str, session=Depends(require_session)):
    check_permission(session, 'viewer')
    for entry in deployment_records.dashboard(DEPLOYMENT_HISTORY)['entries']:
        if entry['id'] == deployment_id:
            return entry
    raise ApiError(404, 'unknown_deployment', 'no dashboard deployment record has this ID', retryable=False)


@app.get('/api/v1/agents', response_model=AgentListDTO)
def agents(request: Request, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None):
    check_permission(session, 'viewer')
    _, rows, body = listing('agents', limit, cursor)
    return {**body, 'agents': rows}


@app.get('/api/v1/agents/{agent_id}', response_model=AgentDTO)
def agent(request: Request, agent_id: str, session=Depends(require_session)):
    check_permission(session, 'viewer')
    row = snapshot('agents').by_id(agent_id)
    if row is None:
        raise ApiError(404, 'unknown_agent', 'agent is not declared', retryable=False)
    return row


@app.get('/api/v1/configuration/resources', response_model=ConfigurationResourcesDTO)
def resources(request: Request, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None):
    check_permission(session, 'viewer')
    current, rows, body = listing('configuration', limit, cursor)
    return {**body, 'resources': rows, 'route': current.extra['route'], 'references': current.extra['references'],
            'target_names': target_names()}


@app.get('/api/v1/configuration/resources/{resource_id:path}', response_model=ConfigurationResourceDTO)
def resource(request: Request, resource_id: str, session=Depends(require_session)):
    check_permission(session, 'viewer')
    row = snapshot('configuration').by_id(resource_id)
    if row is None:
        raise ApiError(404, 'unknown_resource', 'configuration resource is not declared', retryable=False)
    return row


RELATED_JOBS = 10


@app.get('/api/v1/related/{kind}/{resource_id:path}', response_model=RelatedDTO)
def related(request: Request, kind: Literal['nodes', 'models', 'engines', 'agents', 'configuration'], resource_id: str,
            session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    snapshots = {name: snapshot(name) for name in SNAPSHOTS}
    snapshots['engines'] = snapshot('engines')
    if kind == 'models':  # a retired key (naming stage 2) still names its target
        resource_id = snapshots['models'].extra.get('retired', {}).get(resource_id, resource_id)
    jobs = ledger.recent_for_target(resource_id, RELATED_JOBS) if kind == 'nodes' else ()
    relations = related_resources(kind, resource_id, snapshots, jobs)
    if relations is None:
        raise ApiError(404, 'unknown_resource', f'{kind} has no resource with this ID', retryable=False)
    return {'schema_version': 1, 'as_of': now_iso(), 'kind': kind, 'id': resource_id, 'relations': relations,
            'snapshots': {name: SNAPSHOT_CACHE.describe(value) for name, value in snapshots.items()},
            'target_names': target_names()}


@app.get('/api/v1/configuration/history', response_model=ConfigurationHistoryDTO)
def configuration_history(request: Request, session=Depends(require_session)):
    check_permission(session, 'viewer')
    return {'schema_version': 1, 'as_of': now_iso(), 'next_cursor': None,
            'items': [], 'reason': 'configuration history ledger is P2c'}


@app.post('/api/v1/jobs', response_model=JobAcceptedDTO, status_code=202)
def accept_job(request: Request, body: JobRequestDTO, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'operator')
    require_csrf(request, session)
    accepted = ledger.accept(body, session['actor'], session['permission'],
                             timeout_s=body.timeout_s, require_worker=True)
    response = JSONResponse(JobAcceptedDTO(**accepted).model_dump(), status_code=202)
    response.headers['Location'] = accepted['location']
    return response


@app.get('/api/v1/jobs', response_model=JobListDTO)
def jobs(request: Request, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None,
         order: Literal['asc', 'desc'] = 'asc', ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    report = ledger.list(cursor, limit, newest_first=order == 'desc')
    return JobListDTO(**report)


@app.get('/api/v1/jobs/{job_id}', response_model=JobDTO)
def job(request: Request, job_id: str, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    row = ledger.get(job_id)
    if row is None:
        raise ApiError(404, 'unknown_job', 'job is not in the ledger', retryable=False)
    return JobDTO(**row)


@app.post('/api/v1/jobs/{job_id}/cancel')
def cancel_job(request: Request, job_id: str, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'operator')
    require_csrf(request, session)
    report = ledger.cancel(job_id, session['permission'])
    return {'schema_version': 1, 'as_of': now_iso(), **report}


@app.post('/api/v1/jobs/{job_id}/retry')
def retry_job(request: Request, job_id: str, session=Depends(require_session), ledger=Depends(operation_ledger)):
    check_permission(session, 'operator')
    require_csrf(request, session)
    report = ledger.retry(job_id, session['permission'], require_worker=True)
    return {'schema_version': 1, 'as_of': now_iso(), **report}


@app.get('/api/v1/jobs/{job_id}/logs', response_model=LogChunkDTO)
def job_logs(request: Request, job_id: str, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None, ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    report = ledger.read_logs(job_id, cursor, limit)
    return LogChunkDTO(**report)


@app.get('/api/v1/jobs/{job_id}/events', response_model=EventsDTO)
def job_events(request: Request, job_id: str, session=Depends(require_session), limit: int = 50, cursor: Optional[str] = None, ledger=Depends(operation_ledger)):
    check_permission(session, 'viewer')
    report = ledger.read_events(job_id, cursor, limit)
    return EventsDTO(**report)


def operator_intent(request: Request, session=Depends(require_session)):
    check_permission(session, 'operator')
    require_csrf(request, session)
    return session


def admin_intent(request: Request, session=Depends(require_session)):
    check_permission(session, 'admin')
    require_csrf(request, session)
    return session


def execution_view(session, action=None):
    settings = execution_settings(ROOT)
    if not settings['enabled']:
        raise ApiError(404, 'execution_disabled', 'Dashboard execution is disabled')
    enabled = intent_access(settings, session)
    if action is not None and not enabled[action]:
        raise ApiError(403, 'execution_permission', 'This intent is disabled for the current operator')
    return enabled


def _timestamp(timestamp):
    return datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).isoformat()


def _run_summary(run):
    return RunSummaryDTO(run_id=run.run_id, repo_id=run.spec.repo_id, profile=run.spec.profile,
                         base_commit=run.spec.base_commit, mode=run.spec.mode, state=run.state,
                         revision=run.revision, deadline_at=_timestamp(run.deadline_at))


def _run_view(run, access):
    return RunViewDTO(as_of=now_iso(), run=_run_summary(run),
                      can_cancel=access['run-intents'] and run.state in ('queued', 'active', 'needs_attention'))


def _cursor(kind, cursor):
    try:
        return decode_cursor(kind, cursor) if cursor is not None else ''
    except ValueError:
        raise ApiError(410, 'cursor_expired', 'Reload the first page or run snapshot') from None


def _limit(limit):
    if not 1 <= limit <= 100:
        raise ApiError(422, 'invalid_limit', 'Choose a limit between 1 and 100')


def _execution(session):
    return ExecutionService(ROOT, actor=execution_actor(session))


def _profile_directory():
    root = Path(ROOT).resolve()
    directory = root / 'agents/execution-profiles'
    return directory if directory.resolve() == directory else None


def _approved_profile(profile):
    directory = _profile_directory()
    if directory is None or not repo_policy.name(profile):
        raise ApiError(404, 'unknown_profile', 'No approved execution profile has this ID')
    path = directory / f'{profile}.json'
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                raise ValueError('invalid profile file')
            data = source.read(65537)
        if len(data) > 65536:
            raise ValueError('oversized profile file')
    except (OSError, ValueError):
        raise ApiError(404, 'unknown_profile', 'No approved execution profile has this ID') from None
    return data


def _profile_ids():
    directory = _profile_directory()
    if directory is None or not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob('*.json')
                  if repo_policy.name(path.stem) and path.is_file() and not path.is_symlink())[:100]


@app.get('/api/v1/runs', response_model=RunPageDTO)
def execution_runs(limit: int = 50, cursor: str | None = None, session=Depends(require_session)):
    access = execution_view(session)
    _limit(limit)
    service = _execution(session)
    kind = 'runs:' + execution_actor(session)
    after = _cursor(kind, cursor)
    try:
        if after:
            request_key(after)
        runs = service.visible_runs(after=after, limit=limit + 1)
    except ValueError:
        if after:
            raise ApiError(410, 'cursor_expired', 'Reload the run list') from None
        raise ApiError(503, 'execution_state', 'Run state is unavailable') from None
    return RunPageDTO(as_of=now_iso(), runs=[_run_summary(run) for run in runs[:limit]],
                      next_cursor=encode_cursor(kind, runs[limit - 1].run_id) if len(runs) > limit else None,
                      repositories=list(service.readable_repositories()), profiles=_profile_ids(),
                      can_submit=access['run-intents'] and service.site_execution_enabled())


@app.get('/api/v1/runs/{run_id}', response_model=RunViewDTO)
def execution_run(run_id: str, session=Depends(require_session)):
    access = execution_view(session)
    try:
        return _run_view(_execution(session).visible_run(run_id), access)
    except ValueError:
        raise ApiError(404, 'unknown_run', 'Run is not available to this operator') from None


@app.get('/api/v1/runs/{run_id}/events', response_model=RunEventsDTO)
def execution_events(run_id: str, limit: int = 50, cursor: str | None = None,
                     session=Depends(require_session)):
    execution_view(session)
    _limit(limit)
    kind = 'run-events:' + run_id + ':' + execution_actor(session)
    after, anchor = 0, None
    value = _cursor(kind, cursor)
    try:
        if value:
            sequence, anchor = value.split(':', 1)
            after = int(sequence)
            hash_id(anchor)
            if not 1 <= after <= 2**63 - 1:
                raise ValueError('invalid sequence')
    except ValueError:
        raise ApiError(410, 'cursor_expired', 'Reload the run snapshot before resuming events') from None
    try:
        items = _execution(session).visible_events(run_id, after=after, anchor=anchor, limit=limit + 1).items
    except Conflict:
        raise ApiError(410, 'cursor_expired', 'Reload the run snapshot before resuming events') from None
    except ValueError:
        raise ApiError(404, 'unknown_run', 'Run is not available to this operator') from None
    events = []
    for event in items[:limit]:
        reference = event.artifact_ref
        events.append(RunEventDTO(seq=event.seq, ts=event.ts, kind=event.kind, task_id=event.task_id,
                                 attempt_id=event.attempt_id, state_from=event.state_from, state_to=event.state_to,
                                 reason_code=event.reason_code, artifact_ref=reference if reference and
                                 re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', reference) else None))
    continuation = cursor
    if events:
        last = items[len(events) - 1]
        continuation = encode_cursor(kind, f'{last.seq}:{digest(asdict(last))}')
    return RunEventsDTO(as_of=now_iso(), next_cursor=continuation, has_more=len(items) > limit, events=events)


@app.post('/api/v1/runs', response_model=RunViewDTO, status_code=202)
def execution_submit(body: SubmitRunDTO, session=Depends(operator_intent)):
    access = execution_view(session, 'run-intents')
    service = _execution(session)
    if body.repo_id not in service.readable_repositories():
        raise ApiError(403, 'repository_permission', 'Repository is not available to this operator')
    try:
        run = service.accept_submit(repo=body.repo_id, profile=_approved_profile(body.profile),
                                    goal_text=body.goal, request_id=body.request_id, deadline=body.deadline_s)
    except Conflict:
        raise ApiError(409, 'run_conflict', 'Request ID already belongs to a different run intent') from None
    except (OSError, ValueError):
        raise ApiError(422, 'invalid_run_intent', 'Run profile, policy or parameters did not pass validation') from None
    return _run_view(run, access)


@app.post('/api/v1/runs/{run_id}/cancel', response_model=RunViewDTO, status_code=202)
def execution_cancel(run_id: str, body: CancelRunDTO, session=Depends(operator_intent)):
    access = execution_view(session, 'run-intents')
    service = _execution(session)
    try:
        run = service.accept_cancel(run_id, body.expected_revision, body.request_id, require_repository=True)
    except Conflict as error:
        code = 'integration_committed' if str(error) == 'integration_committed' else 'run_conflict'
        raise ApiError(409, code, 'The run state changed. Refresh the run before retrying') from None
    except ValueError:
        raise ApiError(404, 'unknown_run', 'Run is not available to this operator') from None
    return _run_view(run, access)


def _plan_preview(record, access):
    spec = record['plan']
    expires = (record.get('approval') or {}).get('expires_at')
    return PlanPreviewDTO(digest=record['digest'], revision=record['revision'], kind=spec.get('scope', 'fixture'),
                          state=record['state'], previous=spec.get('previous'), target=spec.get('target'),
                          endpoint=spec.get('endpoint'), approval_expires_at=_timestamp(expires) if expires else None,
                          parameters={key: spec[key] for key in ('ttl_s', 'max_concurrency', 'memory_floor_bytes',
                                      'profile_digest', 'permit_digest', 'evidence_digest', 'old_render', 'new_render',
                                      'phase', 'node', 'backend', 'profile', 'draft_digest', 'candidate_revision',
                                      'candidate_pin', 'rollback_pin',
                                      'claim_floor_bytes', 'disk_floor_bytes', 'suite', 'cohort')
                                      if spec.get(key) is not None},
                          steps=record['steps'], can_approve=access['approve-plan'] and record['state'] == 'planned',
                          can_request_apply=spec.get('scope') != 'lifecycle-update' and access['request-apply'] and
                          record['state'] == 'approved' and
                          expires is not None and expires > datetime.datetime.now(datetime.timezone.utc).timestamp())


@app.get('/api/v1/plans', response_model=PlanPageDTO)
def execution_plans(limit: int = 50, cursor: str | None = None, session=Depends(require_session)):
    access = execution_view(session)
    _limit(limit)
    after = _cursor('execution-plans', cursor)
    try:
        if after:
            hash_id(after)
        records = PlanStore(ROOT).list_previews(after=after, limit=limit + 1)
    except ValueError:
        if after:
            raise ApiError(410, 'cursor_expired', 'Reload the plan list') from None
        raise ApiError(503, 'plan_state', 'Plan state is unavailable') from None
    return PlanPageDTO(as_of=now_iso(), plans=[_plan_preview(row, access) for row in records[:limit]],
                       next_cursor=encode_cursor('execution-plans', records[limit - 1]['digest'])
                       if len(records) > limit else None)


def _saved_plan(digest, ledger):
    try:
        hash_id(digest)
    except ValueError:
        raise ApiError(404, 'unknown_plan', 'No operation plan has this digest') from None
    record = ledger.read_preview(digest)
    if record is None:
        raise ApiError(404, 'unknown_plan', 'No operation plan has this digest')
    return record


@app.get('/api/v1/plans/{digest}', response_model=PlanPreviewDTO)
def execution_plan(digest: str, session=Depends(require_session)):
    access = execution_view(session)
    return _plan_preview(_saved_plan(digest, PlanStore(ROOT)), access)


@app.post('/api/v1/plans/{digest}/approve', response_model=PlanPreviewDTO, status_code=202)
def execution_approve(digest: str, body: ApprovePlanDTO, session=Depends(operator_intent)):
    access = execution_view(session, 'approve-plan')
    if digest != body.digest:
        raise ApiError(409, 'plan_conflict', 'Approve the exact digest shown in the preview')
    ledger = PlanStore(ROOT)
    _saved_plan(digest, ledger)
    try:
        ledger.approve(digest, actor=execution_actor(session), expires_at=body.expires_at,
                       expected_revision=body.expected_revision)
    except ValueError:
        raise ApiError(409, 'plan_conflict', 'The approval or preview changed. Reload the plan') from None
    return _plan_preview(_saved_plan(digest, ledger), access)


@app.post('/api/v1/plans/{digest}/apply-intent', response_model=ApplyRequestDTO, status_code=202)
def execution_apply_request(digest: str, body: RequestApplyDTO, session=Depends(admin_intent)):
    execution_view(session, 'request-apply')
    if digest != body.digest:
        raise ApiError(409, 'plan_conflict', 'Request the exact digest shown in the approved preview')
    ledger = PlanStore(ROOT)
    _saved_plan(digest, ledger)
    try:
        key = ledger.request_apply(digest, actor=execution_actor(session), expected_revision=body.expected_revision,
                                   request_id=body.request_id)
    except ValueError:
        raise ApiError(409, 'plan_conflict', 'The approval or preview changed. Reload the plan') from None
    return ApplyRequestDTO(digest=digest, request_id=key)


@app.get('/api/v1/capacity', response_model=CapacityViewDTO)
def execution_capacity(session=Depends(require_session)):
    import yaml
    from agentiac.serving.policy import Policy

    execution_view(session)
    path = Path(ROOT) / 'infra/serving.yml'
    try:
        with path.open('rb') as source:
            content = source.read(65537)
        if len(content) > 65536:
            raise ValueError('serving policy exceeds size limit')
        policy = Policy.parse(yaml.safe_load(content))
    except (OSError, ValueError, yaml.YAMLError):
        return CapacityViewDTO(as_of=now_iso(), state='unavailable')
    keys = ('slots', 'kv', 'prefill')
    def limits(item):
        return {key: getattr(item, key) for key in keys}
    return CapacityViewDTO(as_of=now_iso(), state='declared',
        pools=[{'id': key, **limits(item)} for key, item in sorted(policy.pools.items())],
        endpoints=[{'id': key, 'pool': item.pool, **limits(item)} for key, item in sorted(policy.endpoints.items())],
        principal_slots=policy.principal_slots, run_slots=policy.run_slots, session_slots=policy.session_slots,
        queue_items=policy.queue_items, queue_bytes=policy.queue_bytes)


@app.get('/api/v1/session', response_model=SessionDTO)
def read_session(request: Request, session=Depends(require_session)):
    return SessionDTO(**session)


@app.post('/api/v1/session', response_model=SessionDTO)
def issue_session(request: Request, body: SessionLoginDTO):
    if not origin_allowed(request):
        raise ApiError(403, 'origin_not_allowed', 'only localhost origin is allowed', retryable=False)
    ip = request.client.host if request.client else '127.0.0.1'
    session = session_store().login(body.password, ip=ip)
    response = JSONResponse(SessionDTO(**session).model_dump())
    response.set_cookie('management_session', session['session_id'], httponly=True,
                       samesite='strict', path='/api/v1', secure=request.url.scheme == 'https',
                       max_age=30 * 60)
    return response


@app.delete('/api/v1/session')
def clear_session(request: Request, session=Depends(require_session)):
    require_csrf(request, session)
    session_store().delete(session['session_id'])
    response = JSONResponse({'schema_version': 1, 'as_of': now_iso(), 'deleted': True})
    response.delete_cookie('management_session', path='/api/v1')
    return response

DASHBOARD_DIST = SOURCE_ROOT / 'dashboard/dist'
if DASHBOARD_DIST.is_dir():
    app.mount('/dashboard', StaticFiles(directory=DASHBOARD_DIST, html=True), name='dashboard')
