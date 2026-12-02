"""Local serial workflow configuration, artifacts and CLI-facing operations."""
from dataclasses import asdict
import pwd
import selectors
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import time

from agentiac import adapters, agent_relay, agent_sandbox, declared, repo_policy, secrets
from .contracts import RunSpecV1, TaskSpecV1, digest, hash_id, request_key, text_id
from .coordinator import Coordinator, ROLES, StageResult
from .runtime import DockerBackend, LaunchSpec, NativeRuntime, PiPayload
from .store import ExecutionStore


RESULT = '.agentiac-result.json'


def _read(path, limit=65536):
    with Path(path).open('rb') as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError('workflow input exceeds its size limit')
    return data


def _save(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def _archive(data, destination=None):
    """Validate candidate paths and hash regular files, materializing into a private directory."""
    import io

    result = {}
    amount = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
        seen = set()
        for entry in archive:
            path = PurePosixPath(entry.name)
            if (path.is_absolute() or not path.parts or '..' in path.parts or '.git' in path.parts
                    or '\\' in entry.name or str(path) != entry.name.rstrip('/') or path in seen
                    or not (entry.isfile() or entry.isdir()) or len(seen) >= 20000):
                raise ValueError('archive contains an unsupported path')
            seen.add(path)
            if entry.isdir():
                continue
            amount += entry.size
            if amount > agent_sandbox.WORK_BYTES:
                raise ValueError('archive exceeds its unpacked size limit')
            with archive.extractfile(entry) as stream:
                body = stream.read()
            mode = 0o755 if entry.mode & 0o111 else 0o644
            result[path.as_posix()] = (hashlib.sha256(body).hexdigest(), mode)
            if destination is not None:
                target = destination / path
                target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                target.write_bytes(body)
                target.chmod(mode)
    return result


def _profile(data):
    profile = json.loads(data)
    if not isinstance(profile, dict) or set(profile) != {'id', 'alias', 'image', 'pin', 'model', 'scope', 'verify'}:
        raise ValueError('expected a serial workflow profile')
    text_id(profile['id'])
    hash_id(profile['pin'])
    if (not isinstance(profile['alias'], str) or not agent_sandbox.ALIAS.fullmatch(profile['alias'])
            or not isinstance(profile['image'], str) or not agent_sandbox.IMAGE.fullmatch(profile['image'])
            or not isinstance(profile['model'], dict) or profile['model'].get('id') != profile['alias']):
        raise ValueError('workflow requires a fixed local alias, model and pinned image')
    if not isinstance(profile['scope'], list) or not profile['scope'] or RESULT in profile['scope']:
        raise ValueError('workflow requires explicit write scope')
    TaskSpecV1('executor', (), 'executor', (), (), 'serial', tuple(profile['scope']), 1)
    verify = profile['verify']
    if (not isinstance(verify, list) or not verify or len(verify) > 32 or
            any(not isinstance(arg, str) or not arg or len(arg) > 512 or '\0' in arg for arg in verify)):
        raise ValueError('workflow requires an offline verifier argument list')
    return profile


class ExecutionService:
    def __init__(self, site, *, state=None, actor=None):
        self.site = Path(site)
        self.root = Path(state) if state else self.site / 'artifacts/execution'
        self.actor = actor if actor is not None else pwd.getpwuid(os.getuid()).pw_name
        self.store = ExecutionStore(self.root / 'execution.sqlite')
        self.backend = DockerBackend(self.root / 'native', site=self.site)
        self.runtime = NativeRuntime(self.root / 'launches', self.backend, enabled=True)

    def _prepare_state(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if self.root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('workflow state requires a private directory')

    def site_execution_enabled(self):
        policy = repo_policy.read(self.site)
        return not repo_policy.problems(policy) and policy['enabled'] is True

    def _policy(self, repo):
        policy = repo_policy.read(self.site)
        problems = repo_policy.problems(policy)
        if problems or policy['enabled'] is not True:
            raise ValueError(problems[0] if problems else 'managed execution is disabled')
        for entry in policy['repos']:
            if entry['id'] == repo and self.actor in entry['allowed_principals']:
                if entry['tool_profile'] == 'workspace_write':
                    return entry, digest(entry)
        raise ValueError('repository is not approved for this actor and workflow')

    def _owned_run(self, run_id):
        request_key(run_id)
        run = self.store.get(run_id)
        if run is None or run.actor_id != self.actor:
            raise ValueError('run is unavailable')
        return run

    def submit(self, *, repo, profile, goal, request_id, deadline):
        entry, policy = self._policy(repo)
        request_key(request_id)
        checkout = repo_policy.registered_checkout(entry)
        base = repo_policy.git(checkout.top, 'rev-parse', 'HEAD^{commit}').strip()
        approved = _profile(_read(profile))
        if not agent_sandbox._local_alias(declared.load(self.site), approved['alias']):
            raise ValueError('workflow alias is not declared local')
        goal_text = _read(goal, 16384).decode()
        if not goal_text.strip():
            raise ValueError('workflow goal is empty')
        goal_ref = digest(goal_text)
        configuration = {'profile': approved, 'goal': goal_text, 'checkout': checkout.binding}
        profile_digest = digest(configuration)
        spec = RunSpecV1(repo, base, approved['id'], goal_ref, 'workspace_write', deadline)
        self._prepare_state()
        _save(self.root / 'config' / profile_digest, json.dumps(configuration).encode())
        run = self.store.submit(spec, actor=self.actor, request_id=request_id, profile_digest=profile_digest,
                                policy_rev=policy)
        return self.execute(run.run_id)

    def show(self, run_id):
        return self._owned_run(run_id)

    def events(self, run_id, after):
        return self.store.events(self._owned_run(run_id).run_id, after=after)

    def cancel(self, run_id, revision, request_id):
        self._owned_run(run_id)
        run = self.store.cancel(run_id, revision, actor=self.actor, request_id=request_id)
        return self.execute(run_id) if run.state == 'cancelling' else run

    def execute(self, run_id, *, resume=False):
        run = self._owned_run(run_id)
        if run.state in ('succeeded', 'failed', 'cancelled'):
            return run
        entry, policy = self._policy(run.spec.repo_id)
        config = json.loads(_read(self.root / 'config' / run.profile_digest, 131072))
        checkout = repo_policy.registered_checkout(entry)
        if (digest(config) != run.profile_digest or policy != run.policy_rev or
                config['checkout'] != checkout.binding):
            raise ValueError('workflow configuration or repository policy changed')
        self._prepare_state()
        driver = LocalStages(self, run, config, checkout.top)
        coordinator = Coordinator(self.store, self.root / 'coordinator.lock', driver.run_stage, driver.reconcile,
                                  runtime_pin=config['profile']['pin'], scope=config['profile']['scope'])
        return coordinator.run(run_id, resume=resume)

    def serve(self):
        if not self.site_execution_enabled():
            raise ValueError('managed execution is disabled')
        while self.site_execution_enabled():
            for run_id in self.store.pending():
                if self.store.get(run_id).actor_id != self.actor:
                    continue
                try:
                    self.execute(run_id)
                except (OSError, ValueError):
                    continue
            time.sleep(1)


class LocalStages:
    def __init__(self, service, run, config, repo):
        self.service = service
        self.run = run
        self.profile = config['profile']
        self.goal = config['goal']
        self.repo = repo

    def _base(self):
        # Archive the approved commit, never the mutable user worktree.
        command = ['git', '-C', str(self.repo), 'archive', '--format=tar', self.run.spec.base_commit]
        budget = agent_sandbox.WORK_BYTES
        end = time.monotonic() + 30
        data = bytearray()
        env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env) as process:
            try:
                with selectors.DefaultSelector() as readable:
                    readable.register(process.stdout, selectors.EVENT_READ)
                    while len(data) <= budget:
                        remaining = end - time.monotonic()
                        if remaining <= 0 or not readable.select(remaining):
                            raise ValueError('approved snapshot timed out')
                        chunk = os.read(process.stdout.fileno(), min(65536, budget + 1 - len(data)))
                        if not chunk:
                            break
                        data.extend(chunk)
                if len(data) > budget:
                    raise ValueError('approved snapshot exceeds the size limit')
                if process.wait(timeout=max(0.001, end - time.monotonic())) != 0:
                    raise ValueError('approved commit cannot be archived')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        return bytes(data)

    def _file(self, key):
        return self.service.root / 'stage' / key

    def _record(self, key, result):
        _save(self._file(key), json.dumps(asdict(result)).encode())
        return result

    def _cancelling(self):
        return self.service.store.get(self.run.run_id).state == 'cancelling'

    def _artifact(self, checksum):
        return self.service.root / 'candidate' / hash_id(checksum)

    def _candidate(self, checksum):
        data = _read(self._artifact(checksum), agent_sandbox.WORK_BYTES)
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError('candidate artifact changed')
        return data

    def _evaluate(self, role, receipt, candidate):
        if receipt.result.exit_code != 0:
            return StageResult(False)
        archive = _read(self.service.backend.candidate(receipt), agent_sandbox.WORK_BYTES)
        if role == 'executor':
            before = _archive(self._base())
            after = _archive(archive)
            changed = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
            if not changed or any(not any(path == scope or path.startswith(scope + '/')
                                         for scope in self.profile['scope']) for path in changed):
                return StageResult(False)
            checksum = hashlib.sha256(archive).hexdigest()
            _save(self._artifact(checksum), archive)
            return StageResult(True, checksum)
        with tempfile.TemporaryDirectory(dir=self.service.root) as folder:
            path = Path(folder)
            after = _archive(archive, path)
            proposal = json.loads(_read(path / RESULT, 16384))
            del after[RESULT]
        if role == 'planner':
            if (not isinstance(proposal, dict) or set(proposal) != {'steps'} or
                    not isinstance(proposal['steps'], list) or not 1 <= len(proposal['steps']) <= 12 or
                    not all(isinstance(item, str) and 0 < len(item) <= 512 for item in proposal['steps']) or
                    after != _archive(self._base())):
                return StageResult(False)
            content = json.dumps(proposal).encode()
            checksum = hashlib.sha256(content).hexdigest()
            _save(self._artifact(checksum), content)
            return StageResult(True, checksum)
        if (proposal != {'accepted': True, 'candidate': candidate} or
                after != _archive(self._candidate(candidate))):
            return StageResult(False)
        return StageResult(True, candidate)

    def _native_result(self, role, receipt, candidate, key):
        if receipt is None or receipt.result is None:
            return StageResult(None)
        try:
            result = self._evaluate(role, receipt, candidate)
        except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.SubprocessError):
            result = StageResult(False)
        return self._record(key, result)

    def reconcile(self, key):
        path = self._file(key)
        if path.is_file():
            return StageResult(**json.loads(_read(path)))
        for role in ROLES:
            prior = self.service.store.latest_attempt(self.run.run_id, self.service.store.graph_revision(self.run.run_id), role)
            if prior and prior[0].start_key == key:
                break
        else:
            return None
        if role == 'verifier':
            return None
        receipt = self._watch(key, self.service.runtime.inspect(key), self.run.deadline_at)
        if self._cancelling() and receipt is not None and receipt.proof:
            return StageResult(False)
        candidate = self.service.store.task_artifact(self.run.run_id, 'executor') if role == 'reviewer' else None
        return self._native_result(role, receipt, candidate, key)

    def run_stage(self, role, attempt, candidate, deadline):
        try:
            return self._run_stage(role, attempt.start_key, candidate, deadline)
        except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.SubprocessError):
            return StageResult(None)

    def _run_stage(self, role, key, candidate, deadline):
        settings = self.profile
        with tempfile.TemporaryDirectory(dir=self.service.root) as folder:
            root = Path(folder)
            work = root / 'workspace'
            work.mkdir(mode=0o755)
            work.chmod(0o755)
            _archive(self._candidate(candidate) if candidate else self._base(), work)
            if role == 'verifier':
                for directory in work.rglob('*'):
                    if directory.is_dir():
                        directory.chmod(0o755)
                return self._verify(key, work, candidate, deadline)
            goal = self.goal
            if self.service.store.graph_revision(self.run.run_id) == 2:
                goal += ' A prior candidate was rejected in review. Produce a different candidate and verify it.'
            if role == 'planner':
                instruction = f'Plan this goal: {goal}. Leave files unchanged except {RESULT}. Write it as JSON with one key steps containing a list of short strings.'
            elif role == 'executor':
                plan = self.service.store.task_artifact(self.run.run_id, 'planner')
                proposal = _read(self._artifact(plan), 16384).decode()
                instruction = f'Complete this goal: {goal}. Follow this proposal: {proposal}. Modify only these paths: {settings["scope"]}.'
            else:
                instruction = f'Review the frozen candidate {candidate} against this goal: {goal}. Leave files unchanged except {RESULT}. Write JSON with keys accepted (boolean) and candidate (copy the digest).'
            limit = min(3590, int(deadline - time.time()))
            if limit < 1:
                return self._record(key, StageResult(False))
            request = adapters.RunRequest(key, {'alias': settings['alias'], 'model': settings['model'],
                'image': settings['image'], 'timeout_s': limit}, {'issue': instruction}, root, '')
            credential = secrets.read_key(self.service.site / 'secrets/gateway.env')
            spec = LaunchSpec('pi', settings['pin'], self.run.policy_rev, self.run.spec.repo_id,
                              self.run.profile_digest, PiPayload(request, agent_relay.Profile(1024), credential, True))
            receipt = self._watch(key, self.service.runtime.start(spec, key), deadline)
            return self._native_result(role, receipt, candidate, key)

    def _watch(self, key, receipt, deadline):
        uncertain_until = time.monotonic() + 1
        while receipt is not None and (receipt.state in ('created', 'live') or
                                      receipt.state == 'unknown' and time.monotonic() < uncertain_until):
            if self._cancelling() or time.time() >= deadline:
                return self.service.runtime.stop(receipt, time.monotonic() + 8)
            time.sleep(0.2)
            receipt = self.service.runtime.inspect(key)
        return receipt

    def _verify(self, key, work, candidate, deadline):
        remaining = deadline - time.time()
        if remaining <= 0:
            return self._record(key, StageResult(False))
        # The verifier gets a read-only copy of the same digest and no network or credentials.
        (work.parent / 'docker').mkdir(mode=0o700)
        agent_sandbox._verify_image(work.parent, self.profile['image'])
        name = 'agentiac-verify-' + key
        command = [*agent_sandbox.DOCKER, 'run', '--rm', '--pull=never', '--name', name,
                   '--network=none', '--ipc=none', '--cgroupns=private', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                   '--log-driver=none', '--user', '65532:65532', '--pids-limit=128', '--memory=2048m',
                   '--cpus=2', '--tmpfs', '/tmp:rw,nosuid,nodev,size=128m,mode=1777',
                   *agent_sandbox._bind(work, '/work'), '-w', '/work', '--entrypoint', '/usr/bin/timeout',
                   self.profile['image'], '--kill-after=2s', f'{remaining:.3f}s', *self.profile['verify']]
        with subprocess.Popen(command, env={'PATH': '/usr/bin:/bin'}, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
            while process.poll() is None and not self._cancelling() and time.time() < deadline:
                time.sleep(0.2)
            if process.poll() is None:
                process.kill()
                process.wait()
                try:
                    self.service.backend._docker('container', 'rm', '-f', name)
                except (OSError, TimeoutError):
                    return StageResult(None)
                return self._record(key, StageResult(False))
            if process.returncode == 125 or process.returncode < 0:
                return StageResult(None)
            passed = process.returncode == 0
            return self._record(key, StageResult(passed, candidate if passed else None))
