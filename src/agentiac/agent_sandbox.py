"""Build and run opt-in, networkless managed adapter invocations."""
import asyncio
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

DOCKER = ('/usr/bin/docker', '--host', 'unix:///var/run/docker.sock')
IMAGE = re.compile(r'sha256:[a-f0-9]{64}')
ALIAS = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
PORT = 18443
BASE_URL = f'http://127.0.0.1:{PORT}'
SOCKET = '/run/agentiac-relay.sock'
UID = 65532
WORK_BYTES = 128 * 1024 * 1024
ENVIRON = {
    'HOME', 'PI_CODING_AGENT_DIR', 'PI_OFFLINE', 'CLAUDE_CONFIG_DIR', 'ANTHROPIC_BASE_URL',
    'ANTHROPIC_MODEL', 'ANTHROPIC_DEFAULT_HAIKU_MODEL', 'ANTHROPIC_DEFAULT_SONNET_MODEL',
    'ANTHROPIC_DEFAULT_OPUS_MODEL', 'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC', 'DISABLE_AUTOUPDATER',
    'DISABLE_ERROR_REPORTING', 'DISABLE_TELEMETRY', 'CLAUDE_CODE_MAX_OUTPUT_TOKENS',
    'MAX_THINKING_TOKENS', 'PYTHONDONTWRITEBYTECODE', 'PYTHONPATH', 'CODEX_HOME',
}
RUNTIME_MOUNTS = {'pi': {'/opt/node', '/app'}, 'claude-code': {'/opt/claude'}, 'codex': {'/opt/codex'}}


class SandboxError(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    memory_mib: int = 2048
    cpus: int = 2
    pids: int = 128
    output_bytes: int = 8 * 1024 * 1024

    def __post_init__(self):
        for field, maximum in (('memory_mib', 8192), ('cpus', 8), ('pids', 512),
                               ('output_bytes', 32 * 1024 * 1024)):
            value = getattr(self, field)
            if type(value) is not int or not 0 < value <= maximum:
                raise ValueError(f'{field} must be between 1 and {maximum}')


def _bind(source, destination):
    path = Path(source).resolve(strict=True)
    if any(character in str(path) for character in (',', '\n', '\r')):
        raise SandboxError('unsupported bind mount path')
    recursive = ',bind-recursive=disabled' if path.is_dir() else ''
    return ['--mount', f'type=bind,src={path},dst={destination},readonly{recursive}']


def container_command(legacy, adapter_id, name, layout, image, timeout_s, limits, credential_env, *, launch_id=None):
    """Use adapter arguments and a fixed Docker contract for all managed launches."""
    from agentiac.adapters import _agent_argv

    entry = legacy.argv.index('--entrypoint')
    executable = legacy.argv[entry + 1]
    env = []
    seen = set()
    for item in legacy.container_env():
        key, separator, value = item.partition('=')
        if key in seen or (key != credential_env and (not separator or key not in ENVIRON)):
            raise SandboxError('adapter requested an environment variable outside the managed allowlist')
        if key == credential_env and separator:
            raise SandboxError('adapter embedded a credential value')
        env += ['-e', item]
        seen.add(key)
    if credential_env not in seen:
        raise SandboxError('adapter omitted the managed credential reference')
    if 'PYTHONDONTWRITEBYTECODE' not in seen:
        env += ['-e', 'PYTHONDONTWRITEBYTECODE=1']

    runtime = []
    destinations = set()
    for mount in legacy.mounts():
        source, destination, mode = mount.rsplit(':', 2)
        if destination in RUNTIME_MOUNTS[adapter_id] and mode == 'ro' and destination not in destinations:
            runtime += _bind(source, destination)
            destinations.add(destination)
        elif destination not in ('/work', '/state') or mode != 'rw':
            raise SandboxError('adapter requested an unexpected mount')
    if destinations != RUNTIME_MOUNTS[adapter_id]:
        raise SandboxError('adapter omitted a pinned runtime mount')

    read_only = (layout / 'inputs/native-read-only').is_file()
    writable = (('/state', '32m', 'noexec'), ('/tmp', '128m', 'exec'))
    if not read_only:
        writable = (('/work', '128m', 'exec'), *writable)
    private = [('--tmpfs', f'{path}:rw,{flags},nosuid,nodev,size={size},uid={UID},gid={UID},mode=0700')
               for path, size, flags in writable]
    lifecycle = ['run', '--rm', '--log-driver=none']
    if launch_id is not None:
        lifecycle = ['create', '--label', 'io.agentiac.launch=' + launch_id, '--log-driver=local',
                     '--log-opt=max-size=1m', '--log-opt=max-file=1', '--log-opt=compress=false']
    command = [*DOCKER, '--config', str(layout / 'docker'), *lifecycle, '--pull=never',
               '--name', name, '--network=none', '--ipc=none', '--cgroupns=private', '--read-only',
               '--label', 'io.agent-infra.owner=agent-infra', '--label', 'io.agentiac.managed=true',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--no-healthcheck',
               '--user', f'{UID}:{UID}', '--memory', f'{limits.memory_mib}m',
               '--memory-swap', f'{limits.memory_mib}m', '--cpus', str(limits.cpus),
               '--pids-limit', str(limits.pids)]
    command += [part for pair in private for part in pair]
    if read_only:
        command += _bind(layout / 'inputs/work', '/work')
    command += env + runtime
    command += _bind(layout / 'inputs', '/input')
    command += _bind(layout / 'relay.sock', SOCKET)
    if launch_id is not None:
        destination = (layout / 'session.jsonl').resolve(strict=True)
        if any(character in str(destination) for character in (',', '\n', '\r')):
            raise SandboxError('unsupported session output mount path')
        command += ['--mount', f'type=bind,src={destination},dst=/session-output.jsonl']
        if (layout / 'candidate.tar').exists():
            candidate_path = (layout / 'candidate.tar').resolve(strict=True)
            if any(character in str(candidate_path) for character in (',', '\n', '\r')):
                raise SandboxError('unsupported candidate output mount path')
            command += ['--mount', f'type=bind,src={candidate_path},dst=/candidate-output.tar']
    command += ['-w', '/work', '--entrypoint', '/usr/bin/python3', image,
                '-I', '-B', '/input/bootstrap.py', str(timeout_s), executable, *_agent_argv(legacy.argv, image)]
    return tuple(command)


def _docker_environment(layout):
    return {'PATH': '/usr/bin:/bin', 'HOME': str(layout / 'docker'), 'LANG': 'C.UTF-8'}


def _verify_image(layout, image):
    result = subprocess.run([*DOCKER, '--config', str(layout / 'docker'), 'image', 'inspect', image],
                            env=_docker_environment(layout), capture_output=True, text=True, timeout=10, check=True)
    record, = json.loads(result.stdout)
    config = record.get('Config', {})
    if (record['Id'] != image or config.get('Volumes')
            or any(item.partition('=')[0] not in ('PATH', 'LANG', 'LC_ALL') for item in config.get('Env') or [])):
        raise SandboxError('the pinned image declares unsupported mounts or environment')


def _snapshot(source, destination):
    """Stage regular files only, with no Git metadata, links or special files."""
    if source.is_symlink() or not source.is_dir():
        raise SandboxError('managed workspace must be a real snapshot directory')
    destination.mkdir(mode=0o755)
    remaining, entries = WORK_BYTES, 20000
    for dirname, directories, files, descriptor in os.fwalk(source, follow_symlinks=False):
        output = destination / Path(dirname).relative_to(source)
        directories[:] = [name for name in directories if name != '.git']
        for name in directories:
            if not stat.S_ISDIR(os.stat(name, dir_fd=descriptor, follow_symlinks=False).st_mode):
                raise SandboxError('snapshot contains a linked directory')
            (output / name).mkdir(mode=0o755)
        for name in files:
            if name == '.git':
                continue
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > remaining:
                    raise SandboxError('snapshot contains an unsupported file or exceeds its size limit')
                with (output / name).open('wb') as copy:
                    for data in iter(lambda: stream.read(65536), b''):
                        remaining -= len(data)
                        if remaining < 0:
                            raise SandboxError('snapshot exceeds its size limit')
                        copy.write(data)
                (output / name).chmod(0o755 if info.st_mode & 0o111 else 0o644)
        entries -= len(directories) + len(files)
        if entries < 0:
            raise SandboxError('snapshot contains too many entries')
    for directory in (destination, *[path for path in destination.rglob('*') if path.is_dir()]):
        directory.chmod(0o755)


def _bounded_run(invocation, layout, session, output_limit):
    """Collect separate bounded output streams and tear down on any exit."""
    env = {**_docker_environment(layout), **invocation.env}
    process = subprocess.Popen(invocation.argv, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + invocation.timeout_s + 5
    output = {'stdout': bytearray(), 'stderr': bytearray()}
    total = 0
    clean = False
    try:
        with selectors.DefaultSelector() as streams:
            for name in output:
                streams.register(getattr(process, name), selectors.EVENT_READ, name)
            while streams.get_map():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SandboxError('managed sandbox timed out')
                for event, _ in streams.select(left):
                    chunk = os.read(event.fd, 16384)
                    if not chunk:
                        streams.unregister(event.fileobj)
                        continue
                    total += len(chunk)
                    if total > output_limit:
                        raise SandboxError('managed sandbox exceeded its output budget')
                    output[event.data].extend(chunk)
        code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
        clean = code == 0
        return subprocess.CompletedProcess(tuple(), code, **{key: value.decode(errors='replace')
                                                               for key, value in output.items()})
    finally:
        session.revoke()
        if process.poll() is None:
            process.kill()
            process.wait()
        if not clean:
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run([*DOCKER, '--config', str(layout / 'docker'), 'rm', '-f', invocation.name],
                               env=_docker_environment(layout), stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10, check=False)
        process.stdout.close()
        process.stderr.close()


def _local_alias(graph, alias):
    from agentiac import route_aliases
    from agentiac.agent_relay import origin

    local = set()
    for row in graph.gateway_config['model_list']:
        config = row['litellm_params']
        base = config.get('api_base', '')
        if config['model'].startswith('openai/') and base.endswith('/v1'):
            try:
                origin(base.removesuffix('/v1'))
            except ValueError:
                continue
            local.add(row['model_name'])
    if alias in local:
        return True
    route = graph.route
    # The mutable default can resolve to any route target. Require each declared target to be local.
    targets = route['targets']
    if alias == route['alias']:
        return bool(targets) and all(spec['source_alias'] in local for spec in targets.values())
    selected = route_aliases.api_targets(route, route['default']).get(alias)
    return selected in targets and targets[selected]['source_alias'] in local


def run_managed(adapter_id, request, *, enabled, profile, gateway_key, limits=Limits(), root=None):
    with prepare_managed(adapter_id, request, enabled=enabled, profile=profile, gateway_key=gateway_key,
                         limits=limits, root=root) as (invocation, layout, session):
        return _bounded_run(invocation, layout, session, limits.output_bytes)


@contextmanager
def prepare_managed(adapter_id, request, *, enabled, profile, gateway_key, limits=Limits(), root=None,
                    native_layout=None, launch_id=None, resume=None, capture=False, read_only=False):
    """Run a managed adapter using a private snapshot and a one-session relay.

    The caller is the controller. It supplies an immutable local image ID, a staged
    snapshot and the local gateway key. The workspace and session state are ephemeral.
    """
    from agentiac import adapters, agent_relay, declared, paths

    if enabled is not True:
        raise SandboxError('managed agent runtime is disabled')
    adapter = adapters.adapter(adapter_id)
    alias, image, timeout = (request.spec.get(key) for key in ('alias', 'image', 'timeout_s'))
    if (not isinstance(alias, str) or not ALIAS.fullmatch(alias)
            or not isinstance(image, str) or not IMAGE.fullmatch(image)
            or type(timeout) is not int or not 0 < timeout <= 3590):
        raise SandboxError('managed run requires an alias, pinned image ID and bounded timeout')
    if not isinstance(profile, agent_relay.Profile) or not isinstance(limits, Limits):
        raise SandboxError('managed run requires approved relay and sandbox limits')
    if read_only and (launch_id is None or capture or resume is not None):
        raise SandboxError('read-only workers require fresh native sessions')
    root = paths.root() if root is None else Path(root)
    graph = declared.load(root)
    if not _local_alias(graph, alias):
        raise SandboxError('alias is outside the declared local gateway')
    model = request.spec.get('model')
    window = model.get('contextWindow') if isinstance(model, dict) else None
    maximum = model.get('maxTokens', profile.max_output_tokens) if isinstance(model, dict) else None
    if (type(window) is not int or type(maximum) is not int or not 0 < maximum <= window
            or model.get('id') != alias):
        raise SandboxError('managed run requires declared model limits')
    profile = replace(profile, max_output_tokens=min(maximum, profile.max_output_tokens))
    identifier = uuid.uuid4().hex
    session = agent_relay.Session(identifier, alias, adapter.allowed_paths(root), timeout + 5, profile,
                                  declared.gateway_url(root=root), gateway_key)
    manager = (tempfile.TemporaryDirectory(prefix='agentiac-managed-') if native_layout is None
               else nullcontext(native_layout))
    with manager as temporary:
        layout = Path(temporary)
        (layout / 'docker').mkdir(mode=0o700)
        (layout / 'inputs').mkdir(mode=0o755)
        if capture:
            target = layout / 'candidate.tar'
            target.touch(mode=0o600, exist_ok=False)
            target.chmod(0o622)
        (layout / 'inputs').chmod(0o755)
        shutil.copyfile(__file__, layout / 'inputs/bootstrap.py')
        (layout / 'inputs/bootstrap.py').chmod(0o644)
        _verify_image(layout, image)
        _snapshot(Path(request.folder) / 'workspace', layout / 'inputs/work')
        if read_only:
            (layout / 'inputs/native-read-only').touch()
        declared_socket = layout / 'relay.sock'
        socket_manager = (tempfile.TemporaryDirectory(prefix='agentiac-relay-', dir='/tmp')
                          if len(os.fsencode(declared_socket)) >= 104 else nullcontext(None))
        with socket_manager as short_root:
            relay_socket = declared_socket
            if short_root is not None:
                relay_socket = Path(short_root) / 'relay.sock'
                declared_socket.symlink_to(relay_socket)
            try:
                with agent_relay.serve(relay_socket, session):
                    if launch_id is None:
                        invocation = adapter.managed_invocation(request, layout, session, limits)
                    else:
                        invocation = adapter.managed_invocation(request, layout, session, limits,
                                                                launch_id=launch_id, resume=resume)
                        if capture or read_only:
                            (layout / 'inputs/native-prompt').write_text(request.task['issue'])
                    yield invocation, layout, session
            finally:
                if short_root is not None:
                    declared_socket.unlink(missing_ok=True)


async def _copy_stream(reader, writer):
    try:
        while data := await reader.read(16384):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (OSError, ConnectionError):
        pass


async def _bridge(reader, writer):
    try:
        upstream_reader, upstream_writer = await asyncio.open_unix_connection(SOCKET)
        try:
            await asyncio.gather(_copy_stream(reader, upstream_writer), _copy_stream(upstream_reader, writer))
        finally:
            upstream_writer.close()
    except OSError:
        pass
    finally:
        writer.close()


async def _inside(timeout, argv):
    # The outer controller stages trusted config and a real-file-only snapshot.
    # The mounts stay read-only and each run gets private writable tmpfs copies.
    read_only = Path('/input/native-read-only').is_file()
    copies = (('state', '/state'),) if read_only else (('work', '/work'), ('state', '/state'))
    for name, destination in copies:
        source = Path('/input') / name
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
    if read_only:
        argv[argv.index('--tools') + 1] = 'read'
    native = argv[-1] == '/input/native-prompt' and Path('/input/native-prompt').is_file()
    if native:
        argv.pop()
        import resource

        # Keep the single writable host file within the private session budget.
        budget = WORK_BYTES if Path('/candidate-output.tar').is_file() else 8 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (budget, budget))
        prompt = Path('/input/native-prompt').open('rb')
    server = await asyncio.start_server(_bridge, '127.0.0.1', PORT, limit=65536)
    async with server:
        try:
            process = await asyncio.create_subprocess_exec(*argv, stdin=prompt if native else subprocess.DEVNULL)
        finally:
            if native:
                prompt.close()
        try:
            status = await asyncio.wait_for(process.wait(), timeout=timeout)
            session = Path('/state/native.jsonl')
            if native and status == 0 and session.is_file() and session.stat().st_size <= 8 * 1024 * 1024:
                shutil.copyfile(session, '/session-output.jsonl')
            output = Path('/candidate-output.tar')
            if native and status == 0 and output.is_file():
                _freeze_workspace()
                _export_candidate(output)
            return status if status >= 0 else 128 - status
        except TimeoutError:
            process.kill()
            await process.wait()
            return 124


def _freeze_workspace():
    """Stop every remaining sandbox process before archiving as the namespace init."""
    if os.getpid() != 1:
        raise SandboxError('workspace freeze requires a private PID namespace')
    try:
        os.kill(-1, signal.SIGKILL)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        active = False
        for process in Path('/proc').iterdir():
            if process.name.isdecimal() and process.name != '1':
                try:
                    status = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
                except FileNotFoundError:
                    continue
                active |= status != 'Z'
        if not active:
            return
        time.sleep(0.01)
    raise SandboxError('sandbox processes did not stop before candidate export')


def _export_candidate(output):
    """Export only regular files with deterministic metadata from the isolated work tree."""
    root = Path('/work')
    paths = sorted(root.rglob('*'))
    if len(paths) > 20000:
        raise SandboxError('candidate exceeds file count')
    with tarfile.open(output, 'w') as archive:
        for path in paths:
            relative = path.relative_to(root)
            mode = path.lstat().st_mode
            if '.git' in relative.parts or (not stat.S_ISREG(mode) and not stat.S_ISDIR(mode)):
                raise SandboxError('candidate includes an unsupported path')
            if stat.S_ISDIR(mode):
                continue
            metadata = tarfile.TarInfo(relative.as_posix())
            metadata.mode = 0o755 if mode & 0o111 else 0o644
            metadata.size = path.stat().st_size
            with path.open('rb') as file:
                archive.addfile(metadata, file)


if __name__ == '__main__':
    sys.exit(asyncio.run(_inside(int(sys.argv[1]), sys.argv[2:])))
