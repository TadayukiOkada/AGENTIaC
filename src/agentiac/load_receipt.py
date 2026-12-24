"""Readiness-bound worker evidence for a single observed serving generation.

This module is copied to workers and uses only the Python 3.10 standard library.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import tempfile
import time

NAME = 'load-receipt.json'
HEX = re.compile(r'[a-f0-9]{64}')
DIGEST_FIELDS = ('manifest_sha256', 'engine_build_digest', 'model_artifact_digest', 'actual_options_digest',
                 'launch_argv_digest', 'hardware_fingerprint', 'process_argv_digest', 'process_executable_digest')
FIELDS = frozenset((*DIGEST_FIELDS, 'schema_version', 'endpoint_id', 'backend_port', 'claim_or_deploy_epoch',
                    'boot_id', 'pid', 'process_start_ticks', 'context_per_request', 'readiness_at',
                    'provenance', 'generation'))
MAX_RECORD_BYTES = 128 * 1024
REEXEC_WAIT_S = 10  # how long a launched command with a declared `service.process` may take to become that process
OBSERVATION_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, StopIteration,
                      AttributeError, RuntimeError, subprocess.SubprocessError)
PROVENANCE = {'launch': 'worker', 'process': 'docker-procfs', 'weights': 'verified-marker',
              'readiness': 'worker-probe', 'hardware': 'worker-host'}
STRATA_PROVENANCE = {'launch': 'worker', 'process': 'systemd-procfs', 'weights': 'prepared-state',
                     'readiness': 'worker-probe', 'hardware': 'worker-host'}
PROVENANCES = (PROVENANCE, STRATA_PROVENANCE)
STRATA_MODEL_FLAGS = ('--model', '--native')  # what Strata's engines call the weight file they open first


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def _stamp(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('artifact must be a regular file')
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _pins(rows):
    pins = {}
    for row in rows:
        path = row['path']
        size = row.get('bytes', row.get('size'))
        checksum = row['sha256']
        relative = Path(path)
        if (not isinstance(path, str) or str(relative) != path or relative.is_absolute()
                or '..' in relative.parts or not relative.parts or path in pins
                or type(size) is not int or size <= 0 or not isinstance(checksum, str) or not HEX.fullmatch(checksum)):
            raise ValueError('invalid artifact pin')
        pins[path] = [size, checksum]
    if not pins:
        raise ValueError('empty artifact pins')
    return pins


def _verified_artifacts(directory, model):
    """Use a marker that proves verification of these exact pins and unchanged files."""
    directory = Path(directory).resolve(strict=True)
    marker = directory / 'verified.json'
    evidence = _stamp(marker)
    proof = json.loads(marker.read_text())
    expected = _pins(model['files'])
    recorded = proof.get('profile', proof)
    if (recorded.get('revision') != model['revision'] or _pins(recorded.get('files', [])) != expected
            or _stamp(marker) != evidence):
        raise ValueError('verification marker does not match the launch pins')
    snapshots = {str(marker): evidence}
    for relative, (size, _) in expected.items():
        path = directory / relative
        if path.resolve(strict=True) != path:
            raise ValueError('artifact path is not a direct file')
        snapshot = _stamp(path)
        if snapshot[2] != size or max(snapshot[3:]) > evidence[4]:
            raise ValueError('verified artifact changed after verification')
        snapshots[str(path)] = snapshot
    return directory, expected, snapshots


def _process(pid, proc=Path('/proc')):
    if type(pid) is not int or pid <= 0:
        raise ValueError('invalid process ID')
    folder = proc / str(pid)
    boot = (proc / 'sys/kernel/random/boot_id').read_text().strip()
    raw_stat = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
    started = int(raw_stat[19])
    if started <= 0 or raw_stat[0] in ('Z', 'X'):
        raise ValueError('process is not live')
    raw_args = (folder / 'cmdline').read_bytes()
    if not raw_args.endswith(b'\0'):
        raise ValueError('process arguments unavailable')
    argv = [os.fsdecode(arg) for arg in raw_args[:-1].split(b'\0')]
    executable = _stamp(folder / 'exe')
    if (folder / 'stat').read_text().rsplit(')', 1)[1].split()[19] != str(started):
        raise ValueError('process identity changed during observation')
    return (boot, started, argv, digest(executable))


def _engine_child(parent, wanted, proc=Path('/proc')):
    """The one direct child of PARENT for which WANTED(argv, executable digest) holds: [pid, start ticks, argv digest,
    executable digest] and argv."""
    found = []
    for folder in proc.iterdir():
        if not folder.name.isdecimal():
            continue
        try:
            if int((folder / 'stat').read_text().rsplit(')', 1)[1].split()[1]) != parent:
                continue
            _, started, argv, executable = _process(int(folder.name), proc)
        except (OSError, ValueError, IndexError):  # it ended, or is not ours to read
            continue
        if wanted(argv, executable):
            found.append(([int(folder.name), started, digest(argv), executable], argv))
    if len(found) != 1:
        raise ValueError(f'{len(found)} engine processes under the server, expected one')
    return found[0]


def _live(process):
    """What a saved record keeps of one process, from `_process`: start ticks, argv digest, executable digest."""
    _, started, argv, executable = process
    return [started, digest(argv), executable]


def _hardware():
    cpu = Path('/proc/cpuinfo').read_text().splitlines()
    cpu_names = sorted({line.partition(':')[2].strip() for line in cpu
                        if line.partition(':')[0].strip() in ('model name', 'Hardware')})
    ram = next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:'))
    rows = []
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,driver_version,memory.total',
                                       '--format=csv,noheader,nounits'], timeout=10, text=True)
        rows = sorted(line.strip() for line in gpu.splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError):
        rows = []
    if not rows or any(len(line.split(',')) != 4 for line in rows):
        tegra = Path('/etc/nv_tegra_release')
        model_path = Path('/proc/device-tree/model')
        if tegra.is_file() or model_path.is_file():
            model = model_path.read_bytes().replace(b'\x00', b'').decode(errors='replace').strip() if model_path.is_file() else ''
            release = tegra.read_text(errors='replace').splitlines()[0].strip() if tegra.is_file() else ''
            rows = [f'tegra,{model},{release}']
        else:
            raise ValueError('hardware observation unavailable')
    return digest({'cpu': [platform.machine(), cpu_names], 'memory_kib': int(ram), 'gpu': rows})


def _launch_command(argv, image, image_tag):
    positions = [index for index, word in enumerate(argv) if word in (image, image_tag)]
    if len(positions) != 1 or argv[:2] != ['docker', 'run']:
        raise ValueError('immutable launch argv has no unique image')
    index = positions[0]
    command = argv[index + 1:]
    docker_env, entrypoints = [], []
    iterator = iter(argv[2:index])
    for word in iterator:
        if word == '--entrypoint' or word.startswith('--entrypoint='):
            entrypoints.append(word[13:] if '=' in word else next(iterator))
            continue
        if word in ('-e', '--env'):
            value = next(iterator)
        elif word.startswith('--env='):
            value = word[6:]
        else:
            continue
        if '=' not in value:
            raise ValueError('unbound launch environment')
        docker_env.append(value)
    if len({item.split('=', 1)[0] for item in docker_env}) != len(docker_env):
        raise ValueError('ambiguous launch environment')
    if len(entrypoints) > 1:
        raise ValueError('ambiguous launch entrypoint')
    command = [*filter(None, entrypoints), *command]  # as `docker inspect` reports it: Path, then Args
    if not command:
        raise ValueError('engine command unavailable')
    return command, docker_env


def process_problem(declared):
    """What is wrong with a declared `service.process`, or None.

    An engine's launcher may replace itself: the container is started as `engine serve MODEL ...` and its process then
    reads `python -m server --model MODEL ...`. `from` is what the launch command starts with, `to` what stands in its
    place, and every later word must stay the same. `engine` names the program of the child process that holds the
    model, for a server that starts one.
    """
    if declared is None:
        return None
    if not isinstance(declared, dict) or not {'from', 'to'} <= set(declared) <= {'from', 'to', 'engine'}:
        return 'when declared, is {from, to} with an optional engine'
    for name in ('from', 'to'):
        words = declared[name]
        if not isinstance(words, list) or not words or not all(isinstance(word, str) and word for word in words):
            return f'needs `{name}` as a list of command words'
    if 'engine' in declared and (not isinstance(declared['engine'], str) or not declared['engine']):
        return 'needs `engine` as the first command word of the engine process'
    return None


def _running_argv(command, declared):
    """The argv COMMAND runs under once its launcher has replaced itself as DECLARED (`service.process`)."""
    problem = process_problem(declared)
    if problem:
        raise ValueError('service.process ' + problem)
    if declared is None:
        return command
    if command[:len(declared['from'])] != declared['from']:
        raise ValueError('service.process does not describe this launch command')
    return [*declared['to'], *command[len(declared['from']):]]


def command_context(command, fallback, options=('--max-context', '--context', '--ctx-size', '--kv-unified-per-slot')):
    contexts = []
    for index, item in enumerate(command):
        flag, equals, value = item.partition('=')
        if flag in options:
            contexts.append(int(value if equals else command[index + 1]))
    if not contexts or len(set(contexts)) != 1 or contexts[0] <= 0 or contexts[0] != fallback:
        raise ValueError('actual context is unavailable or differs from the launch spec')
    return contexts[0]


def _serves_port(inspected, command, port):
    flags = []
    for index, argument in enumerate(command):
        flag, equals, value = argument.partition('=')
        if flag == '--port':
            flags.append(int(value if equals else command[index + 1]))
    if len(flags) != 1 or not 0 < flags[0] <= 65535:
        return False
    if inspected['HostConfig']['NetworkMode'] == 'host':
        return flags[0] == port
    bindings = inspected['NetworkSettings']['Ports'].get(f'{flags[0]}/tcp') or []
    return any(binding.get('HostIp') == '127.0.0.1' and binding.get('HostPort') == str(port) for binding in bindings)


class Launch:
    """Snapshot immutable launch facts before starting a serving process."""

    def __init__(self, *, manifest_bytes, model, weights, argv, image, image_tag, endpoint, port, context,
                 epoch, engine=None, process=None):
        if not isinstance(image, str) or not image.startswith('sha256:') or not HEX.fullmatch(image[7:]):
            raise ValueError('launch image has no immutable ID')
        if not isinstance(epoch, str) or not epoch or not isinstance(endpoint, str) or not endpoint:
            raise ValueError('launch epoch and endpoint are required')
        self.image = image
        self.command, self.env = _launch_command(argv, image, image_tag)
        self.running = _running_argv(self.command, process)
        self.child = (process or {}).get('engine')
        self.directory, self.pins, self.artifacts = _verified_artifacts(weights, model)
        engine_digest = image[7:]
        self.engine = Path(engine).resolve(strict=True) if engine is not None else None
        if self.engine is not None:
            signature = _stamp(self.engine)
            engine_digest = digest({'image': image, 'executable': file_digest(self.engine)})
            if _stamp(self.engine) != signature:
                raise ValueError('mounted engine changed during capture')
            self.artifacts[str(self.engine)] = signature
        self.facts = {
            'schema_version': 1, 'endpoint_id': endpoint, 'backend_port': port, 'claim_or_deploy_epoch': epoch,
            'engine_build_digest': engine_digest, 'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
            'model_artifact_digest': digest(self.pins), 'launch_argv_digest': digest(argv),
            'context_per_request': command_context(self.command, context), 'provenance': PROVENANCE,
        }

    def process_identity(self, inspected, *, proc=Path('/proc')):
        state = inspected['State']
        if (state['Running'] is not True or inspected['Image'] != self.image
                or [inspected['Path'], *inspected['Args']] != self.command):
            raise ValueError('process does not match the launch snapshot')
        pid = state['Pid']
        deadline = time.monotonic() + REEXEC_WAIT_S
        while True:
            boot, start, argv, executable = _process(pid, proc)
            if argv == self.running:
                break
            if argv != self.command or time.monotonic() >= deadline:
                raise ValueError('engine process argv differs from Docker')
            time.sleep(0.05)  # Docker returned before the launcher replaced itself
        return inspected['Id'], pid, boot, start, executable

    def observe(self, inspected, initial, *, proc=Path('/proc'), hardware=_hardware):
        """Join established readiness with the running Docker and Linux process facts."""
        if self.process_identity(inspected, proc=proc) != initial:
            raise ValueError('engine generation changed before readiness')
        command = [inspected['Path'], *inspected['Args']]
        if (not set(self.env) <= set(inspected['Config'].get('Env') or [])
                or not _serves_port(inspected, command, self.facts['backend_port'])):
            raise ValueError('running environment or listening port differs from the launch snapshot')
        mounts = inspected['Mounts']
        model_mounts = [Path(mount['Destination']) for mount in mounts
                        if mount.get('Type') == 'bind' and mount.get('RW') is False
                        and Path(mount['Source']).resolve() == self.directory]
        child, loader = (_engine_child(initial[1], lambda argv, _: argv[0] == self.child, proc) if self.child
                         else (None, command))
        if not any(str(destination / path) in command and str(destination / path) in loader
                   for destination in model_mounts for path in self.pins):
            raise ValueError('loaded model path does not match the verified read-only mount')
        if self.engine is not None and not any(
            mount.get('Type') == 'bind' and mount.get('RW') is False
            and (Path(mount['Source']).resolve() / self.engine.name) == self.engine
            and str(Path(mount['Destination']) / self.engine.name) == command[0] for mount in mounts
        ):
            raise ValueError('running engine path does not match the observed read-only mount')
        if any(_stamp(Path(path)) != stamp for path, stamp in self.artifacts.items()):
            raise ValueError('verified artifacts changed during launch')
        _, pid, boot, start, executable = initial
        receipt = {**self.facts, 'boot_id': boot, 'pid': pid, 'process_start_ticks': start,
                   'process_argv_digest': digest(self.running), 'process_executable_digest': executable,
                   'actual_options_digest': digest({'argv': command, 'env': sorted(self.env)}),
                   'hardware_fingerprint': hardware(),
                   'readiness_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        if self.process_identity(inspected, proc=proc) != initial:
            raise ValueError('engine generation changed during observation')
        receipt['generation'] = generation(receipt)
        # A server that outlives its engine process would keep PID, argv and generation across a reload: the saved
        # record names that process too, so a restarted engine makes the receipt unknown.
        return {'receipt': receipt, 'artifacts': self.artifacts, **({'engine_process': child} if child else {})}


class StrataLaunch:
    """Snapshot immutable Strata launch facts before starting a systemd-run serving process."""

    def __init__(self, *, manifest_bytes, backend, prepared, prepared_path, root, runtime_config,
                 serve_argv, server_argv, engine_argv, endpoint, port, context, epoch):
        if not isinstance(epoch, str) or not epoch or not isinstance(endpoint, str) or not endpoint:
            raise ValueError('launch epoch and endpoint are required')
        if type(port) is not int or not 0 < port <= 65535:
            raise ValueError('invalid backend port')
        if not isinstance(prepared, dict) or prepared.get('stage') != 'prepared':
            raise ValueError('prepared state is not complete')
        root = Path(root).resolve(strict=True)
        prepared_path = Path(prepared_path).resolve(strict=True)
        runtime_config = Path(runtime_config).resolve(strict=True)
        if not prepared_path.is_relative_to(root) or not runtime_config.is_relative_to(root):
            raise ValueError('prepared or runtime config is outside root')
        self.artifacts = {str(prepared_path): _stamp(prepared_path), str(runtime_config): _stamp(runtime_config)}
        pins = _pins(backend['files'])
        self.weights = []
        prepared_weights = prepared.get('weights') or {}
        models_dir = root / 'data/models'
        for row in backend['files']:
            name = Path(row['path']).name
            size = row.get('bytes', row.get('size'))
            weight_path = models_dir / row['path']
            if not weight_path.is_file():  # a root that keeps them under another folder: only a unique name will do
                matches = list(models_dir.rglob(name))
                if len(matches) != 1:
                    raise ValueError('missing or ambiguous pinned model shard')
                weight_path = matches[0]
            if weight_path.resolve(strict=True) != weight_path:
                raise ValueError('artifact path is not a direct file')
            stamp = _stamp(weight_path)
            if stamp[2] != size or prepared_weights.get(name) != row['sha256']:
                raise ValueError('prepared weight pin mismatch')
            self.artifacts[str(weight_path)] = stamp
            self.weights.append(str(weight_path))
        engine_field = prepared.get('engine')
        exe_field = prepared.get('exe')
        if exe_field == f"component:{backend.get('engine_binary')}":
            exe_field = None  # the config names the engine by component; only `engine` says where it is
        engine_raw = engine_field or exe_field
        if not isinstance(engine_raw, str) or not engine_raw:
            raise ValueError('prepared state missing engine executable path')
        engine = Path(engine_raw).resolve(strict=True)
        if isinstance(engine_field, str) and engine_field and isinstance(exe_field, str) and exe_field:
            if Path(exe_field).resolve(strict=True) != engine:
                raise ValueError('prepared state engine and exe paths disagree')
        if not engine.is_relative_to(root):
            raise ValueError('prepared engine is outside root')
        engine_stamp = _stamp(engine)
        if file_digest(engine) != prepared['engine_sha256']:
            raise ValueError('prepared engine digest mismatch')
        self.artifacts[str(engine)] = engine_stamp
        self.engine = digest(engine_stamp)
        self.packed = bool(prepared.get('pack'))  # its config names a pack built from the pinned files, not the files
        # the same rule as the start script's context_flag
        self.context = context, ((backend.get('engine_options') or {}).get('max_context') or '--max-context',)
        actual_context = command_context(engine_argv, *self.context)
        self.server_argv = list(server_argv)
        self.facts = {
            'schema_version': 1,
            'endpoint_id': endpoint,
            'backend_port': port,
            'claim_or_deploy_epoch': epoch,
            'engine_build_digest': digest({'source_revision': backend['source_revision'],
                                           'executable': prepared['engine_sha256']}),
            'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
            'model_artifact_digest': digest(pins),
            'launch_argv_digest': digest(serve_argv),
            'context_per_request': actual_context,
            'provenance': STRATA_PROVENANCE,
        }

    def engine_process(self, pid, *, proc=Path('/proc')):
        """The engine under the server PID, for `observe` to compare after a readiness probe; [] while there is none."""
        try:
            return _engine_child(pid, lambda _, program: program == self.engine, proc)[0]
        except OBSERVATION_ERRORS:
            return []

    def observe(self, pid, probed=None, *, proc=Path('/proc'), hardware=_hardware):
        """Join established readiness with the server systemd-run started and the engine process it started in turn.

        The engine is recognised by its executable, and what it serves is read from its own arguments: the server
        makes those from the config at every start, so the config alone does not say what runs. PROBED is the
        `engine_process` read before the probe that found the server ready."""
        boot, start, argv, executable = _process(pid, proc)
        if argv != self.server_argv:
            raise ValueError('engine process argv differs from launch command')
        child, engine_argv = _engine_child(pid, lambda _, program: program == self.engine, proc)
        if probed is not None and child != probed:
            raise ValueError('engine changed while its readiness was probed')
        command_context(engine_argv, *self.context)
        opened = [value for flag, value in zip(engine_argv[1:], engine_argv[2:]) if flag in STRATA_MODEL_FLAGS]
        if not set(opened) <= set(self.weights) or not (opened or self.packed):
            raise ValueError('the running engine opens a model file that is not pinned')
        if any(_stamp(Path(path)) != stamp for path, stamp in self.artifacts.items()):
            raise ValueError('verified artifacts changed during launch')
        receipt = {
            **self.facts,
            'boot_id': boot,
            'pid': pid,
            'process_start_ticks': start,
            'process_argv_digest': digest(argv),
            'process_executable_digest': executable,
            'actual_options_digest': digest({'engine_args': engine_argv[1:]}),
            'hardware_fingerprint': hardware(),
            'readiness_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        if (_process(pid, proc) != (boot, start, argv, executable)
                or [child[0], *_live(_process(child[0], proc))] != child):
            raise ValueError('engine generation changed during observation')
        receipt['generation'] = generation(receipt)
        return {'receipt': receipt, 'artifacts': self.artifacts, 'engine_process': child}


def generation(receipt):
    return digest({key: receipt[key] for key in sorted(FIELDS - {'generation', 'readiness_at', 'provenance'})})


def valid(receipt):
    """Structural validation only; remote observations still need worker provenance."""
    try:
        return (set(receipt) == FIELDS and type(receipt['schema_version']) is int and receipt['schema_version'] == 1
                and all(isinstance(receipt[name], str) and HEX.fullmatch(receipt[name]) for name in DIGEST_FIELDS)
                and all(type(receipt[name]) is int and receipt[name] > 0
                        for name in ('backend_port', 'pid', 'process_start_ticks', 'context_per_request'))
                and receipt['backend_port'] <= 65535
                and all(isinstance(receipt[name], str) and receipt[name]
                        for name in ('boot_id', 'endpoint_id', 'claim_or_deploy_epoch'))
                and receipt['provenance'] in PROVENANCES
                and datetime.datetime.fromisoformat(receipt['readiness_at']).utcoffset() is not None
                and receipt['generation'] == generation(receipt))
    except (KeyError, TypeError, ValueError):
        return False


def publish(path, record):
    """Replace a worker receipt atomically and with private permissions."""
    path = Path(path)
    if not valid(record['receipt']):
        raise ValueError('invalid load receipt')
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream, separators=(',', ':'))
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_live(path, endpoint, port, *, proc=Path('/proc')):
    """Revalidate a saved generation locally, without contacting or loading the backend."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > MAX_RECORD_BYTES:
                return None
            record = json.loads(stream.read(MAX_RECORD_BYTES + 1))
        receipt, artifacts = record['receipt'], record['artifacts']
        if (not valid(receipt) or receipt['endpoint_id'] != endpoint or receipt['backend_port'] != port
                or not isinstance(artifacts, dict) or not artifacts
                or any(_stamp(Path(path)) != snapshot for path, snapshot in artifacts.items())):
            return None
        boot, start, argv, executable = _process(receipt['pid'], proc)
        if (boot, start, digest(argv), executable) != (
            receipt['boot_id'], receipt['process_start_ticks'], receipt['process_argv_digest'],
            receipt['process_executable_digest'],
        ):
            return None
        child = record.get('engine_process')
        if child is None and receipt['provenance'] == STRATA_PROVENANCE:  # from a version that saw only the server
            return None
        if child is not None:
            if _live(_process(child[0], proc)) != child[1:]:
                return None
        return receipt
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
        return None
