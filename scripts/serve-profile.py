#!/usr/bin/env python3
"""Launch only verified project model in resource-limited, read-only Docker runtime."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import hmac
import math
import re
import socket
import threading
import grp
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

try:
    import load_receipt
except ModuleNotFoundError:
    from agentiac import load_receipt

_CALIBRATION_STATE = {'secret': None, 'started': False, 'last_error': None}


def _scrub_secret(text, secret):
    cleaned = str(text or '')
    if secret:
        for token in sorted({secret, json.dumps(secret), urllib.parse.quote(secret, safe='')}, key=len, reverse=True):
            if token:
                cleaned = cleaned.replace(token, '[redacted]')
    return cleaned.strip()


def _emit_calibration_event(event, detail=None, *, secret=None):
    record = {'calibration_event': event}
    if detail:
        scrubbed = _scrub_secret(detail, secret)
        if scrubbed:
            record['detail'] = scrubbed[:512]
    print(json.dumps(record, separators=(',', ':')), flush=True)


@contextmanager
def _calibration_guard():
    _CALIBRATION_STATE['secret'] = None
    _CALIBRATION_STATE['started'] = False
    _CALIBRATION_STATE['last_error'] = None
    try:
        yield
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        secret = _CALIBRATION_STATE['secret']
        event = 'failed' if _CALIBRATION_STATE['started'] else 'rejected'
        _CALIBRATION_STATE['last_error'] = _scrub_secret(f'{type(error).__name__}: {error}', secret)
        _emit_calibration_event(event, str(error), secret=secret)
        raise
    finally:
        _CALIBRATION_STATE['secret'] = None
        _CALIBRATION_STATE['started'] = False


def _read_calibration_payload():
    try:
        payload = json.loads(sys.stdin.readline(16384))
    except ValueError:
        raise ValueError('invalid calibration envelope') from None
    if isinstance(payload, dict) and isinstance(payload.get('credential'), str):
        _CALIBRATION_STATE['secret'] = payload['credential']
    return payload


def gpu_used_mib():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
    return sum(int(line) for line in output.split())


def command(root, p, node, image, cors_origin=None, container=None, *, calibration=None):
    b = p['backend']
    arch = node['cuda_arch']
    backend = root / 'backends' / ('llama-' + b['revision']) / ('runtime-sm' + arch)
    weights = root / 'models' / p['id'] / p['revision']
    verified = json.loads((weights / 'verified.json').read_text())
    if verified['profile'] != p:
        raise ValueError('profile differs from verified download manifest')
    if node['node_class'] not in p['nodes']:
        raise ValueError('profile not supported on this node class')
    if not (backend / 'build-metadata.txt').is_file():
        raise ValueError('backend build incomplete')
    mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
    available=mem['MemAvailable']//1024
    configured=int(node['memory_limit'].removesuffix('G'))*1024**3
    budget=min(configured,int(mem['MemAvailable']-0.20*mem['MemTotal']))
    if budget<=0:raise RuntimeError('no inference budget after host headroom reserve')
    if calibration is not None and mem['MemAvailable'] < calibration['memory_floor_bytes']:
        raise RuntimeError('calibration memory floor is unavailable')
    if available < node['min_available_gib'] * 1024**2:
        raise RuntimeError('insufficient available host memory; existing workloads preserved')
    if os.getloadavg()[0] > node['max_load']:
        raise RuntimeError('host busy; defer model start')
    if node.get('max_gpu_used_mib') is not None:  # discrete GPU shared with its owner
        used = gpu_used_mib()
        if used > node['max_gpu_used_mib']:
            raise RuntimeError(f'GPU in use by another workload ({used} MiB); existing workloads preserved')
    # Resolve a pinned local image ID before launch; never pull a moving tag at startup.
    inspected = json.loads(subprocess.check_output(['docker', 'image', 'inspect', image]))[0]
    slots = b['slots'] if calibration is None else calibration['concurrency']
    key_path = root / 'api.key' if calibration is None else calibration['key_path']
    argv = ['docker', 'run', '--rm', *(['--name', container] if container else []),
            '--label', 'io.agent-infra.owner=agent-infra', '--label', 'io.agent-infra.profile=' + p['id'],
            '-e', 'NVIDIA_VISIBLE_DEVICES=all', '-e', 'NVIDIA_DRIVER_CAPABILITIES=compute,utility',
            '--user', f'{root.stat().st_uid}:{root.stat().st_gid}', '--cap-drop=ALL', '--security-opt=no-new-privileges',
            '--read-only', '--tmpfs', '/tmp:rw,noexec,nosuid,size=512m',
            '--memory', str(budget), '--memory-swap', str(budget),
            '--cpus', str(node['cpus']), '--pids-limit', '512', '--shm-size', '256m',
            '-p', f"127.0.0.1:{node['port']}:8080",
            '-v', f'{key_path}:/run/secrets/api.key:ro',
            '-v', f'{backend}:/backend:ro', '-v', f'{weights}:/models:ro',
            '-v', f"{node['cuda_lib']}:/cuda-runtime:ro",
            '-e', 'LD_LIBRARY_PATH=/backend:/cuda-runtime']
    argv += ['--gpus', 'all'] if node['node_class']=='spark' else ['--runtime=nvidia']
    for group in ('video', 'render'):
        try:
            argv += ['--group-add', str(grp.getgrnam(group).gr_gid)]
        except KeyError:
            pass
    if p.get('local_model_path'):
        argv += ['-v', p['local_model_path']+':/existing-model.gguf:ro']
    model_path='/existing-model.gguf' if p.get('local_model_path') else '/models/'+p['entrypoint']
    argv += [inspected['Id'], '/backend/llama-server', '-m', model_path,
             '--alias', p['id'], '--api-key-file', '/run/secrets/api.key',
             *(['--cors-origins', cors_origin] if cors_origin else []),
             '--host', '0.0.0.0', '--port', '8080', '-ngl', '999',
             '-c', str(b['context'] * slots), '--parallel', str(slots),
             '--kv-unified', '--kv-unified-per-slot', str(b['context']),
             '-b', str(b['batch']), '-ub', str(b['ubatch']), '-fa', 'on',
             '--cache-ram', str(b['cache_ram_mib']), '--ctx-checkpoints', '4',
             '--jinja', '--metrics', '--no-ui', '--log-disable'] + b['extra_args']
    if os.environ.get('AGENTIAC_STARTUP_DEBUG')=='1':
        argv.remove('--log-disable')
        argv += ['--log-verbosity', '3']
    return argv, inspected['Id']


def capture_launch(root, raw, profile, node, image, argv, container):
    if profile.get('local_model_path'):
        return None
    try:
        backend = profile['backend']
        engine = root / 'backends' / ('llama-' + backend['revision']) / ('runtime-sm' + node['cuda_arch']) / 'llama-server'
        return load_receipt.Launch(manifest_bytes=raw, model=profile,
                                   weights=root / 'models' / profile['id'] / profile['revision'],
                                   argv=argv, image=image, image_tag=None, endpoint=container, port=node['port'],
                                   context=backend['context'],
                                   epoch=node.get('managed_epoch') or os.environ.get('AGENTIAC_DEPLOY_EPOCH') or os.environ['INVOCATION_ID'],
                                   engine=engine)
    except load_receipt.OBSERVATION_ERRORS as error:
        print(f'load_receipt: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return None


def inspect_container(container):
    return json.loads(subprocess.check_output(['docker', 'inspect', container],
                                              stderr=subprocess.DEVNULL, timeout=5))[0]


def ready(root, port):
    key = (root / 'api.key').read_text().strip()
    request = urllib.request.Request(f'http://127.0.0.1:{port}/health',
                                     headers={'Authorization': 'Bearer ' + key})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3) as response:
        data = json.loads(response.read(65536) or b'{}')
        return (response.status == 200 and isinstance(data, dict)
                and data.get('loaded') is not False and data.get('status') == 'ok')


def serve_observed(root, node, container, argv, proof):
    """Keep the Docker client in the unit and record only confirmed readiness."""
    with tempfile.TemporaryDirectory(prefix='.receipt-', dir=root) as temporary:
        cidfile = Path(temporary) / 'container'
        launch = [*argv[:2], '--cidfile', str(cidfile), *argv[2:]]
        with subprocess.Popen(launch) as running:
            deadline = time.monotonic() + 900
            initial = None
            while running.poll() is None and time.monotonic() < deadline:
                try:
                    observed = proof.process_identity(inspect_container(container))
                    if cidfile.read_text().strip() != observed[0]:
                        raise ValueError('container did not come from this launcher')
                    if initial is None:
                        initial = observed
                    if observed == initial and ready(root, node['port']):
                        record = proof.observe(inspect_container(container), initial)
                        load_receipt.publish(root / load_receipt.NAME, record)
                        break
                except load_receipt.OBSERVATION_ERRORS as error:
                    print(f'load_receipt: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
                time.sleep(1)
            code = running.wait()
            return code if code >= 0 else 128 - code


def calibration_request(payload, raw, node, now, *, launch=None):
    """Validate an authenticated controller's one-shot launch envelope."""
    if not isinstance(payload, dict):
        raise ValueError('invalid calibration envelope')
    key = payload.get('credential')
    digest = payload.get('credential_digest')
    expires = payload.get('expires_at')
    issued = payload.get('issued_at')
    cap = payload.get('max_concurrency')
    slots = payload.get('concurrency')
    port = payload.get('port')
    floor = payload.get('memory_floor_bytes')
    profile_bytes = raw if launch is None else raw + b'\0' + launch
    if (not isinstance(key, str) or not re.fullmatch(r'[!-~]{32,256}', key)
            or not isinstance(digest, str) or not hmac.compare_digest(hashlib.sha256(key.encode()).hexdigest(), digest)
            or payload.get('profile_digest') != hashlib.sha256(profile_bytes).hexdigest()
            or type(issued) not in (int, float) or type(expires) not in (int, float)
            or not math.isfinite(issued) or not math.isfinite(expires)
            or not issued <= now < expires <= issued + 900
            or type(cap) is not int or cap not in (2, 4) or type(slots) is not int or not 1 <= slots <= cap
            or type(port) is not int or not 1024 <= port <= 65535 or port == node['port']
            or type(floor) is not int or floor <= 0):
        raise ValueError('calibration launch is outside the approved envelope')
    return payload


@contextmanager
def calibration_lease(root):
    fd = os.open(root / '.calibration.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix='.calibration-', dir=root) as directory:
            yield Path(directory)


def serve_calibration(root, raw, profile, node):
    import uuid

    with _calibration_guard():
        payload = calibration_request(_read_calibration_payload(), raw, node, time.time())
        if hmac.compare_digest(payload['credential'], (root / 'api.key').read_text().strip()):
            raise ValueError('calibration requires a key distinct from normal serving')
        backend = profile['backend']
        engine = root / 'backends' / ('llama-' + backend['revision']) / ('runtime-sm' + node['cuda_arch']) / 'llama-server'
        if load_receipt.file_digest(engine) != payload.get('engine_digest'):
            raise ValueError('calibration engine differs from the pinned artifact')
        if backend.get('extra_args') or profile.get('local_model_path'):
            raise ValueError('calibration requires a verified profile without engine flag overrides')
        with calibration_lease(root) as directory:
            key_path = directory / 'api.key'
            key_path.write_text(payload['credential'])
            key_path.chmod(0o600)
            container = 'agentiac-calibration-' + uuid.uuid4().hex
            isolated = dict(node, port=payload['port'])
            argv, image = command(root, profile, isolated, node['image'], container=container,
                                  calibration={**payload, 'key_path': key_path})
            return timed_calibration(argv, image, container, payload['expires_at'])


def calibration_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('calibration memory could not be measured')


def timed_calibration(argv, image, container, expires_at, *, memory_floor=None):
    remaining = expires_at - time.time()
    if remaining <= 0:
        raise ValueError('calibration expired before starting')
    # Keep the expiry inside the container so it survives loss of the SSH supervisor.
    index = argv.index(image)
    if memory_floor is None:
        argv[index:index + 1] = ['--entrypoint', '/usr/bin/timeout', image, '--kill-after=1s', f'{remaining:.6f}s']
    else:
        argv[index:index + 1] = [
            '--entrypoint', '/bin/sh', image, '-ec',
            'remaining=$(( $1 - $(date +%s) - 1 )); shift; '
            'test "$remaining" -gt 0; exec /usr/bin/timeout --kill-after=1s "${remaining}s" "$@"',
            'calibration', str(int(expires_at)),
        ]
    departed = threading.Event()

    def wait_for_controller():
        os.read(sys.stdin.fileno(), 1)
        departed.set()

    threading.Thread(target=wait_for_controller, daemon=True).start()
    process = None
    _CALIBRATION_STATE['started'] = True
    _emit_calibration_event('starting')
    try:
        with tempfile.TemporaryFile(mode='w+b') as stderr_stream:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr_stream)
            try:
                while not departed.wait(0.1) and process.poll() is None and time.time() < expires_at:
                    if memory_floor is not None and calibration_memory() < memory_floor:
                        raise RuntimeError('calibration crossed the worker memory floor')
                if process.poll() is None:
                    subprocess.run(['docker', 'stop', '-t', '1', container], capture_output=True, timeout=5)
                code = process.wait(timeout=5)
                if not departed.is_set() and code:
                    stderr_stream.seek(0, os.SEEK_END)
                    stderr_stream.seek(max(0, stderr_stream.tell() - 4096))
                    detail = _scrub_secret(stderr_stream.read(4096).decode(errors='replace'), _CALIBRATION_STATE['secret'])
                    suffix = f': {detail[-400:]}' if detail else ''
                    raise RuntimeError(f'disposable calibration process exited ({code}){suffix}')
            finally:
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
    finally:
        subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=5)
        remaining = subprocess.run(['docker', 'ps', '-a', '--filter', f'name=^/{container}$', '-q'],
                                   capture_output=True, timeout=5, check=True)
        if remaining.stdout.strip():
            raise RuntimeError('disposable calibration container did not stop')
        _emit_calibration_event('cleaned')
    return 0


def infernix_command(root, launch, manifest, payload, container, key_path):
    """Keep the pinned engine flags and replace only the isolated launch settings."""
    image = 'sha256:' + payload['engine_digest']
    if (not re.fullmatch(r'sha256:[a-f0-9]{64}', image) or manifest['image']['id'] != image
            or not isinstance(launch, list) or not all(isinstance(arg, str) for arg in launch)
            or launch[:2] != ['docker', 'run'] or launch.count(image) != 1):
        raise ValueError('invalid pinned Infernix launch')
    index = launch.index(image)
    engine = launch[index + 1:]
    if not engine or engine[0] != 'infernix-serve':
        raise ValueError('expected the pinned infernix-serve command')
    docker = launch[2:index]
    valued = {'--name', '--label', '--env', '--gpus', '--network', '--user',
              '--cap-drop', '--security-opt', '--ulimit', '--mount'}
    options = []
    while docker:
        option, *docker = docker
        if option in {'-d', '--rm'}:
            continue
        if option not in valued or not docker:
            raise ValueError('unsupported Docker option in the Infernix launch')
        value, *docker = docker
        if value.startswith('-'):
            raise ValueError('missing Docker option value in Infernix launch')
        options.append((option, value))
    networks = [value for option, value in options if option == '--network']
    if networks != ['host']:
        raise ValueError('expected Infernix host networking with an engine loopback bind')

    def setting(name, expected, replacement):
        matches = [i for i, arg in enumerate(engine) if arg == name or arg.startswith(name + '=')]
        if (len(matches) != 1 or engine[matches[0]:matches[0] + 2] != [name, expected]):
            raise ValueError(f'unexpected Infernix {name} setting')
        engine[matches[0] + 1] = replacement

    setting('--host', '127.0.0.1', '127.0.0.1')
    setting('--port', str(payload['normal_port']), str(payload['port']))
    setting('--max-concurrency', '1', str(payload['concurrency']))
    setting('--model-id', manifest['id'], manifest['id'])
    setting('--max-context', str(manifest['context']), str(manifest['context']))
    configs = [i for i, arg in enumerate(engine) if arg == '--config' or arg.startswith('--config=')]
    if len(configs) != 1 or engine[configs[0]] != '--config' or configs[0] + 1 >= len(engine):
        raise ValueError('expected one Infernix credential config')
    config = engine[configs[0] + 1]
    if not re.fullmatch(r'/[A-Za-z0-9._/-]+', config) or engine.count(config) != 1:
        raise ValueError('invalid Infernix credential config path')
    old_mount = f'type=bind,source={root / Path(config).name},target={config},readonly'
    if options.count(('--mount', old_mount)) != 1:
        raise ValueError('expected a read-only Infernix credential mount')
    runtime = ['docker', 'run', '--rm', '--pull', 'never', '--name', container,
               '--label', 'io.agent-infra.calibration=infernix']
    for option, value in options:
        if option in {'--name', '--label'}:
            continue
        if option == '--mount' and value == old_mount:
            value = f'type=bind,source={key_path},target={config},readonly'
        runtime.extend((option, value))
    return [*runtime, image, *engine], image


def serve_infernix_calibration(root):
    import uuid

    with _calibration_guard():
        raw = (root / 'backend-manifest.json').read_bytes()
        launch = (root / 'launch-args.json').read_bytes()
        service = json.loads((root / 'service.json').read_bytes())
        payload = calibration_request(_read_calibration_payload(), raw, service, time.time(), launch=launch)
        start_floor = payload.get('start_memory_bytes')
        if (payload['max_concurrency'] != 2 or payload.get('normal_port') != service['port']
                or type(start_floor) is not int or start_floor < payload['memory_floor_bytes']):
            raise ValueError('invalid Infernix calibration cap, normal port or startup memory floor')
        key = payload['credential']
        if (not re.fullmatch(r'[A-Za-z0-9._~+/=-]{32,256}', key)
                or hmac.compare_digest(key, (root / 'api.key').read_text().strip())):
            raise ValueError('Infernix calibration requires a distinct TOML-safe credential')
        with calibration_lease(root) as directory:
            if calibration_memory() < start_floor:
                raise RuntimeError('Infernix calibration startup memory floor is unavailable')
            gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                                          text=True, timeout=5)
            if any(line.strip().isdigit() for line in gpu.splitlines()):
                raise RuntimeError('Infernix calibration requires an idle GPU')
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    probe.bind(('127.0.0.1', payload['port']))
                except OSError as error:
                    raise RuntimeError(f"Infernix calibration port {payload['port']} is already in use") from error
            key_path = directory / 'engine.toml'
            with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as stream:
                stream.write(f'[serve]\napi-key = "{key}"\n')
            container = 'agentiac-calibration-' + uuid.uuid4().hex
            argv, image = infernix_command(root, json.loads(launch), json.loads(raw), payload, container, key_path)
            actual = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', image],
                                             text=True, timeout=5)
            if actual.strip() != image:
                raise ValueError('local Infernix image does not match the permit pin')
            return timed_calibration(argv, image, container, payload['expires_at'],
                                     memory_floor=payload['memory_floor_bytes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--calibrate', action='store_true', help='run a one-shot SSH calibration envelope from stdin')
    parser.add_argument('--calibrate-infernix', action='store_true', help='run an isolated Infernix calibration')
    parser.add_argument('--check', action='store_true', help='run the admission checks only (on-demand front)')
    parser.add_argument('--container', help="the serving container's name, which the unit passes: "
                                             '<resource_prefix>-inference (D6.8)')
    parser.add_argument('--cors-origin', help="the gateway's origin, which llama-server allows; the playbook passes "
                                              'http://127.0.0.1:<gateway_port> (D8.2)')
    args = parser.parse_args()
    if args.calibrate_infernix:
        _CALIBRATION_STATE['last_error'] = None
        try:
            return serve_infernix_calibration(args.root)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(_CALIBRATION_STATE['last_error'] or f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
            return 1
    if not (args.check or args.calibrate) and not (args.cors_origin and args.container):
        parser.error('--cors-origin and --container are required to serve (infra/templates/inference.service.j2 passes them)')
    if args.calibrate:
        _CALIBRATION_STATE['last_error'] = None
        try:
            root = args.root
            manifest_bytes = (root / 'active-profile.json').read_bytes()
            p = json.loads(manifest_bytes)
            node = json.loads((root / 'node.json').read_text())
            return serve_calibration(root, manifest_bytes, p, node)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            if not _CALIBRATION_STATE['last_error']:
                _emit_calibration_event('rejected', str(error))
            print(_CALIBRATION_STATE['last_error'] or f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
            return 1
    root = args.root
    manifest_bytes = (root / 'active-profile.json').read_bytes()
    p = json.loads(manifest_bytes)
    node = json.loads((root / 'node.json').read_text())
    try:
        argv, image = command(root, p, node, node['image'], cors_origin=args.cors_origin, container=args.container)
    except (RuntimeError, ValueError) as error:
        if not args.check:
            raise
        raise SystemExit(str(error))
    if args.check:
        print(json.dumps({'admitted': p['id']}))
        return
    # Metadata only; request text is never printed by this launcher.
    print(json.dumps({'profile': p['id'], 'revision': p['revision'], 'backend': p['backend'], 'image': image}), flush=True)
    proof = capture_launch(root, manifest_bytes, p, node, image, argv, args.container)
    if proof is None:
        os.execvp(argv[0], argv)
    return serve_observed(root, node, args.container, argv, proof)


if __name__ == '__main__':
    sys.exit(main())
