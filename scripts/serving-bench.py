#!/usr/bin/env python3
"""Measure a disposable loopback serving fixture with a repeatable cohort."""
import argparse
from contextlib import contextmanager
import fcntl
import hmac
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
from threading import Event
import time
import urllib.request
from urllib.parse import urlsplit

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from agentiac.serving.drivers import finite, natural, parallel_evidence, parse_observation, sha256  # noqa: E402

SCHEMA = 1
MAX_PAYLOAD = 2**20
MAX_COHORT_SECONDS = 3600
ENGINES = {'llama.cpp', 'vllm', 'ollama', 'strata', 'infernix'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Cohort:
    seed: int
    repetitions: int
    contexts: tuple[int, ...]
    temperatures: tuple[str, ...]
    workloads: tuple[str, ...]
    sample_s: float
    duration_s: float
    startup_s: float | None = None

    @classmethod
    def parse(cls, value):
        configuration = cls(value['seed'], value['repetitions'], tuple(value['contexts']),
                            tuple(value['temperatures']), tuple(value['workloads']),
                            value.get('sample_s', 0.05), value.get('duration_s', 60), value.get('startup_s'))
        if (not 0 <= natural(configuration.seed) <= 2**32 - 1
                or not 1 <= natural(configuration.repetitions) <= 10
                or not configuration.contexts or len(configuration.contexts) > 8
                or any(not 1 <= natural(n) <= 131072 for n in configuration.contexts)
                or not configuration.temperatures or set(configuration.temperatures) - {'cold', 'warm'}
                or not configuration.workloads or set(configuration.workloads) - {'uniform', 'mixed'}
                or (configuration.startup_s is not None and not 0 < finite(configuration.startup_s) <= 300)
                or not 0.01 <= finite(configuration.sample_s) <= finite(configuration.duration_s) <= 120):
            raise ValueError('invalid fixture cohort bounds')
        for values in (configuration.contexts, configuration.temperatures, configuration.workloads):
            if len(set(values)) != len(values):
                raise ValueError('duplicate cohort bucket')
        return configuration


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Fixture:
    def __init__(self, endpoint):
        parsed = urlsplit(endpoint)
        if (parsed.scheme != 'http' or not parsed.hostname or not parsed.port or parsed.username or parsed.password
                or parsed.path not in ('', '/') or parsed.query or parsed.fragment
                or not ipaddress.ip_address(parsed.hostname).is_loopback):
            raise ValueError('endpoint must be a disposable numeric HTTP loopback origin')
        self.origin = endpoint.rstrip('/')
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def call(self, path, payload=None, timeout=5):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.origin + '/serving-fixture/v1/' + path, data=data,
                                         headers={'Content-Type': 'application/json'})
        with self.client.open(request, timeout=timeout) as response:
            raw = response.read(MAX_PAYLOAD + 1)
        if len(raw) > MAX_PAYLOAD:
            raise ValueError('fixture response exceeded size limit')
        return json.loads(raw)

    def describe(self):
        report = self.call('describe')
        if report.get('fixture') != 'agentiac-serving-v1' or report.get('engine') not in ENGINES:
            raise ValueError('endpoint did not assert the isolated fixture contract')
        return {'engine': report['engine'], 'build_digest': sha256(report['build_digest']),
                'fixture': report['fixture']}

    def reset(self, block, timeout):
        self.call('reset', block, timeout)

    def observe(self, timeout):
        return self.call('observe', timeout=timeout)

    def request(self, payload, timeout):
        return self.call('request', payload, timeout)


def available_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


class CalibratedReference:
    """Guard each block and request, with an expiry enforced by the owned child."""
    endpoint = 'cpu-reference'

    def __init__(self, reference, permit, credential, *, clock=time.time, memory=available_memory):
        self.reference, self.permit, self.credential = reference, permit, credential
        self.clock, self.memory = clock, memory
        self.endpoint = getattr(reference, 'endpoint', self.endpoint)
        self.concurrency = 0

    def describe(self):
        return self.reference.describe()

    def check(self, concurrency):
        if not self.permit.allowed(self.credential, endpoint=self.endpoint,
                                   profile_digest=self.describe().get('profile_digest') or digest(self.describe()),
                                   concurrency=concurrency,
                                   available_bytes=self.memory() if self.endpoint == 'cpu-reference'
                                   else self.permit.memory_floor_bytes, now=self.clock()):
            raise ValueError('benchmark is outside its calibration permit')

    def reset(self, block, timeout):
        self.check(block['concurrency'])
        self.concurrency = block['concurrency']
        self.reference.permit_expires_at = self.permit.expires_at
        return self.reference.reset(block, min(timeout, self.permit.expires_at - self.clock()))

    def observe(self, timeout):
        self.check(self.concurrency)
        return self.reference.observe(timeout)

    def request(self, payload, timeout):
        self.check(self.concurrency)
        result = self.reference.request(payload, min(timeout, self.permit.expires_at - self.clock()))
        self.check(self.concurrency)
        return result


# Set the parent-death signal before entering timeout, which independently
# terminates a disposable server when its approved wall-clock lease runs out.
_CHILD = """
import ctypes
import os
import signal
import sys
parent = int(sys.argv[1])
prctl = ctypes.CDLL(None, use_errno=True).prctl
if prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
    sys.exit(1)
os.execvp(sys.argv[2], sys.argv[2:])
"""


class Reference:
    """Own a CPU-only llama.cpp process on a disposable loopback port."""
    def __init__(self, binary, model, revision, model_digest):
        from agentiac.load_receipt import file_digest

        if not re.fullmatch('[a-f0-9]{40}', revision):
            raise ValueError('reference revision must be a full Git object ID')
        self.binary, self.model = binary.resolve(strict=True), model.resolve(strict=True)
        if file_digest(self.model) != sha256(model_digest):
            raise ValueError('reference model checksum differs')
        # Do not pass inherited LLAMA_ARG_* settings into a controlled experiment.
        self.env = {key: os.environ[key] for key in ('PATH', 'LD_LIBRARY_PATH', 'LANG', 'LC_ALL')
                    if key in os.environ}
        version = subprocess.run([str(self.binary), '--version'], env=self.env, timeout=10,
                                 capture_output=True, text=True, check=True)
        if not re.search(r'\b' + revision[:7] + r'[a-f0-9]*\b', version.stdout + version.stderr):
            raise ValueError('reference binary does not identify the required revision')
        self.info = {'engine': 'llama.cpp', 'build_digest': file_digest(self.binary),
                     'engine_revision': revision, 'model_digest': model_digest, 'fixture': 'local-cpu-reference'}
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.process = None
        self.loads = 0
        self.origin = None
        self.permit_expires_at = None
        self.permit_lock_fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def describe(self):
        return self.info

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait()
            self.process = None

    def _open(self, path, timeout, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.origin + path, data=data,
                                         headers={'Content-Type': 'application/json',
                                                  'Authorization': 'Bearer ' + self.key})
        return self.client.open(request, timeout=timeout)

    def _get(self, path, timeout):
        with self._open(path, timeout) as response:
            data = response.read(MAX_PAYLOAD + 1)
        if len(data) > MAX_PAYLOAD:
            raise ValueError('reference response exceeded size limit')
        return json.loads(data)

    def reset(self, block, timeout):
        self.close()
        if block['concurrency'] > 1 and self.permit_expires_at is None:
            raise ValueError('parallel CPU reference runs require a calibration permit')
        if block['context'] > 4096:
            raise ValueError('CPU reference context is capped at 4096 tokens')
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        self.origin = f'http://127.0.0.1:{port}'
        self.key = secrets.token_hex(24)
        # A single worker process, fixed CPU threads and no GPU layers.
        args = [str(self.binary), '-m', str(self.model), '--host', '127.0.0.1', '--port', str(port),
                '--api-key', self.key, '--no-ui', '--parallel', str(block['concurrency']),
                '--ctx-size', str((block['context'] + 128) * block['concurrency']),
                '--n-gpu-layers', '0', '--threads', '2', '--threads-batch', '2']
        if self.permit_expires_at is not None:
            remaining = self.permit_expires_at - time.time()
            if remaining <= 0:
                raise ValueError('calibration permit expired before launch')
            args = [sys.executable, '-c', _CHILD, str(os.getpid()), 'timeout', '--foreground',
                    '--kill-after=1s', f'{remaining:.6f}s', *args]
        self.process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.env,
                                        pass_fds=() if self.permit_lock_fd is None else (self.permit_lock_fd,),
                                        start_new_session=True)
        self.loads += 1
        self.generation = digest({'nonce': secrets.token_hex(16), 'loads': self.loads, 'build': self.info})
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ValueError('reference server failed to start')
            try:
                if self._get('/health', min(1, timeout)).get('status') == 'ok':
                    # Verify this is the server we spawned using its random API key.
                    self._get('/slots', min(1, timeout))
                    if block['temperature'] == 'warm':
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError('reference warmup exceeded its budget')
                        self.request({'context': block['context'], 'seed': block['seed'], 'index': 0}, remaining)
                    return
            except OSError:
                time.sleep(0.03)
        raise TimeoutError('reference server never became ready')

    def observe(self, timeout):
        if self.process.poll() is not None:
            raise ValueError('reference server exited')
        slots = self._get('/slots', timeout)
        ram = None
        pid = self.process.pid
        if self.permit_expires_at is not None:
            children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
            if len(children) != 1:
                raise ValueError('calibration server process could not be identified')
            pid = int(children[0])
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                ram = int(line.split()[1]) * 1024
                break
        return {'time_s': time.monotonic(), 'slots': slots, 'generation': self.generation,
                'loads': self.loads, 'ram_bytes': ram, 'vram_bytes': 0}

    def request(self, payload, timeout):
        started = time.monotonic()
        first, terminal = None, None
        rng = random.Random(payload['seed'])
        prompt = [rng.randrange(4, 100) for _ in range(payload['context'])]
        request = {'prompt': prompt, 'seed': payload['seed'], 'n_predict': 96,
                   'temperature': 0, 'stream': True, 'ignore_eos': True, 'cache_prompt': False}
        with self._open('/completion', timeout, request) as response:
            while line := response.readline(MAX_PAYLOAD + 1):
                if len(line) > MAX_PAYLOAD or time.monotonic() - started > timeout:
                    raise TimeoutError('reference stream exceeded its budget')
                if not line.startswith(b'data: '):
                    continue
                event = json.loads(line[6:])
                if event.get('content') and first is None:
                    first = time.monotonic() - started
                if event.get('stop') is True:
                    terminal = event.get('timings')
                    break
        if terminal is None:
            raise ValueError('reference stream did not carry terminal timings')
        return {'state': 'complete', 'decode_tokens': terminal['predicted_n'],
                'ttft_s': first, 'latency_s': time.monotonic() - started, 'queue_s': None,
                'prefill_tok_s': terminal.get('prompt_per_second'), 'decode_tok_s': terminal.get('predicted_per_second')}


def percentile(values, fraction=0.95):
    if not values:
        return None
    return round(sorted(values)[math.ceil(len(values) * fraction) - 1], 6)


def _metrics(cases, observations, elapsed):
    def stat(key):
        values = [finite(case[key]) for case in cases if case.get(key) is not None]
        return {'median': round(statistics.median(values), 6) if values else None,
                'p95': percentile(values), 'n': len(values)}

    def peak(key):
        return max((getattr(row, key) for row in observations if getattr(row, key) is not None), default=None)

    return {'ttft_s': stat('ttft_s'), 'queue_s': stat('queue_s'), 'latency_s': stat('latency_s'),
            'prefill_tok_s': stat('prefill_tok_s'), 'decode_tok_s': stat('decode_tok_s'),
            'ram_peak_bytes': peak('ram_bytes'), 'vram_peak_bytes': peak('vram_bytes'),
            'elapsed_s': round(elapsed, 6),
            'total_decode_tok_s': round(sum(natural(case['decode_tokens']) for case in cases)
                                        / elapsed, 6) if elapsed and cases else None}


def measure(fixture, engine, cohort, block, *, clock=time.monotonic):
    fixture.reset(block, cohort.startup_s if cohort.startup_s is not None else cohort.duration_s)
    stop = Event()
    start_requests = Event()
    observations = []
    observation_error = None

    def sample():
        nonlocal observation_error
        try:
            while not stop.is_set():
                observations.append(parse_observation(engine, fixture.observe(min(5, cohort.duration_s))))
                start_requests.set()
                stop.wait(cohort.sample_s)
        except (OSError, ValueError, KeyError, TypeError) as error:
            observation_error = type(error).__name__
        finally:
            start_requests.set()

    def run(index):
        start_requests.wait()
        context = block['context']
        if block['workload'] == 'mixed' and index % 2:
            context = max(1, context // 4)
        return fixture.request({'context': context, 'seed': (block['seed'] + index) % 2**32,
                                'index': index}, cohort.duration_s)

    started = clock()
    cases, failures = [], []
    with ThreadPoolExecutor(max_workers=block['concurrency'] + 1) as pool:
        observer = pool.submit(sample)
        requests = [pool.submit(run, index) for index in range(block['concurrency'])]
        try:
            for request in requests:
                try:
                    case = request.result()
                    natural(case['decode_tokens'])
                    if case.get('state') != 'complete':
                        raise ValueError('fixture did not complete a request')
                    _metrics([case], (), 1)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    failures.append(type(error).__name__)
                else:
                    cases.append(case)
        finally:
            stop.set()
            observer.result()
    elapsed = clock() - started
    proof = parallel_evidence(observations)
    if failures or observation_error or elapsed > cohort.duration_s:
        proof.update(state='unknown', reason='measurement incomplete', decode_overlap_intervals=[])
    return {**block, 'completed': len(cases), 'errors': failures,
            'observation_error': observation_error, 'parallel': proof,
            'stats': _metrics(cases, observations, elapsed)}


def benchmark(fixture, cohort, concurrency, *, clock=time.monotonic):
    if not concurrency or any(type(n) is not int or n not in (1, 2, 4) for n in concurrency):
        raise ValueError('concurrency must select from 1, 2, 4')
    if len(set(concurrency)) != len(concurrency):
        raise ValueError('duplicate concurrency level')
    info = fixture.describe()
    rng = random.Random(cohort.seed)
    workloads = [{'context': c, 'temperature': t, 'workload': w,
                  'repetition': repetition, 'seed': rng.randrange(2**32)}
                 for repetition in range(cohort.repetitions)
                 for c in cohort.contexts for t in cohort.temperatures for w in cohort.workloads]
    blocks = [dict(workload, concurrency=n) for workload in workloads for n in sorted(concurrency)]
    block_budget = cohort.duration_s + (cohort.startup_s or 0)
    if len(blocks) * block_budget > MAX_COHORT_SECONDS:
        raise ValueError('cohort upper duration exceeds one hour')
    rng.shuffle(blocks)
    params = {**cohort.__dict__, 'concurrency': sorted(concurrency), 'prompt_seed_policy': 'matched-workload-v1'}
    if params['startup_s'] is None:
        del params['startup_s']
    report = {'schema_version': SCHEMA, 'capability': info, 'cohort_digest': digest(params),
              'cohort': params,
              'results': [measure(fixture, info['engine'], cohort, block, clock=clock) for block in blocks]}
    report['evidence_digest'] = digest(report)
    return report


@contextmanager
def calibration_lock(store, endpoint):
    path = store.directory / f'calibrate-{endpoint}.lock'
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('dedicated calibration endpoint is already in use') from error
        yield fd
    finally:
        os.close(fd)


class RemoteReference(Reference):
    """Observe a dedicated worker over a temporary authenticated SSH channel."""
    def __init__(self, endpoint, permit, credential):
        import borrow

        self.borrow = borrow
        self.endpoint = endpoint
        self.permit = permit
        self.credential = credential
        host, claim = borrow.calibration_host(endpoint, permit)
        target = borrow.calibration_target(endpoint, host, claim, permit)
        self.claim_revision = claim['claimed_at']
        self.info = {'engine': target['engine'], 'build_digest': target['build_digest'],
                     'profile_digest': permit.profile_digest, 'claim_revision': self.claim_revision,
                     'fixture': 'dedicated-ssh-reference'}
        self.model = target.get('model')
        self.key = credential
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.process = None
        self.session = None
        self.loads = 0
        self.read_context = claim.get('context')

    def infernix_metrics(self, timeout):
        keys = {'engine_ready', 'max_concurrency', 'requests_running', 'decode_rounds_total', 'decode_row_rounds_total'}
        metrics = {}
        with self._open('/metrics', timeout) as response:
            raw = response.read(MAX_PAYLOAD + 1)
        if len(raw) > MAX_PAYLOAD:
            raise ValueError('Infernix metrics exceeded size limit')
        for line in raw.decode().splitlines():
            match = re.fullmatch(r'infernix_([a-z_]+)\s+([0-9]+)(?:\.0+)?\s*', line)
            if match and match[1] in keys:
                if match[1] in metrics:
                    raise ValueError('duplicate Infernix counter')
                metrics[match[1]] = int(match[2])
        return metrics

    def close(self):
        session, self.session = self.session, None
        if session is not None:
            session.__exit__(None, None, None)
        self.process = None

    def reset(self, block, timeout):
        self.close()
        input_budget = 2 * block['context'] + 192 if self.model else block['context'] + 96
        if self.read_context is not None and input_budget > self.read_context:
            raise ValueError('benchmark context exceeds the dedicated worker claim')
        self.concurrency = block['concurrency']
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        self.origin = f'http://127.0.0.1:{port}'
        session = self.borrow.calibration_session(self.endpoint, self.permit, self.credential,
                                                   block['concurrency'], port, self.claim_revision)
        self.process = session.__enter__()
        self.session = session
        self.loads += 1
        self.generation = digest({'nonce': secrets.token_hex(16), 'loads': self.loads, 'build': self.info})
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ValueError('dedicated worker exited before calibration readiness')
            try:
                probe_timeout = min(1, deadline - time.monotonic())
                if probe_timeout <= 0:
                    break
                if self.model:
                    metrics = self.infernix_metrics(probe_timeout)
                    ready = metrics.get('engine_ready') == 1
                    capacity = metrics.get('max_concurrency')
                else:
                    ready = self._get('/health', probe_timeout).get('status') == 'ok'
                    capacity = len(self._get('/slots', probe_timeout)) if ready else None
                if ready:
                    if capacity != self.concurrency:
                        raise ValueError('worker concurrency differs from the approved block')
                    if block['temperature'] == 'warm':
                        self.request({'context': block['context'], 'seed': block['seed'], 'index': 0},
                                     max(0.01, deadline - time.monotonic()))
                    return
            except OSError:
                time.sleep(0.05)
        raise TimeoutError('dedicated worker never became ready')

    def observe(self, timeout):
        if self.process.poll() is not None:
            raise ValueError('dedicated worker SSH channel exited')
        if self.model:
            metrics = self.infernix_metrics(timeout)
            if metrics.get('engine_ready') != 1 or metrics.get('max_concurrency') != self.concurrency:
                raise ValueError('Infernix readiness or capacity changed during the block')
            counters = {'metrics': metrics}
        else:
            counters = {'slots': self._get('/slots', timeout)}
        return {'time_s': time.monotonic(), **counters, 'generation': self.generation,
                'loads': self.loads, 'ram_bytes': None, 'vram_bytes': None}

    def request(self, payload, timeout):
        if not self.model:
            return super().request(payload, timeout)
        rng = random.Random(payload['seed'])
        numbers = ' '.join(str(rng.randrange(10, 100)) for _ in range(payload['context']))
        request = {'model': self.model, 'temperature': 0, 'seed': payload['seed'], 'max_tokens': 96,
                   'stream': True, 'stream_options': {'include_usage': True},
                   'chat_template_kwargs': {'enable_thinking': False},
                   'messages': [{'role': 'user', 'content': f'Data: {numbers}\nList integers from 1 to 200.'}]}
        started = time.monotonic()
        first, tokens, reason = None, None, None
        completed = False
        with self._open('/v1/chat/completions', timeout, request) as response:
            while line := response.readline(MAX_PAYLOAD + 1):
                elapsed = time.monotonic() - started
                if len(line) > MAX_PAYLOAD or elapsed > timeout:
                    raise TimeoutError('Infernix stream exceeded its budget')
                if not line.startswith(b'data: '):
                    continue
                if line[6:].strip() == b'[DONE]':
                    completed = True
                    break
                event = json.loads(line[6:])
                usage = event.get('usage')
                if usage:
                    tokens = natural(usage['completion_tokens'])
                for choice in event.get('choices', ()):
                    delta = choice.get('delta') or {}
                    if first is None and (delta.get('content') or delta.get('reasoning_content')):
                        first = elapsed
                    reason = choice.get('finish_reason') or reason
        if not completed or not tokens or first is None or reason not in ('stop', 'length'):
            raise ValueError('Infernix stream did not carry a complete result and token count')
        latency = time.monotonic() - started
        return {'state': 'complete', 'decode_tokens': tokens, 'ttft_s': first, 'latency_s': latency,
                'queue_s': None, 'prefill_tok_s': None, 'decode_tok_s': None}


def run_permitted(reference, permit, credential, store, cohort, concurrency):
    local = CalibratedReference(reference, permit, credential)
    local.check(max(concurrency))
    with calibration_lock(store, local.endpoint) as lock:
        reference.permit_lock_fd = lock
        started = time.time()
        if reference.describe()['engine'] == 'infernix':
            blocks = (len(cohort.contexts) * len(cohort.temperatures) * len(cohort.workloads)
                      * cohort.repetitions * len(concurrency))
            # Allow the SSH cleanup waits after each block as well as startup and measurement.
            block_budget = (cohort.startup_s or cohort.duration_s) + cohort.duration_s + 10
            if blocks * block_budget >= permit.expires_at - started:
                raise ValueError('Infernix cohort does not fit the remaining permit window')
        try:
            report = benchmark(local, cohort, concurrency)
            local.check(max(concurrency))
        finally:
            reference.close()
    report['calibration'] = {'permit_digest': permit.digest, 'endpoint': local.endpoint,
                             'profile_digest': permit.profile_digest,
                             'started_at': started, 'finished_at': time.time()}
    report.pop('evidence_digest')
    report['evidence_digest'] = digest(report)
    report['calibration_signature'] = hmac.new(
        credential.encode(), report['evidence_digest'].encode(), hashlib.sha256).hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--endpoint')
    source.add_argument('--reference-binary', type=Path)
    source.add_argument('--remote-worker', help='explicitly dedicated and claimed calibration worker')
    parser.add_argument('--reference-model', type=Path)
    parser.add_argument('--reference-revision')
    parser.add_argument('--reference-model-sha256')
    parser.add_argument('--permit-digest', help='issued Site ledger permit for calibration')
    parser.add_argument('--concurrency', default='1,2,4')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        cohort = Cohort.parse(json.loads(args.config.read_text()))
        concurrency = tuple(int(n) for n in args.concurrency.split(','))
        if args.permit_digest:
            from agentiac import mutation, paths
            from agentiac.operations.plan_store import PlanStore

            root = paths.root()
            state_root = mutation.state_root(root)
            if args.remote_worker and state_root.resolve() != root:
                raise ValueError('remote calibration requires the Site ledger')
            store = PlanStore(state_root)
            permit = store.calibration_permit(args.permit_digest)
            credential = os.environ.get('AGENTIAC_CALIBRATION_KEY')
        if args.remote_worker:
            if not args.permit_digest or os.environ.get('AGENTIAC_CALIBRATION_REMOTE') != '1':
                raise ValueError('remote calibration requires an issued permit and explicit remote activation')
            if not permit.allowed(credential, endpoint=args.remote_worker, profile_digest=permit.profile_digest,
                                  concurrency=max(concurrency), available_bytes=permit.memory_floor_bytes,
                                  now=time.time()):
                raise ValueError('remote calibration is outside the permit')
            with RemoteReference(args.remote_worker, permit, credential) as reference:
                if reference.model and (len(concurrency) != 2 or set(concurrency) != {1, 2}):
                    raise ValueError('Infernix calibration requires a paired cap-1 and cap-2 cohort')
                report = run_permitted(reference, permit, credential, store, cohort, concurrency)
        elif args.reference_binary:
            if not all((args.reference_model, args.reference_revision, args.reference_model_sha256)):
                raise ValueError('reference run requires a model, revision and model SHA-256')
            with Reference(args.reference_binary, args.reference_model,
                           args.reference_revision, args.reference_model_sha256) as reference:
                report = (run_permitted(reference, permit, credential, store, cohort, concurrency)
                          if args.permit_digest else benchmark(reference, cohort, concurrency))
        else:
            if args.permit_digest:
                raise ValueError('permits require an owned reference process')
            report = benchmark(Fixture(args.endpoint), cohort, concurrency)
        with args.out.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(2, f'serving benchmark failed: {error}\n')


if __name__ == '__main__':
    main()
