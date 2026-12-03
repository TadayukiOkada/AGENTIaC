#!/usr/bin/env python3
"""Exercise the local Execution and serving ledgers using synthetic faults."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import time
from uuid import uuid4

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from agentiac.execution.contracts import RunSpecV1
from agentiac.execution.coordinator import Coordinator, StageResult
from agentiac.execution.runtime import LaunchSpec, NativeRuntime, Observation
from agentiac.execution.store import ExecutionStore
from agentiac.serving.capacity import Capacity, Request, Reservation
from agentiac.serving.policy import Policy
from agentiac.state import Store

SPEC = importlib.util.spec_from_file_location('soak_ingress', CODE / 'gateway/serving_ingress.py')
ingress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ingress)

DAY = 86400
FAULTS = ('normal', 'cancel', 'restart', 'timeout', 'oom-proxy', 'packet-fragments',
          'connection-drop', 'stale-policy', 'stale-ref')
ALIASES = {'managed': 'first', 'standalone': 'first', 'suite': 'second'}
CAPS = {'fd_growth': 12, 'rss_bytes': 256 * 1024**2, 'wal_bytes': 32 * 1024**2,
        'database_bytes': 512 * 1024**2}
GOOD_STREAM = b'data: {"choices":[{"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n\r\n'


def require(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def schedule(seed):
    rng = random.Random(seed)
    while True:
        cycle = list(FAULTS)
        rng.shuffle(cycle)
        yield from cycle


def fixture_policy():
    return Policy.parse({
        'version': 1,
        'pools': {'alias-family': {'slots': 2, 'kv': 128, 'prefill': 128}},
        'endpoints': {name: {'pool': 'alias-family', 'slots': 1, 'kv': 64, 'prefill': 64}
                      for name in ('first', 'second')},
        'profiles': {name: {'endpoint': name, 'context': 64} for name in ('first', 'second')},
        'aliases': ALIASES,
        'limits': {'principal_slots': 2, 'run_slots': 1, 'session_slots': 1, 'queue_bytes': 4096,
                   'queue_items': 6, 'quantum': 8, 'max_skips': 2},
    })


def fixture_dispatch(root, bases):
    workers = {endpoint: {'base': base, 'key_env': f'A24_{endpoint.upper()}_FIXTURE',
                          'deploy_epoch': 'fixture-deploy'} for endpoint, base in bases.items()}
    routes = {alias: (bases[endpoint], 'fixture-model', {'manifest_hash': 'a' * 64})
              for alias, endpoint in ALIASES.items()}
    return ingress.Dispatch(fixture_policy(), routes, workers, root / 'epochs.json')


class DummyBackend:
    """Process observations used by the actual durable launch ledger."""

    def __init__(self):
        self.processes = {}
        self.starts = 0
        self.peak = 0
        self.exit_code = None

    def launch(self, spec, launch_id, resume_from):
        require(launch_id not in self.processes, 'duplicate native launch')
        identity = hashlib.sha256(launch_id.encode()).hexdigest()
        self.processes[launch_id] = Observation('live', identity)
        self.starts += 1
        self.peak = max(self.peak, len(self.processes))

    def inspect(self, launch_id):
        return self.processes.get(launch_id, Observation('unknown'))

    def stop(self, container_id, deadline):
        if self.exit_code is not None:
            for key, process in self.processes.items():
                if process.container_id == container_id:
                    self.processes[key] = Observation('exited', container_id, self.exit_code)


class Rehearsal:
    def __init__(self, root):
        self.root = root
        self.execution = ExecutionStore(root / 'execution.sqlite')
        self.suite = Store(root / 'suite.sqlite')
        self.ledger = root / 'native'
        self.backend = DummyBackend()
        self.native = NativeRuntime(self.ledger, self.backend, enabled=True)
        self.capacity = Capacity(fixture_policy())
        self.repository = None
        self.spec = LaunchSpec('pi', 'pin', 'policy', 'fixture-repo', 'fixture-config')
        self.faults = Counter()
        self.peak = Counter()
        self.fd_baseline = len(os.listdir('/proc/self/fd'))
        self.databases = (self.execution.path, Path(self.suite.path), self.ledger / 'launches.sqlite')

    def native_cycle(self, key, fault):
        self.backend.exit_code = None
        receipt = self.native.start(self.spec, key)
        require(receipt.state == 'live', 'native launch did not produce the fixture identity')
        starts = self.backend.starts
        if fault == 'restart':
            self.native = NativeRuntime(self.ledger, self.backend, enabled=True)
            require(self.native.start(self.spec, key) == receipt, 'native restart did not reattach')
        elif fault == 'stale-policy':
            from dataclasses import replace
            try:
                self.native.start(replace(self.spec, policy='stale-policy'), key)
            except ValueError:
                pass
            else:
                require(False, 'stale policy reused a launch')
        require(self.backend.starts == starts, 'reconciliation started a duplicate agent')
        if fault in ('cancel', 'timeout', 'connection-drop'):
            require(self.native.stop(receipt, time.monotonic() + 1).proof is None,
                    'unconfirmed native stop yielded proof')
        self.backend.exit_code = {'oom-proxy': 137, 'timeout': 124, 'cancel': 143}.get(fault, 0)
        proof = self.native.stop(receipt, time.monotonic() + 1)
        require(proof.proof == 'exited' and proof.result.exit_code == self.backend.exit_code,
                'native stop did not reconcile its exact process identity')
        del self.backend.processes[receipt.launch_id]

    def execution_cycle(self, fault):
        config = RunSpecV1('fixture-repo', 'a' * 40, 'serial', 'fixture-goal', 'workspace_write', 60)
        run = self.execution.submit(config, actor='example', request_id=str(uuid4()),
                                    profile_digest='b' * 64, policy_rev='policy')
        seen = set()

        def stage(role, attempt, candidate, deadline):
            require(role not in seen, 'a serial agent step launched twice')
            seen.add(role)
            if role == 'executor' and fault == 'connection-drop':
                return StageResult(None)
            if role == 'executor':
                self.native_cycle(attempt.start_key, fault)
                return StageResult(True, 'c' * 64)
            if role in ('verifier', 'reviewer'):
                require(candidate == 'c' * 64, 'candidate changed between executor and review')
            return StageResult(True)

        coordinator = Coordinator(self.execution, self.root / 'coordinator.lock', stage,
                                  lambda key: StageResult(True, 'c' * 64))
        if fault == 'cancel':
            self.execution.cancel(run.run_id, run.revision, actor='example', request_id=str(uuid4()))
            require(coordinator.run(run.run_id).state == 'cancelled' and not seen, 'cancel dispatched an agent')
            # Separately exercise an already-running native process that lacks stop proof.
            self.native_cycle(str(uuid4()), fault)
            return
        result = coordinator.run(run.run_id)
        if fault == 'connection-drop':
            require(result.state == 'needs_attention', 'unknown executor outcome was accepted')
            _, session = self.execution.latest_attempt(run.run_id, 1, 'executor')
            require(self.execution.lease(session.session_id).writer_active, 'unknown outcome released writer')
            self.peak['tainted_writer_leases'] = max(self.peak['tainted_writer_leases'], 1)
            require(coordinator.run(run.run_id, resume=True).state == 'succeeded', 'explicit recovery failed')
        else:
            require(result.state == 'succeeded', 'serial fixture run did not settle')
        if fault == 'stale-ref':
            self.stale_ref(run.run_id)
        require(self.execution.task_artifact(run.run_id, 'executor') == 'c' * 64, 'candidate receipt is absent')

    def stale_ref(self, run_id):
        from agentiac.execution.contracts import Conflict
        from agentiac.execution.workspaces import WorkspaceManager

        repo = self.root / 'checkout'
        git = WorkspaceManager._git
        if self.repository is None:
            repo.mkdir(mode=0o700)
            git(repo, 'init', '--quiet')
            git(repo, 'commit', '--quiet', '--allow-empty', '-m', 'fixture')
            self.repository = git(repo, 'rev-parse', 'HEAD').stdout.decode().strip()
        manager = WorkspaceManager(self.root / 'integration', repo, run_id, self.repository)
        intent = manager.intent(self.repository)
        git(repo, 'update-ref', manager.ref, self.repository, intent.old_commit)
        try:
            manager.intent(intent.new_commit)
        except Conflict:
            pass
        else:
            require(False, 'changed Git ref was accepted against a stale baseline')
        require(manager.current() == self.repository, 'stale intent changed the competing ref')
        git(repo, 'update-ref', '-d', manager.ref, self.repository)

    def serving_cycle(self, index, fault):
        capacity = self.capacity
        epochs = {'first': 'first-epoch', 'second': 'second-epoch'}
        key_file = self.root / 'fixture-managed-key'
        if not key_file.exists():
            key_file.touch(mode=0o600)
            key_file.write_text('fixture-only-key-' + 'x' * 32)
        workers = {endpoint: ingress._FRONT.ManagedRequests(
            {'managed_epoch': 'fixture-deploy', 'managed_key_file': str(key_file)}, 'fixture-backend')
            for endpoint in epochs}
        for endpoint, worker in workers.items():
            worker.closed = False
            epochs[endpoint] = worker.epoch.decode()
            ticket = capacity.begin_cold_load(endpoint, 'fixture-deploy', 'fixture-model')
            require(ticket and capacity.begin_cold_load(endpoint, 'fixture-deploy', 'fixture-model') is None,
                    'duplicate physical load was admitted')
            require(capacity.finish_cold_load(endpoint, ticket), 'load owner was lost')
        self.peak['physical_instances'] = max(self.peak['physical_instances'], len(workers))
        case = self.suite.register({'suite': 'fixture', 'case': index, 'alias': 'suite'})
        owner, attempt = self.suite.claim(case)
        require(self.suite.claim(case) is None, 'duplicate Suite writer')
        requests = {}
        for alias in ALIASES:
            request_id = f'{index}-{alias}'
            requests[alias] = request_id
            verdict = capacity.submit(Request(request_id, alias, f'example-{alias}', 'run', 'session',
                                               8, time.monotonic() + 30, 8, 4))
            require(verdict.state == 'queued', 'fixture request was rejected')
        self.peak['queue_items'] = max(self.peak['queue_items'], len(capacity.snapshot()['queued']))
        self.peak['queue_bytes'] = max(self.peak['queue_bytes'], capacity.snapshot()['queue_bytes'])
        active = [capacity.reserve(epochs), capacity.reserve(epochs)]
        require(all(isinstance(item, Reservation) for item in active)
                and len({item.endpoint for item in active}) == 2
                and capacity.reserve(epochs).state == 'waiting', 'shared alias or endpoint limit was bypassed')
        self.peak['requests'] = max(self.peak['requests'], len(active))
        for slot, reservation in enumerate(active):
            worker = workers[reservation.endpoint]
            key = reservation.request_id.encode()
            expiry = int(time.time()) + 30
            require(worker.reserve(key, expiry, worker.epoch) is None
                    and worker.reserve(key, expiry, worker.epoch) == 409
                    and worker.reserve(b'overflow', expiry, worker.epoch) == 429, 'worker request fence failed')
            stream = ingress.TerminalEvents('/v1/chat/completions')
            broken = slot == 0 and fault in ('timeout', 'connection-drop', 'oom-proxy')
            data = GOOD_STREAM[:-6] if broken else GOOD_STREAM
            width = 1 if broken or fault == 'packet-fragments' else len(data)
            for offset in range(0, len(data), width):
                stream.feed(data[offset:offset + width])
            require(stream.complete() is not broken, 'transport terminal classification changed')
            worker.records[key]['state'] = 'uncertain' if broken else 'complete'
            result = ingress.settle_reservation(capacity, reservation, {'managed': worker.status(key)})
            if broken:
                require(result.state == 'uncertain'
                        and capacity.finalize(reservation.request_id, reservation.generation).state == 'uncertain'
                        and capacity.reserve(epochs).state == 'waiting', 'uncertain serving capacity was released')
                self.peak['tainted_request_leases'] = max(self.peak['tainted_request_leases'], 1)
                worker.rotate()
                result = ingress.settle_reservation(capacity, reservation, {'managed': worker.status(key)})
                require(result.state == 'stopped', 'rotated stop proof did not release capacity')
                epochs[reservation.endpoint] = worker.epoch.decode()
            else:
                require(result.state == 'complete', 'valid receipt did not release capacity')
        last = capacity.reserve(epochs)
        require(isinstance(last, Reservation) and last.request_id in requests.values(), 'queued alias never drained')
        capacity.finalize(last.request_id, last.generation)
        require(not capacity.snapshot()['usage'] and not capacity.snapshot()['queued'], 'fixture request capacity leaked')
        self.suite.finish(case, owner, attempt, True, {'fixture': True})

    def exercise(self, index, fault):
        self.execution_cycle(fault)
        self.serving_cycle(index, fault)
        self.faults[fault] += 1

    def sample(self):
        active_writers = checkpoint_pages = 0
        ledger_bytes = wal_bytes = 0
        for path in self.databases:
            if not path.exists():
                continue
            wal = Path(str(path) + '-wal')
            if wal.exists():
                wal_bytes += wal.stat().st_size
            with closing(sqlite3.connect(path, timeout=5)) as db:
                if path == self.execution.path:
                    active_writers = db.execute('SELECT count(*) FROM writer_leases WHERE writer_active=1').fetchone()[0]
                busy, pages, checkpointed = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
                require(not busy and pages == checkpointed, 'WAL checkpoint failed')
                checkpoint_pages += db.execute('PRAGMA page_count').fetchone()[0]
            ledger_bytes += path.stat().st_size
        rss = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
                       if line.startswith('VmRSS:'))) * 1024
        metrics = {'database_bytes': ledger_bytes, 'wal_bytes': wal_bytes, 'rss_bytes': rss,
                   'fd_growth': max(0, len(os.listdir('/proc/self/fd')) - self.fd_baseline)}
        for name, value in metrics.items():
            self.peak[name] = max(self.peak[name], value)
            require(value <= CAPS[name], f'fixture resource bound exceeded: {name}')
        capacity = self.capacity.snapshot()
        outstanding = len(capacity['queued']) + sum(
            row.state in ('active', 'uncertain') for row in capacity['reservations'].values())
        require(active_writers == 0 and not self.backend.processes and outstanding == 0,
                'fixture retained work after settlement')
        return {**{f'peak_{name}': value for name, value in self.peak.items()},
                'peak_agents': self.backend.peak, 'active_writer_leases': active_writers,
                'outstanding_requests': outstanding, 'checkpoint_pages': checkpoint_pages}


def run(root, duration, seed, *, interval=4, publish=None):
    if duration <= 0 or interval <= 0:
        raise ValueError('duration and interval must be positive')
    rig = Rehearsal(root)
    harness_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    last_sample = {}
    start = time.monotonic()
    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    samples = 0
    index = 0

    def report(state, sample):
        elapsed = time.monotonic() - start
        soak_state = 'short-fixture'
        if duration >= DAY:
            soak_state = 'day-long-fixture' if state == 'complete' and elapsed >= DAY else 'pending-day-long-fixture'
        return {'schema_version': 1, 'scope': 'isolated-fixture', 'state': state, 'seed': seed,
                'harness_sha256': harness_sha256, 'interval_s': interval,
                'started_at': started_at, 'elapsed_s': round(elapsed, 3), 'requested_duration_s': duration,
                'iterations': index, 'samples': samples, 'faults': dict(sorted(rig.faults.items())),
                'soak': soak_state, 'release_gate': 'operator-evidence-required',
                'fixture_limits': CAPS, 'observed': sample}

    if publish:
        publish(report('running', {}))
    try:
        with ExitStack() as connections:
            for fault in schedule(seed):
                if index and time.monotonic() - start >= duration:
                    break
                rig.exercise(index, fault)
                if index == 0:
                    for path in rig.databases:
                        db = connections.enter_context(closing(sqlite3.connect(path)))
                        db.execute('SELECT count(*) FROM sqlite_master').fetchone()
                index += 1
                if index == 1 or index % 16 == 0:
                    last_sample = rig.sample()
                    samples += 1
                    if publish:
                        publish(report('running', last_sample))
                remaining = start + duration - time.monotonic()
                if remaining > 0:
                    time.sleep(min(interval, remaining))
            samples += 1
            result = report('complete', rig.sample())
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        if publish:
            publish(report('failed', last_sample))
        raise
    if publish:
        publish(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', action='store_true', required=True)
    parser.add_argument('--duration-s', type=int, default=DAY)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.duration_s <= 0:
        parser.error('--duration-s must be positive')
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or output.resolve() != output:
        parser.error('output must be a fresh local report path')
    os.close(os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))

    def publish(result):
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, delete=False) as stream:
            stage = Path(stream.name)
            try:
                json.dump(result, stream, sort_keys=True, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(stage, output)
            finally:
                stage.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix='agentiac-soak-') as directory:
        result = run(Path(directory), args.duration_s, args.seed, publish=publish)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
