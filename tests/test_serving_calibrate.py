"""Ledger-backed calibration, credential isolation, expiry and reviewed adoption."""
import hashlib
import hmac
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agentiac.operations.plan import AdoptionPlan, CalibrationPlan
from agentiac.operations.plan_store import PlanStore
from test_serving_bench import FixtureAPI, bench

KEY = 'fixture-calibration-dedicated-key'
PROFILE = bench.digest(FixtureAPI().describe())


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.now = 100
        self.store = PlanStore(Path(directory.name), clock=lambda: self.now)
        self.plan = CalibrationPlan('cpu-reference', PROFILE, 30, 2, 1024,
                                    hashlib.sha256(KEY.encode()).hexdigest())
        self.store.prepare_calibration(self.plan)

    def issue(self):
        self.store.approve(self.plan.digest, actor='owner', expires_at=120)
        return self.store.apply(self.plan.digest)

    def test_permit_requires_approval_and_does_not_extend_on_repeat(self):
        with self.assertRaises(ValueError):
            self.store.calibration_permit(self.plan.digest)
        issued = self.issue()
        self.assertEqual(issued['permit'], {'issued_at': 100, 'expires_at': 120})
        self.now = 119
        self.assertEqual(issued, self.store.apply(self.plan.digest))
        self.now = 121
        self.assertEqual(issued, self.store.apply(self.plan.digest))

    def test_separate_credential_profile_memory_and_expiry(self):
        self.issue()
        permit = self.store.calibration_permit(self.plan.digest)
        base = {'endpoint': 'cpu-reference', 'profile_digest': PROFILE, 'concurrency': 2,
                'available_bytes': 1024, 'now': 110}
        self.assertTrue(permit.allowed(KEY, **base))
        self.assertFalse(permit.allowed('normal-user', **base))
        for changes in ({'endpoint': 'production'}, {'profile_digest': 'a' * 64}, {'concurrency': 4},
                        {'available_bytes': 1023}, {'now': 120}, {'now': 99}):
            self.assertFalse(permit.allowed(KEY, **{**base, **changes}))

    def test_reference_guards_each_request_and_stops_at_expiry(self):
        self.issue()
        fake = FixtureAPI()
        guard = bench.CalibratedReference(fake, self.store.calibration_permit(self.plan.digest),
                                         KEY, clock=lambda: self.now, memory=lambda: 1024)
        guard.reset({'concurrency': 2}, 30)
        self.assertEqual(fake.permit_expires_at, 120)
        self.now = 120
        with self.assertRaisesRegex(ValueError, 'outside'):
            guard.request({}, 1)
        self.assertFalse(fake.calls)

    def test_parallel_reference_refuses_to_launch_without_permit(self):
        from unittest.mock import patch

        reference = object.__new__(bench.Reference)
        reference.process = None
        reference.permit_expires_at = None
        with patch.object(bench.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(ValueError, 'require a calibration permit'):
                reference.reset({'concurrency': 2, 'context': 32}, 1)
            spawn.assert_not_called()

    def test_exclusive_endpoint_lease(self):
        self.issue()
        with bench.calibration_lock(self.store, 'cpu-reference'):
            with self.assertRaisesRegex(ValueError, 'already in use'):
                with bench.calibration_lock(self.store, 'cpu-reference'):
                    self.fail('second admission lease acquired')
        with bench.calibration_lock(self.store, 'cpu-reference'):
            pass

    def report(self, state='observed'):
        report = {'schema_version': 1, 'calibration': {'permit_digest': self.plan.digest, 'endpoint': 'cpu-reference',
                                                    'profile_digest': PROFILE, 'started_at': 101, 'finished_at': 105},
                  'results': [{'concurrency': 1, 'completed': 1, 'errors': []},
                              {'concurrency': 2, 'completed': 2, 'errors': [], 'parallel': {'state': state}}]}
        report['evidence_digest'] = bench.digest(report)
        report['calibration_signature'] = hmac.new(KEY.encode(), report['evidence_digest'].encode(),
                                                   hashlib.sha256).hexdigest()
        return report

    def test_evidence_registration_cannot_adopt_a_profile(self):
        self.issue()
        report = self.report()
        with self.assertRaises(ValueError):
            self.store.register_calibration(self.plan.digest, report, credential='normal-user')
        reg = self.store.register_calibration(self.plan.digest, report, credential=KEY)
        self.assertTrue(reg['parallel_candidate'])
        self.assertNotIn('decision', reg)
        review = {'quality_passed': True, 'slo_passed': True, 'profile_digest': PROFILE,
                  'evidence_digest': reg['evidence_digest']}
        adoption = AdoptionPlan(self.plan.digest, reg['evidence_digest'], PROFILE, bench.digest(review))
        with self.assertRaises(ValueError):
            self.store.prepare_adoption(adoption, {**review, 'quality_passed': False})
        self.store.prepare_adoption(adoption, review)
        with self.assertRaises(ValueError):
            self.store.apply(adoption.digest)
        self.store.approve(adoption.digest, actor='owner', expires_at=130)
        self.assertEqual(self.store.apply(adoption.digest)['decision'], 'approved-candidate')

    def test_unknown_engine_progress_never_becomes_a_candidate(self):
        self.issue()
        self.assertFalse(self.store.register_calibration(self.plan.digest, self.report('unknown'),
                                                        credential=KEY)['parallel_candidate'])

    def test_parent_crash_releases_inherited_endpoint_lock(self):
        import subprocess
        import sys
        import time

        marker = self.store.directory / 'child-ready'
        marker_code = 'import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); time.sleep(30)'
        outer_code = """
import fcntl
import os
import subprocess
import sys
path, marker, wrapper, marker_code = sys.argv[1:]
fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
child = subprocess.Popen([sys.executable, '-c', wrapper, str(os.getpid()),
                          'timeout', '--foreground', '--kill-after=1s', '20s',
                          sys.executable, '-c', marker_code, marker], pass_fds=(fd,))
child.wait()
"""
        lock = self.store.directory / 'calibrate-cpu-reference.lock'
        parent = subprocess.Popen([sys.executable, '-c', outer_code, str(lock), str(marker),
                                   bench._CHILD, marker_code])
        try:
            deadline = time.monotonic() + 4
            while not marker.exists() and parent.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(marker.exists())
            with self.assertRaisesRegex(ValueError, 'already in use'):
                with bench.calibration_lock(self.store, 'cpu-reference'):
                    self.fail('the inherited lock was released early')
            parent.kill()
            parent.wait(timeout=2)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    with bench.calibration_lock(self.store, 'cpu-reference'):
                        return
                except ValueError:
                    time.sleep(0.02)
            self.fail('the disposable server kept its endpoint lease after its owner exited')
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=2)


class RemoteCalibrationTests(unittest.TestCase):
    def test_worker_envelope_pins_profile_key_and_isolated_port(self):
        path = bench.CODE / 'scripts/serve-profile.py'
        spec = importlib.util.spec_from_file_location('calibration_launcher', path)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        raw = b'fixture profile'
        payload = {'credential': KEY, 'credential_digest': hashlib.sha256(KEY.encode()).hexdigest(),
                   'profile_digest': hashlib.sha256(raw).hexdigest(), 'issued_at': 100, 'expires_at': 120,
                   'concurrency': 2, 'max_concurrency': 2, 'port': 18090, 'memory_floor_bytes': 1}
        self.assertEqual(launcher.calibration_request(payload, raw, {'port': 18091}, 101), payload)
        for changes in ({'concurrency': 4}, {'port': 18091}, {'credential': 'regular-serving-credential'},
                        {'expires_at': 101}, {'profile_digest': '0' * 64}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                launcher.calibration_request({**payload, **changes}, raw, {'port': 18091}, 101)

    def test_dedicated_selection_refuses_unclaimed_and_routed_workers(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        spec = importlib.util.spec_from_file_location('borrow_calibration', bench.CODE / 'scripts/borrow.py')
        borrow = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(borrow)
        permit = SimpleNamespace(endpoint='dedicated')
        host = {'borrowed': True, 'calibration_dedicated': True, 'default_profile': 'profile',
                'calibration_port': 18090, 'backend_port': 18091, 'ondemand_backend_port': 18092}
        with tempfile.TemporaryDirectory() as directory:
            routes = Path(directory) / 'routes.json'
            routes.write_text('{"targets":{"normal":{"node":"dedicated"}}}')
            with patch.object(borrow, 'hosts', return_value={'dedicated': host}), \
                    patch.object(borrow, 'serves_strata', return_value=False), \
                    patch.object(borrow, 'serves_tensorfold', return_value=False), \
                    patch.object(borrow.route, 'ROUTES', routes), \
                    patch.object(borrow.claims, 'read', return_value=None) as claim:
                with self.assertRaisesRegex(ValueError, 'matching claim'):
                    borrow.calibration_host('dedicated', permit)
                claim.return_value = {'backend': 'profile', 'claimed_at': 'claim-revision'}
                with self.assertRaisesRegex(ValueError, 'normal route target'):
                    borrow.calibration_host('dedicated', permit)
                routes.write_text('{"targets":{}}')
                self.assertEqual(borrow.calibration_host('dedicated', permit),
                                 (host, claim.return_value))

    def test_worker_disconnect_cleans_only_its_temporary_container(self):
        import os
        from unittest.mock import MagicMock, patch

        spec = importlib.util.spec_from_file_location('calibration_launcher', bench.CODE / 'scripts/serve-profile.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        raw = b'fixture profile'
        payload = {'credential': KEY, 'credential_digest': hashlib.sha256(KEY.encode()).hexdigest(),
                   'profile_digest': hashlib.sha256(raw).hexdigest(), 'issued_at': 100, 'expires_at': 120,
                   'concurrency': 2, 'max_concurrency': 2, 'port': 18090, 'memory_floor_bytes': 1,
                   'engine_digest': 'a' * 64}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'api.key').write_text('normal-serving-key')
            (root / 'active-profile.json').write_bytes(raw)
            reader, writer = os.pipe()
            os.write(writer, (bench.json.dumps(payload) + '\n').encode())
            os.close(writer)
            with os.fdopen(reader) as stream, patch.object(launcher.sys, 'stdin', stream), \
                    patch.object(launcher.time, 'time', return_value=101), \
                    patch.object(launcher.load_receipt, 'file_digest', return_value='a' * 64), \
                    patch.object(launcher, 'command', return_value=(
                        ['docker', 'run', 'sha256:fixture', '/backend/llama-server'], 'sha256:fixture')) as command, \
                    patch.object(launcher.subprocess, 'Popen') as run, \
                    patch.object(launcher.subprocess, 'run', return_value=MagicMock(stdout=b'')) as docker:
                process = run.return_value
                process.poll.side_effect = (None, None, 0)
                process.wait.return_value = 0
                self.assertEqual(launcher.serve_calibration(
                    root, raw, {'backend': {'revision': 'fixture'}},
                    {'port': 18091, 'cuda_arch': 'fixture', 'image': 'fixture'}), 0)
            launch = run.call_args.args[0]
            self.assertIn('/usr/bin/timeout', launch)
            self.assertEqual(command.call_args.args[2]['port'], 18090)
            self.assertEqual(command.call_args.kwargs['calibration']['concurrency'], 2)
            owned = command.call_args.kwargs['container']
            self.assertTrue(owned.startswith('agentiac-calibration-'))
            self.assertEqual([call.args[0][1] for call in docker.call_args_list], ['stop', 'rm', 'ps'])
            self.assertEqual(docker.call_args_list[1].args[0][-1], owned)
            self.assertEqual((root / 'active-profile.json').read_bytes(), raw)
            self.assertEqual((root / 'api.key').read_text(), 'normal-serving-key')


class InfernixCalibrationTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('calibration_launcher', bench.CODE / 'scripts/serve-profile.py')
        self.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launcher)
        self.image = 'sha256:' + 'a' * 64
        self.model = 'infernix-test-model'
        self.manifest = {'id': self.model, 'image': {'id': self.image}, 'context': 4096}
        self.payload = {'normal_port': 18091, 'port': 18090, 'concurrency': 2, 'engine_digest': self.image[7:]}
        self.root = Path('/srv/fixture-service')
        self.config = '/run/fixture/engine.toml'
        self.launch = ['docker', 'run', '-d', '--rm', '--name', 'normal-service', '--network', 'host',
                       '--cap-drop', 'ALL', '--mount',
                       f'type=bind,source={self.root}/engine.toml,target={self.config},readonly',
                       self.image, 'infernix-serve', '/model/weights', '--host', '127.0.0.1', '--port', '18091',
                       '--config', self.config, '--max-concurrency', '1', '--model-id', self.model,
                       '--max-context', '4096']

    def test_launch_preserves_pins_and_uses_only_the_disposable_credential(self):
        key_path = self.root / 'disposable/engine.toml'
        arms = []
        for cap in (1, 2):
            command, image = self.launcher.infernix_command(
                self.root, self.launch, self.manifest, {**self.payload, 'concurrency': cap}, 'temporary', key_path)
            self.assertEqual(image, self.image)
            self.assertNotIn('-d', command)
            self.assertNotIn('normal-service', command)
            self.assertEqual(command[command.index('--pull') + 1], 'never')
            self.assertIn(f'type=bind,source={key_path},target={self.config},readonly', command)
            self.assertEqual(command[command.index('--port') + 1], '18090')
            self.assertEqual(command[command.index('--max-concurrency') + 1], str(cap))
            arms.append(command)
        self.assertEqual([pair for pair in zip(*arms) if pair[0] != pair[1]], [('1', '2')])
        self.assertEqual(self.launch[self.launch.index('--port') + 1], '18091')

    def test_launch_refuses_public_binds_and_unexpected_docker_options(self):
        key_path = self.root / 'disposable/engine.toml'
        for old, new in (('127.0.0.1', '0.0.0.0'), ('--cap-drop', '--publish')):
            launch = [new if arg == old else arg for arg in self.launch]
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.launcher.infernix_command(self.root, launch, self.manifest, self.payload, 'temporary', key_path)

    def test_profile_digest_binds_launch_bytes(self):
        raw, launch = json.dumps(self.manifest).encode(), json.dumps(self.launch).encode()
        payload = {**self.payload, 'credential': KEY, 'credential_digest': hashlib.sha256(KEY.encode()).hexdigest(),
                   'profile_digest': hashlib.sha256(raw + b'\0' + launch).hexdigest(), 'issued_at': 100,
                   'expires_at': 120, 'max_concurrency': 2, 'memory_floor_bytes': 1}
        self.assertEqual(self.launcher.calibration_request(
            payload, raw, {'port': 18091}, 101, launch=launch), payload)
        for now, arguments in ((101, launch + b' '), (120, launch)):
            with self.assertRaisesRegex(ValueError, 'outside the approved envelope'):
                self.launcher.calibration_request(payload, raw, {'port': 18091}, now, launch=arguments)

    def test_worker_uses_a_private_one_shot_config_and_requires_the_local_image_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = json.dumps(self.manifest).encode()
            launch = json.dumps([arg.replace(str(self.root), str(root)) for arg in self.launch]).encode()
            (root / 'backend-manifest.json').write_bytes(raw)
            (root / 'launch-args.json').write_bytes(launch)
            (root / 'service.json').write_text('{"port": 18091}')
            (root / 'api.key').write_text('normal-serving-key')
            payload = {**self.payload, 'credential': KEY, 'credential_digest': hashlib.sha256(KEY.encode()).hexdigest(),
                       'profile_digest': hashlib.sha256(raw + b'\0' + launch).hexdigest(), 'issued_at': 100,
                       'expires_at': 120, 'max_concurrency': 2, 'memory_floor_bytes': 1, 'start_memory_bytes': 2}

            def run(argv, image, container, expires_at, *, memory_floor):
                key_path, = root.glob('.calibration-*/engine.toml')
                self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(key_path.read_text(), f'[serve]\napi-key = "{KEY}"\n')
                self.assertNotIn(KEY, ' '.join(argv))
                self.assertEqual((image, expires_at, memory_floor), (self.image, 120, 1))
                return 0

            with patch.object(self.launcher.time, 'time', return_value=101), \
                    patch.object(self.launcher, 'calibration_memory', return_value=2), \
                    patch.object(self.launcher.socket, 'socket'), \
                    patch.object(self.launcher, 'timed_calibration', side_effect=run) as timed, \
                    patch.object(self.launcher.subprocess, 'check_output',
                                 side_effect=['', 'sha256:' + 'b' * 64, '', self.image]):
                with patch.object(self.launcher.sys, 'stdin', io.StringIO(json.dumps(payload) + '\n')):
                    with self.assertRaisesRegex(ValueError, 'does not match the permit pin'):
                        self.launcher.serve_infernix_calibration(root)
                timed.assert_not_called()
                with patch.object(self.launcher.sys, 'stdin', io.StringIO(json.dumps(payload) + '\n')):
                    self.assertEqual(self.launcher.serve_infernix_calibration(root), 0)
            self.assertEqual(list(root.glob('.calibration-*/engine.toml')), [])
            self.assertEqual((root / 'api.key').read_text(), 'normal-serving-key')

    def test_worker_selection_pins_the_claim_and_rejects_normal_gateway_transport(self):
        spec = importlib.util.spec_from_file_location('borrow_calibration', bench.CODE / 'scripts/borrow.py')
        borrow = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(borrow)
        worker = 'dedicated'
        manifest = {**self.manifest, 'engine': {'repository': 'https://example.invalid/Infernix-dgx-spark-gb10'},
                    'workers': {worker: {'slots': 1, 'service': {
                        'unit': f'{borrow.PREFIX}-fixture', 'root': str(self.root), 'port': 18091,
                        'worker': 'container-service-worker.py'}}}}
        host = {'borrowed': True, 'calibration_dedicated': True, 'calibration_backend': self.model,
                'calibration_port': 18090, 'backend_port': 18091, 'tunnel_port': 18092,
                'calibration_start_memory_gib': 1}
        claim = {'backend': self.model, 'claimed_at': 'claim-revision', 'context': 4096}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'backends').mkdir()
            (root / 'gateway').mkdir()
            raw, launch = json.dumps(manifest).encode(), json.dumps(self.launch).encode()
            (root / 'backends' / f'{self.model}.json').write_bytes(raw)
            launch_file = root / 'backends' / f'{self.model}.launch.json'
            launch_file.write_bytes(launch)
            routes = root / 'gateway/targets.json'
            routes.write_text('{"targets":{}}')
            base = root / 'gateway/config.yaml'
            base.write_text(json.dumps({'model_list': [{'model_name': 'normal', 'litellm_params': {
                'model': 'openai/normal', 'api_base': 'http://127.0.0.1:18092/v1',
                'api_key': 'os.environ/FIXTURE_API_KEY'}}]}))
            permit = SimpleNamespace(endpoint=worker, max_concurrency=2,
                                     profile_digest=hashlib.sha256(raw + b'\0' + launch).hexdigest())
            with patch.object(borrow, 'ROOT', root), patch.object(borrow.route, 'ROUTES', routes), \
                    patch.object(borrow, 'hosts', return_value={worker: host}), \
                    patch.object(borrow.claims, 'read', return_value=claim):
                with self.assertRaisesRegex(ValueError, 'normal gateway transport'):
                    borrow.calibration_host(worker, permit)
                base.write_text('{"model_list":[]}')
                self.assertEqual(borrow.calibration_host(worker, permit), (host, claim))
                target = borrow.calibration_target(worker, host, claim, permit)
                self.assertEqual((target['engine'], target['build_digest']), ('infernix', self.image[7:]))
                launch_file.write_bytes(launch + b' ')
                with self.assertRaisesRegex(ValueError, 'differ from the permitted profile'):
                    borrow.calibration_target(worker, host, claim, permit)

    def test_expired_worker_never_launches_and_low_memory_removes_only_the_owned_container(self):
        args = ['docker', 'run', self.image, 'infernix-serve']
        with patch.object(self.launcher.time, 'time', return_value=101), \
                patch.object(self.launcher.threading, 'Thread'), \
                patch.object(self.launcher, 'calibration_memory', return_value=1), \
                patch.object(self.launcher.subprocess, 'Popen') as spawn, \
                patch.object(self.launcher.subprocess, 'run', return_value=SimpleNamespace(stdout=b'')) as docker:
            with self.assertRaisesRegex(ValueError, 'expired before starting'):
                self.launcher.timed_calibration(args, self.image, 'temporary', 101, memory_floor=2)
            spawn.assert_not_called()
            process = spawn.return_value
            process.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, 'memory floor'):
                self.launcher.timed_calibration(args, self.image, 'temporary', 120, memory_floor=2)
        process.kill.assert_called_once()
        self.assertIn('/bin/sh', spawn.call_args.args[0])
        self.assertIn('120', spawn.call_args.args[0])
        self.assertEqual([call.args[0][-1] for call in docker.call_args_list], ['temporary', '-q'])
        self.assertIn('name=^/temporary$', docker.call_args_list[1].args[0])

    def test_ssh_reference_collects_decode_observations_and_stream_completion(self):
        reference = object.__new__(bench.RemoteReference)
        reference.model = self.model
        reference.process = Mock()
        reference.process.poll.return_value = None
        reference.concurrency, reference.loads, reference.generation = 2, 1, 'a' * 64

        def metrics(rounds, rows):
            return io.BytesIO(b'\n'.join(
                f'infernix_{name} {count}'.encode() for name, count in {
                    'engine_ready': 1, 'max_concurrency': 2, 'requests_running': 2,
                    'decode_rounds_total': rounds, 'decode_row_rounds_total': rows,
                }.items()))

        with patch.object(reference, '_open', side_effect=[metrics(1, 1), metrics(4, 7)]) as request:
            proof = bench.parallel_evidence(
                [bench.parse_observation('infernix', reference.observe(1)) for _ in range(2)])
        self.assertEqual(proof['state'], 'observed')
        self.assertTrue(all(call.args[0] == '/metrics' for call in request.call_args_list))

        response = (b'data: {"choices":[{"delta":{"content":"1"}}]}\n\n'
                    b'data: {"choices":[{"finish_reason":"length"}],"usage":{"completion_tokens":96}}\n\n')
        with patch.object(reference, '_open', return_value=io.BytesIO(response + b'data: [DONE]\n')) as request:
            case = reference.request({'seed': 42, 'context': 12}, 1)
        self.assertEqual(case['decode_tokens'], 96)
        self.assertEqual(request.call_args.args[0], '/v1/chat/completions')
        with patch.object(reference, '_open', return_value=io.BytesIO(response)):
            with self.assertRaisesRegex(ValueError, 'complete result'):
                reference.request({'seed': 42, 'context': 12}, 1)

    def test_infernix_paired_evidence_registers_under_the_issued_permit(self):
        from threading import Event

        reference = object.__new__(bench.RemoteReference)
        reference.info = {'engine': 'infernix', 'build_digest': self.image[7:], 'profile_digest': PROFILE}
        reference.endpoint, reference.model = 'dedicated', self.model
        reference.process = Mock()
        reference.process.poll.return_value = None
        sampled = Event()
        interval = Event()
        calls = []

        def reset(block, timeout):
            reference.concurrency = block['concurrency']
            reference.generation, reference.loads = 'a' * 64, 1
            sampled.clear()
            interval.clear()

        def metrics(timeout):
            prior = sampled.is_set()
            sampled.set()
            if prior:
                interval.set()
            cap = reference.concurrency
            return {'engine_ready': 1, 'max_concurrency': cap, 'requests_running': cap,
                    'decode_rounds_total': 5 if prior else 1, 'decode_row_rounds_total': 1 + 4 * cap if prior else 1}

        def open_chat(path, timeout, payload):
            calls.append(payload)
            if not interval.wait(timeout=1):
                raise TimeoutError('fixture did not observe a decode interval')
            return io.BytesIO(b'data: {"choices":[{"delta":{"content":"1"}}]}\n\n'
                              b'data: {"choices":[{"finish_reason":"stop"}],"usage":{"completion_tokens":12}}\n\n'
                              b'data: [DONE]\n')

        cohort = bench.Cohort.parse({'seed': 42, 'repetitions': 1, 'contexts': [12], 'temperatures': ['cold'],
                                    'workloads': ['uniform'], 'sample_s': 0.01, 'duration_s': 1})
        plan = CalibrationPlan('dedicated', PROFILE, 30, 2, 1, hashlib.sha256(KEY.encode()).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            store = PlanStore(Path(directory))
            store.prepare_calibration(plan)
            store.approve(plan.digest, actor='owner', expires_at=bench.time.time() + 40)
            store.apply(plan.digest)
            permit = store.calibration_permit(plan.digest)
            with patch.object(reference, 'reset', side_effect=reset), patch.object(reference, 'close') as close, \
                    patch.object(reference, 'infernix_metrics', side_effect=metrics), \
                    patch.object(reference, '_open', side_effect=open_chat):
                oversized = bench.Cohort.parse({**cohort.__dict__, 'startup_s': 120})
                with self.assertRaisesRegex(ValueError, 'remaining permit window'):
                    bench.run_permitted(reference, permit, KEY, store, oversized, (1, 2))
                self.assertFalse(calls)
                report = bench.run_permitted(reference, permit, KEY, store, cohort, (1, 2))
            close.assert_called_once()
            registered = store.register_calibration(plan.digest, report, credential=KEY)
        self.assertTrue(registered['parallel_candidate'])
        self.assertEqual(sorted(row['completed'] for row in report['results']), [1, 2])
        self.assertEqual(len(calls), 3)
        self.assertEqual(len({call['messages'][0]['content'] for call in calls}), 2)


class CalibrationSessionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('calibration_launcher', bench.CODE / 'scripts/serve-profile.py')
        self.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.launcher)
        spec_borrow = importlib.util.spec_from_file_location('borrow_diag', bench.CODE / 'scripts/borrow.py')
        self.borrow = importlib.util.module_from_spec(spec_borrow)
        spec_borrow.loader.exec_module(self.borrow)
        self.image = 'sha256:' + 'a' * 64
        self.model = 'infernix-test-model'
        self.manifest = {'id': self.model, 'image': {'id': self.image}, 'context': 4096,
                         'engine': {'repository': 'https://example.invalid/Infernix-dgx-spark-gb10'},
                         'workers': {'dedicated': {'slots': 1, 'service': {
                             'unit': f'{self.borrow.PREFIX}-fixture', 'root': '/srv/fixture-service',
                             'port': 18091, 'worker': 'container-service-worker.py'}}}}
        self.config = '/run/fixture/engine.toml'
        self.launch = ['docker', 'run', '-d', '--rm', '--name', 'normal-service', '--network', 'host',
                       '--cap-drop', 'ALL', '--mount',
                       f'type=bind,source=/srv/fixture-service/engine.toml,target={self.config},readonly',
                       self.image, 'infernix-serve', '/model/weights', '--host', '127.0.0.1', '--port', '18091',
                       '--config', self.config, '--max-concurrency', '1', '--model-id', self.model,
                       '--max-context', '4096']

    def test_infernix_port_probe_allows_time_wait_and_rejects_active_listeners(self):
        import http.server
        import socket
        import threading
        import urllib.request

        class QuietHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'ok')

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(('127.0.0.1', 0), QuietHandler)
        time_wait_port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f'http://127.0.0.1:{time_wait_port}/metrics', timeout=2) as response:
                self.assertEqual(response.read(), b'ok')
        finally:
            server.shutdown()
            server.server_close()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = json.dumps(self.manifest).encode()
            launch = json.dumps([arg.replace('/srv/fixture-service', str(root)) for arg in self.launch]).encode()
            (root / 'backend-manifest.json').write_bytes(raw)
            (root / 'launch-args.json').write_bytes(launch)
            (root / 'service.json').write_text('{"port": 18091}')
            (root / 'api.key').write_text('normal-serving-key')

            def make_payload(port):
                return json.dumps({
                    'normal_port': 18091, 'port': port, 'concurrency': 2, 'engine_digest': self.image[7:],
                    'credential': KEY, 'credential_digest': hashlib.sha256(KEY.encode()).hexdigest(),
                    'profile_digest': hashlib.sha256(raw + b'\0' + launch).hexdigest(), 'issued_at': 100,
                    'expires_at': 120, 'max_concurrency': 2, 'memory_floor_bytes': 1, 'start_memory_bytes': 2,
                }) + '\n'

            with patch.object(self.launcher.time, 'time', return_value=101), \
                    patch.object(self.launcher, 'calibration_memory', return_value=2), \
                    patch.object(self.launcher, 'timed_calibration', return_value=0) as timed, \
                    patch.object(self.launcher.subprocess, 'check_output', side_effect=['', self.image]):
                with patch.object(self.launcher.sys, 'stdin', io.StringIO(make_payload(time_wait_port))):
                    self.assertEqual(self.launcher.serve_infernix_calibration(root), 0)
                timed.assert_called_once()

            for bind_addr in ('127.0.0.1', '0.0.0.0'):
                listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((bind_addr, 0))
                listener.listen(1)
                busy_port = listener.getsockname()[1]
                try:
                    with patch.object(self.launcher.time, 'time', return_value=101), \
                            patch.object(self.launcher, 'calibration_memory', return_value=2), \
                            patch.object(self.launcher, 'timed_calibration', return_value=0) as timed, \
                            patch.object(self.launcher.subprocess, 'check_output', return_value=''):
                        with patch.object(self.launcher.sys, 'stdin', io.StringIO(make_payload(busy_port))):
                            with self.assertRaisesRegex(RuntimeError, 'already in use'):
                                self.launcher.serve_infernix_calibration(root)
                        timed.assert_not_called()
                finally:
                    listener.close()

    def _build_session_fixture(self, base_dir, calibration_port):
        import os
        import subprocess
        import sys

        site = base_dir / 'site'
        worker = base_dir / 'worker'
        bin_dir = base_dir / 'bin'
        for sub in ('backends', 'gateway', 'infra', 'artifacts/locks'):
            (site / sub).mkdir(parents=True, exist_ok=True)
        worker.mkdir(parents=True, exist_ok=True)
        bin_dir.mkdir(parents=True, exist_ok=True)

        manifest = json.loads(json.dumps(self.manifest))
        manifest['workers']['dedicated']['service']['root'] = str(worker)
        launch = [arg.replace('/srv/fixture-service', str(worker)) for arg in self.launch]
        raw = json.dumps(manifest).encode()
        launch_bytes = json.dumps(launch).encode()

        (site / 'backends' / f'{self.model}.json').write_bytes(raw)
        (site / 'backends' / f'{self.model}.launch.json').write_bytes(launch_bytes)
        (site / 'gateway/targets.json').write_text('{"targets":{}}')
        (site / 'gateway/config.yaml').write_text('model_list: []\n')
        (site / 'infra/inventory.yml').write_text('all:\n  vars:\n    ansible_user: fixture\n  children:\n    workers:\n      hosts: {}\n')

        (worker / 'backend-manifest.json').write_bytes(raw)
        (worker / 'launch-args.json').write_bytes(launch_bytes)
        (worker / 'service.json').write_text('{"port": 18091}')
        (worker / 'api.key').write_text('normal-serving-key')

        docker_log = base_dir / 'docker.log'
        nvidia_smi = bin_dir / 'nvidia-smi'
        nvidia_smi.write_text('#!/usr/bin/env bash\nexit 0\n')
        nvidia_smi.chmod(0o755)

        docker = bin_dir / 'docker'
        docker.write_text(
            f'#!{sys.executable}\n'
            'import json, os, sys\n'
            'log_path = os.environ["FIXTURE_DOCKER_LOG"]\n'
            'with open(log_path, "a") as fh:\n'
            '    fh.write(json.dumps(sys.argv[1:]) + "\\n")\n'
            'mode = os.environ.get("FIXTURE_DOCKER_MODE", "ok")\n'
            'args = sys.argv[1:]\n'
            'if args[:2] == ["image", "inspect"]:\n'
            f'    print("{self.image}")\n'
            '    sys.exit(0)\n'
            'if args and args[0] == "run":\n'
            '    if mode in ("fail_cleaned", "fail_unconfirmed"):\n'
            '        secret = os.environ["FIXTURE_SECRET"]\n'
            '        sys.stderr.write("startup-filler-line\\n" * 260)\n'
            '        sys.stderr.write(f"container error secret={secret} json={json.dumps(secret)}\\n")\n'
            '        sys.stderr.flush()\n'
            '        sys.exit(17)\n'
            '    sys.stdin.read()\n'
            '    sys.exit(0)\n'
            'if args[:2] == ["ps", "-a"] and mode == "fail_unconfirmed":\n'
            '    print("deadbeef1234")\n'
            'sys.exit(0)\n'
        )
        docker.chmod(0o755)

        host = {'borrowed': True, 'calibration_dedicated': True, 'calibration_backend': self.model,
                'ansible_host': 'dedicated.invalid', 'ansible_user': 'fixture',
                'calibration_port': calibration_port, 'backend_port': 18091, 'tunnel_port': 18092,
                'calibration_start_memory_gib': 1}
        claim = {'backend': self.model, 'claimed_at': 'claim-revision', 'context': 4096}
        permit = SimpleNamespace(
            endpoint='dedicated', max_concurrency=2,
            profile_digest=hashlib.sha256(raw + b'\0' + launch_bytes).hexdigest(),
            credential_digest=hashlib.sha256(KEY.encode()).hexdigest(),
            issued_at=bench.time.time() - 5, expires_at=bench.time.time() + 120,
            memory_floor_bytes=1,
        )
        real_popen = subprocess.Popen
        real_check_output = self.launcher.subprocess.check_output

        def fake_on_host(_host, argv, **_kwargs):
            if argv and argv[0] == 'sha256sum':
                digest = hashlib.sha256((bench.CODE / 'scripts/serve-profile.py').read_bytes()).hexdigest()
                return SimpleNamespace(returncode=0, stdout=f'{digest}  {worker}/calibration-launcher.py\n', stderr='')
            if argv and argv[0] == 'systemctl':
                return SimpleNamespace(returncode=0, stdout='inactive\n', stderr='')
            raise AssertionError(f'unexpected on_host call: {argv}')

        def popen_local(command, **kwargs):
            self.assertEqual(command[0], 'ssh')
            env = {**os.environ,
                   'PATH': f'{bin_dir}:' + os.environ.get('PATH', ''),
                   'FIXTURE_DOCKER_LOG': str(docker_log),
                   'FIXTURE_SECRET': KEY}
            return real_popen(
                [sys.executable, str(bench.CODE / 'scripts/serve-profile.py'), '--calibrate-infernix', str(worker)],
                env=env, **kwargs,
            )

        return site, host, claim, permit, docker_log, fake_on_host, popen_local, real_check_output

    def test_calibration_session_distinguishes_startup_rejection_confirmed_cleanup_and_uncertain(self):
        import os
        import socket

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
            probe.close()

            site, host, claim, permit, docker_log, fake_on_host, popen_local, _ = self._build_session_fixture(base, port)
            journal = site / 'artifacts/locks/journal.jsonl'
            intent = site / 'artifacts/locks/intent.json'

            with patch.object(self.borrow, 'ROOT', site), \
                    patch.object(self.borrow, 'hosts', return_value={'dedicated': host}), \
                    patch.object(self.borrow.claims, 'read', return_value=claim), \
                    patch.object(self.borrow, 'on_host', side_effect=fake_on_host), \
                    patch.object(self.borrow.subprocess, 'Popen', side_effect=popen_local):
                # (a) Two-block handoff: Block 1 succeeds, Block 2 is rejected pre-launch (occupied port).
                with patch.dict(os.environ, {'FIXTURE_DOCKER_MODE': 'ok'}):
                    with self.borrow.calibration_session('dedicated', permit, KEY, 1, 18999, 'claim-revision'):
                        pass
                block1_calls = [json.loads(line) for line in docker_log.read_text().splitlines()]
                self.assertEqual(sum(1 for args in block1_calls if args[0] == 'run'), 1)
                self.assertFalse(intent.exists())
                self.assertEqual(json.loads(journal.read_text().splitlines()[-1])['outcome'], 'succeeded')

                listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                listener.bind(('127.0.0.1', port))
                listener.listen(1)
                try:
                    with patch.dict(os.environ, {'FIXTURE_DOCKER_MODE': 'ok'}):
                        with self.assertRaises(RuntimeError) as rejected_ctx:
                            with self.borrow.calibration_session('dedicated', permit, KEY, 2, 18999, 'claim-revision'):
                                pass
                    self.assertRegex(str(rejected_ctx.exception), r'remote calibration startup rejected: .*already in use')
                    self.assertNotIn(KEY, str(rejected_ctx.exception))
                    all_calls = [json.loads(line) for line in docker_log.read_text().splitlines()]
                    self.assertEqual(sum(1 for args in all_calls if args[0] == 'run'), 1)
                    self.assertEqual(json.loads(journal.read_text().splitlines()[-1])['outcome'], 'failed')
                    self.assertFalse(intent.exists())
                finally:
                    listener.close()

                # (b) Post-start container failure with confirmed cleanup and credential scrubbing.
                with patch.dict(os.environ, {'FIXTURE_DOCKER_MODE': 'fail_cleaned'}):
                    with self.assertRaises(RuntimeError) as cleaned_ctx:
                        with self.borrow.calibration_session('dedicated', permit, KEY, 2, 18999, 'claim-revision') as session:
                            session.wait(timeout=5)
                self.assertRegex(
                    str(cleaned_ctx.exception),
                    r'remote calibration failed after container start \(cleanup confirmed\): .*disposable calibration process exited \(17\)',
                )
                self.assertIn('[redacted]', str(cleaned_ctx.exception))
                self.assertNotIn(KEY, str(cleaned_ctx.exception))
                self.assertEqual(json.loads(journal.read_text().splitlines()[-1])['outcome'], 'failed')
                self.assertFalse(intent.exists())

                # (c) Post-start unconfirmed cleanup preserves intent.json with outcome=uncertain.
                with patch.dict(os.environ, {'FIXTURE_DOCKER_MODE': 'fail_unconfirmed'}):
                    with self.assertRaises(RuntimeError) as uncertain_ctx:
                        with self.borrow.calibration_session('dedicated', permit, KEY, 2, 18999, 'claim-revision') as session:
                            session.wait(timeout=5)
                self.assertRegex(str(uncertain_ctx.exception), r'remote calibration cleanup could not be confirmed')
                self.assertNotIn(KEY, str(uncertain_ctx.exception))
                self.assertEqual(json.loads(journal.read_text().splitlines()[-1])['outcome'], 'uncertain')
                self.assertTrue(intent.exists())
                self.assertNotIn(KEY, intent.read_text())
                self.assertNotIn(KEY, journal.read_text())

    def test_malformed_calibration_stdin_never_echoes_credential(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'backend-manifest.json').write_text('{}')
            (root / 'launch-args.json').write_text('[]')
            (root / 'service.json').write_text('{"port": 18091}')
            result = subprocess.run(
                [sys.executable, str(bench.CODE / 'scripts/serve-profile.py'), '--calibrate-infernix', str(root)],
                input=f'{{"credential": "{KEY}", bad json\n',
                text=True, capture_output=True, timeout=10,
            )
            self.assertEqual(result.returncode, 1)
            self.assertNotIn(KEY, result.stdout)
            self.assertNotIn(KEY, result.stderr)
            self.assertIn('"calibration_event":"rejected"', result.stdout)
