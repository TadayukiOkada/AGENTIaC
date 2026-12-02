"""Ledger-backed calibration, credential isolation, expiry and reviewed adoption."""
import hashlib
import hmac
import importlib.util
from pathlib import Path
import tempfile
import unittest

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
                process = run.return_value.__enter__.return_value
                process.poll.return_value = None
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
