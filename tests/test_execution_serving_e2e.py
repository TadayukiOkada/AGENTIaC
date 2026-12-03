"""Isolated cross-layer release rehearsal."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('execution_soak', CODE / 'scripts/execution-soak.py')
soak = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(soak)


class SoakTests(unittest.TestCase):
    def test_each_fault_reconciles_without_releasing_uncertain_work(self):
        with tempfile.TemporaryDirectory() as directory:
            rig = soak.Rehearsal(Path(directory))
            for index, fault in enumerate(soak.FAULTS):
                with self.subTest(fault=fault):
                    rig.exercise(index, fault)
            observed = rig.sample()
        self.assertEqual(observed['active_writer_leases'], 0)
        self.assertEqual(observed['outstanding_requests'], 0)
        self.assertEqual(observed['peak_physical_instances'], 2)
        self.assertEqual(observed['peak_requests'], 2)
        self.assertEqual(observed['peak_agents'], 1)

    def test_seed_is_repeatable_and_covers_all_faults(self):
        from itertools import islice

        first = tuple(islice(soak.schedule(7), len(soak.FAULTS)))
        self.assertEqual(first, tuple(islice(soak.schedule(7), len(soak.FAULTS))))
        self.assertCountEqual(first, soak.FAULTS)

    def test_completed_short_run_cannot_pass_the_day_long_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            report = soak.run(Path(directory), 1, 1, interval=0.01)
        self.assertEqual(report['soak'], 'short-fixture')
        self.assertEqual(report['release_gate'], 'operator-evidence-required')
        self.assertGreater(report['iterations'], 0)


class SocketRehearsalTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_workers_share_alias_family_and_refuse_direct_requests(self):
        import asyncio
        from contextlib import AsyncExitStack
        from types import SimpleNamespace
        from uuid import uuid4
        from unittest.mock import patch

        import httpx
        from agentiac import load_receipt

        frontend = soak.ingress._FRONT
        received = {'first': 0, 'second': 0}
        loads = {'first': 0, 'second': 0}
        arrived = {name: asyncio.Event() for name in received}
        release = asyncio.Event()

        class Front(frontend.OnDemand):
            async def ensure_ready(self):
                async with self.lock:
                    if self.state != 'ready':
                        loads[self.config['name']] += 1
                        self.state = 'ready'

            def status(self):
                report = super().status()
                report['identity'] = {'manifest_hash': 'a' * 64}
                if self.state == 'ready':
                    receipt = dict.fromkeys(load_receipt.DIGEST_FIELDS, 'a' * 64)
                    receipt.update(schema_version=1, endpoint_id=self.config['name'],
                                   backend_port=self.config['backend_port'], claim_or_deploy_epoch='fixture-deploy',
                                   boot_id='fixture-boot', pid=1, process_start_ticks=1, context_per_request=64,
                                   readiness_at='2026-01-01T00:00:00+00:00', provenance=load_receipt.PROVENANCE)
                    receipt['generation'] = load_receipt.generation(receipt)
                    report.update(load_receipt=receipt, load_receipt_status='observed')
                return report

        async def backend(name, reader, writer):
            try:
                headers = await reader.readuntil(b'\r\n\r\n')
                size = int(frontend.OnDemand.header(headers, b'content-length'))
                await reader.readexactly(size)
                received[name] += 1
                arrived[name].set()
                await release.wait()
                wire = soak.GOOD_STREAM
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: '
                             + str(len(wire)).encode() + b'\r\n\r\n')
                for offset in range(0, len(wire), 7):
                    writer.write(wire[offset:offset + 7])
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async def body():
            yield b'{"model":"fixture-model"}'

        async with AsyncExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            key = 'fixture-only-key-' + 'x' * 32
            keys = {f'A24_{name.upper()}_FIXTURE': key for name in received}
            stack.enter_context(patch.dict('os.environ', keys))
            (root / 'managed-key').write_text(key)
            (root / 'backend-key').write_text('fixture-backend')
            bases = {}
            for name in received:
                server = await asyncio.start_server(
                    lambda reader, writer, name=name: backend(name, reader, writer), '127.0.0.1', 0)
                await stack.enter_async_context(server)
                front = Front({'name': name, 'idle_s': 0, 'backend_port': server.sockets[0].getsockname()[1],
                               'key_file': str(root / 'backend-key'), 'managed_key_file': str(root / 'managed-key'),
                               'managed_epoch': 'fixture-deploy'})
                front.lock = asyncio.Lock()
                front.managed.closed = False
                worker = await asyncio.start_server(front.handle, '127.0.0.1', 0)
                await stack.enter_async_context(worker)
                bases[name] = f'http://127.0.0.1:{worker.sockets[0].getsockname()[1]}'
            gateway = soak.fixture_dispatch(root, bases)
            endpoint_path = 'v1/chat/completions'

            async def send(alias, ticket):
                return await gateway.request(alias, endpoint_path,
                    SimpleNamespace(headers={soak.ingress.BRIDGE_HEADER: ticket}, stream=body))

            self.assertEqual((await send('managed', 'invented')).status_code, 403)
            async with httpx.AsyncClient(trust_env=False) as client:
                direct = await client.post(bases['first'] + '/' + endpoint_path,
                                           headers={'authorization': 'Bearer fixture-backend'}, content=b'{}')
            self.assertEqual(direct.status_code, 401)
            self.assertEqual(received, {'first': 0, 'second': 0})
            self.assertEqual(loads, {'first': 0, 'second': 0})

            tickets = {alias: gateway.issue(alias, f'example-{alias}') for alias in soak.ALIASES}
            loop = asyncio.get_running_loop()

            async def collect(alias):
                response = await send(alias, tickets[alias])
                self.assertEqual(response.status_code, 200)
                self.assertEqual(b''.join([chunk async for chunk in response.body_iterator]), soak.GOOD_STREAM)

            execution = soak.ExecutionStore(root / 'execution/execution.sqlite')
            run = execution.submit(
                soak.RunSpecV1('fixture-repo', 'a' * 40, 'serial', 'fixture-goal', 'workspace_write', 60),
                actor='example', request_id=str(uuid4()), profile_digest='b' * 64, policy_rev='fixture')

            def stage(role, _attempt, candidate, _deadline):
                if role == 'executor':
                    asyncio.run_coroutine_threadsafe(collect('managed'), loop).result(timeout=8)
                    return soak.StageResult(True, 'c' * 64)
                if role in ('reviewer', 'verifier'):
                    self.assertEqual(candidate, 'c' * 64)
                return soak.StageResult(True)

            coordinator = soak.Coordinator(execution, root / 'coordinator.lock', stage, lambda _: None)
            suite = soak.Store(root / 'suite/state.sqlite')
            case = suite.register({'suite': 'fixture', 'alias': 'suite', 'seed': 1})
            owner, attempt = suite.claim(case)

            async def suite_case():
                await collect('suite')
                suite.finish(case, owner, attempt, True, {'fixture': True})

            run_task = asyncio.create_task(asyncio.to_thread(coordinator.run, run.run_id))
            suite_task = asyncio.create_task(suite_case())
            try:
                await asyncio.wait_for(asyncio.gather(*(event.wait() for event in arrived.values())), 5)
                self.assertEqual((await send('standalone', tickets['standalone'])).status_code, 429)
                self.assertEqual((await send('managed', tickets['managed'])).status_code, 403)
                _, session = execution.latest_attempt(run.run_id, 1, 'executor')
                self.assertTrue(execution.lease(session.session_id).writer_active)
                self.assertIsNone(suite.claim(case))
                self.assertEqual(loads, {'first': 1, 'second': 1})
                self.assertEqual(received, {'first': 1, 'second': 1})
            finally:
                release.set()
                result, _ = await asyncio.gather(run_task, suite_task)
            self.assertEqual(result.state, 'succeeded')
            self.assertEqual(suite.summary()[0]['status'], 'complete')
            self.assertFalse(execution.lease(session.session_id).writer_active)
            later = await send('standalone', gateway.issue('standalone', 'example-standalone'))
            self.assertEqual(later.status_code, 200)
            self.assertEqual(b''.join([chunk async for chunk in later.body_iterator]), soak.GOOD_STREAM)
            self.assertEqual(received, {'first': 2, 'second': 1})
            self.assertEqual(loads, {'first': 1, 'second': 1})
            self.assertEqual(gateway.pending, {})
            self.assertEqual(gateway.capacity.snapshot()['usage'], {})


class OperatorRehearsalTests(unittest.TestCase):
    def test_plan_intent_calibration_compensation_and_independent_restore(self):
        import hashlib
        import shutil
        from unittest.mock import patch
        from uuid import uuid4

        from agentiac import backup
        from agentiac.execution.store import ExecutionStore
        from agentiac.operations.plan import CalibrationPlan, LifecyclePlan
        from agentiac.operations.plan_store import PlanStore
        from test_route_deploy import ManagedRouteTests, route

        fixture = ManagedRouteTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        plan, store = fixture.plan, fixture.store
        preview = store.read_preview(plan.digest)
        with self.assertRaisesRegex(ValueError, 'current approval'):
            store.request_apply(plan.digest, actor='operator', expected_revision=preview['revision'],
                                request_id=str(uuid4()))
        store.approve(plan.digest, actor='operator', expires_at=130, expected_revision=preview['revision'])
        revision = store.read_preview(plan.digest)['revision']
        request_id = str(uuid4())
        self.assertEqual(store.request_apply(plan.digest, actor='operator', expected_revision=revision,
                                             request_id=request_id), request_id)
        self.assertEqual(route.current(), 'a')

        credential = 'dedicated-fixture-credential-' + '0' * 16
        calibration = CalibrationPlan('dedicated-fixture', 'c' * 64, 30, 2, 1024,
                                      hashlib.sha256(credential.encode()).hexdigest())
        store.prepare_calibration(calibration)
        with self.assertRaisesRegex(ValueError, 'requires explicit approval'):
            store.apply(calibration.digest)
        store.approve(calibration.digest, actor='operator', expires_at=125)
        store.apply(calibration.digest)
        permit = store.calibration_permit(calibration.digest)
        calibration_args = {'endpoint': 'dedicated-fixture', 'profile_digest': 'c' * 64, 'concurrency': 2,
                            'available_bytes': 1024, 'now': 110}
        self.assertTrue(permit.allowed(credential, **calibration_args))
        for fields in ({'endpoint': 'shared'}, {'concurrency': 3}, {'available_bytes': 1023}, {'now': 125}):
            self.assertFalse(permit.allowed(credential, **(calibration_args | fields)))

        lifecycle = LifecyclePlan('rollback', 'first', 'new', 'old', 'fixture-backend', None,
                                  'task', 'cohort', 'fixture-new', 'fixture-old', 'rollback.json',
                                  '1' * 64, '2' * 40, '3' * 64, '4' * 64, '5' * 64, 1024, 2048, 'container')
        store.prepare_lifecycle(lifecycle)
        with self.assertRaisesRegex(ValueError, 'proposals only'):
            store.apply(lifecycle.digest)
        with patch.object(route, 'restart', side_effect=[RuntimeError('fixture failed canary'), None]) as restart:
            self.assertEqual(fixture.apply()['state'], 'compensated')
            self.assertEqual(restart.call_count, 2)
        self.assertEqual(route.current(), 'a')

        with ExecutionStore(fixture.root / 'artifacts/execution/execution.sqlite')._connection(write=True):
            pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, restored = root / 'saved', root / 'clean'
            self.assertEqual(backup.execution_snapshot(fixture.root, archive)['status'], 'complete')
            self.assertEqual(backup.restore_execution(archive, restored)['status'], 'verified')
            imported = root / 'inspection'
            (imported / 'artifacts').mkdir(parents=True, mode=0o700)
            shutil.copytree(restored / 'quarantine/operation-plans', imported / 'artifacts/operation-plans')
            recovered = PlanStore(imported)
            self.assertEqual(recovered.read_preview(plan.digest)['state'], 'compensated')
            self.assertEqual(recovered.read_preview(lifecycle.digest)['state'], 'planned')
