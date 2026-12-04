"""Bounded investigation scheduling and evidence persistence."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
from threading import Barrier, Lock
import unittest
from uuid import uuid4

from agentiac.execution.contracts import RunSpecV1, TaskSpecV1
from agentiac.execution.coordinator import InvestigationCoordinator, StageResult
from agentiac.execution.graph import GraphLimits, validate_graph
from agentiac.execution.messages import Evidence, verify_evidence
from agentiac.execution.store import ExecutionStore


def node(name, *dependencies):
    return TaskSpecV1(name, dependencies, 'researcher', (), ('evidence',), 'inspect', (), 5)


class GraphTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.store = ExecutionStore(self.root / 'ledger.sqlite')
        self.spec = RunSpecV1('repo', 'a' * 40, 'profile', 'goal', 'read_only', 60)

    def test_reject_cycles_unknown_parents_scope_and_depth(self):
        for tasks in ((node('a', 'b'), node('b', 'a')), (node('a', 'missing'),),
                      (node('a'), node('a')), (replace(node('a'), write_scope=('src',)),),
                      (node('a'), node('b', 'a'), node('c', 'b'))):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                validate_graph(tasks, self.spec, GraphLimits(max_depth=2))

    def test_two_workers_in_parallel_and_dependency_after_both(self):
        plan = validate_graph((node('left'), node('right'), node('join', 'left', 'right')),
                              self.spec, GraphLimits(max_live=2))
        run = self.store.submit(self.spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                policy_rev='policy')
        seen = []
        barrier = Barrier(2, timeout=3)
        mutex = Lock()

        def execute(task, attempt, deadline):
            if task.id != 'join':
                barrier.wait()
            with mutex:
                seen.append(task.id)
            return StageResult(True)

        runner = InvestigationCoordinator(self.store, self.root / 'lock', execute, lambda key: None, plan=plan)
        self.assertEqual(runner.run(run.run_id).state, 'succeeded')
        self.assertEqual(set(seen[:2]), {'left', 'right'})
        self.assertEqual(seen[2], 'join')

    def test_runnable_queue_rotates_roles_and_respects_role_limit(self):
        tasks = (node('first'), node('second'), replace(node('check'), role='reviewer'))
        plan = validate_graph(tasks, self.spec, GraphLimits(max_live=2, role_live=(('researcher', 1),)),
                              roles=('researcher', 'reviewer'))
        states = {task.id: 'ready' for task in tasks}
        self.assertEqual([task.id for task in plan.runnable(states, (), after_role='researcher')],
                         ['check', 'first'])
        self.assertEqual([task.id for task in plan.runnable(states, ('researcher',))], ['check'])

    def test_wall_budget_is_checked_before_starting_workers(self):
        self.store.clock = lambda: 10
        run = self.store.submit(self.spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                policy_rev='policy')
        self.store.clock = lambda: 80
        plan = validate_graph((node('root'),), self.spec, GraphLimits())
        coordinator = InvestigationCoordinator(self.store, self.root / 'lock',
                                              lambda *args: self.fail('started after deadline'),
                                              lambda key: None, plan=plan)
        self.assertEqual(coordinator.run(run.run_id).state, 'failed')

    def test_evidence_verifies_byte_hash_git_reference_and_scope(self):
        import hashlib

        data = b'alpha\nbeta\n'
        claim = Evidence('finding', 'source', 'repo', 'a' * 40, 'lib/code.py', 1, 2,
                         hashlib.sha256(data).hexdigest(), 'researcher', 'supports')
        self.assertEqual(verify_evidence(claim, self.spec, ('lib',), lambda path: data).evidence, claim)
        for changed in (replace(claim, path='elsewhere/code.py'), replace(claim, line_to=3),
                        replace(claim, artifact_sha256='0' * 64), replace(claim, base_commit='b' * 40)):
            with self.assertRaises(ValueError):
                verify_evidence(changed, self.spec, ('lib',), lambda path: data)

    def test_replan_carries_results_and_records_contradiction_on_restart(self):
        import hashlib

        plan = validate_graph((node('left'), node('right')), self.spec, GraphLimits(max_live=2),
                              {'left': ('src',), 'right': ('src',)})
        run = self.store.submit(self.spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                policy_rev='policy')
        calls = []
        content = b'fixture\n'
        checksum = hashlib.sha256(content).hexdigest()

        def execute(task, attempt, deadline):
            calls.append(task.id)
            claim = Evidence('finding', 'source', 'repo', self.spec.base_commit, 'src/file', 1, 1, checksum,
                             task.id, 'refutes' if task.id == 'right' else 'supports')
            report = verify_evidence(claim, self.spec, ('src',), lambda path: content)
            return StageResult(True, evidence=(report,))

        def replan(old, revision, contradictions, messages):
            self.assertEqual(contradictions, ('finding',))
            if revision > 1:
                return None
            scopes = {**dict(old.scopes), 'followup': ('src',)}
            return validate_graph((*old.tasks, node('followup', 'left', 'right')), self.spec, old.limits, scopes)

        coordinator = InvestigationCoordinator(self.store, self.root / 'lock', execute, lambda key: None,
                                               plan=plan, replan=replan)
        self.assertEqual(coordinator.run(run.run_id).state, 'needs_attention')
        self.assertEqual(self.store.graph_revision(run.run_id), 2)
        self.assertEqual(set(calls), {'left', 'right', 'followup'})
        self.assertEqual(self.store.task_artifact(run.run_id, 'left', graph_rev=1),
                         self.store.task_artifact(run.run_id, 'left', graph_rev=2))
        self.assertEqual(len(self.store.investigation_messages(run.run_id)), 3)
        reopened = ExecutionStore(self.store.path)
        again = InvestigationCoordinator(reopened, self.root / 'lock', lambda *args: self.fail('spawned again'),
                                         lambda key: None, plan=plan)
        self.assertEqual(again.run(run.run_id, resume=True).state, 'needs_attention')
        self.assertEqual(len(reopened.investigation_messages(run.run_id)), 3)
        self.assertTrue(any(event.reason_code == 'evidence_contradicted' for event in reopened.events(run.run_id).items))

    def test_reconcile_unknown_and_skip_failed_descendants(self):
        plan = validate_graph((node('root'), node('child', 'root')), self.spec, GraphLimits(max_attempts=1))
        run = self.store.submit(self.spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                policy_rev='policy')
        launched = []
        keys = []

        def execute(task, attempt, deadline):
            launched.append(task.id)
            keys.append(attempt.start_key)
            return StageResult(None)

        coordinator = InvestigationCoordinator(self.store, self.root / 'lock', execute, lambda key: None, plan=plan)
        self.assertEqual(coordinator.run(run.run_id).state, 'needs_attention')
        self.assertEqual(self.store.task(run.run_id, 1, 'child')['state'], 'blocked')

        def reconcile(key):
            self.assertEqual(key, keys[0])
            return StageResult(False)

        coordinator = InvestigationCoordinator(self.store, self.root / 'lock', execute, reconcile, plan=plan)
        self.assertEqual(coordinator.run(run.run_id, resume=True).state, 'failed')
        self.assertEqual(launched, ['root'])
        self.assertEqual(self.store.task(run.run_id, 1, 'child')['state'], 'skipped')

    def test_message_replay_conflict_and_batch_rollback(self):
        import hashlib
        from agentiac.execution.contracts import Conflict
        from agentiac.execution.messages import Message

        plan = validate_graph((node('root'), node('child', 'root'), node('outside')), self.spec,
                              GraphLimits(max_messages_per_task=2), {'root': ('src',), 'child': (), 'outside': ()})
        run = self.store.submit(self.spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                policy_rev='policy')
        epoch = self.store.claim_owner(run.run_id, owner='owner', expected_epoch=0)
        owned = {'owner': 'owner', 'epoch': epoch}
        self.store.cas_transition(run.run_id, run.revision, 'active', **owned)
        self.store.accept_investigation(run.run_id, 1, plan, **owned, reason='investigation')
        attempt, session = self.store.start_attempt(run.run_id, 1, 'root', 0, **owned, start_key=str(uuid4()),
                                                    runtime_pin='pin', config_id='conf', config_ref='conf')
        self.store.transition_session(session.session_id, session.revision, 'starting', **owned)
        data = b'fixture'
        checksum = hashlib.sha256(data).hexdigest()
        claim = Evidence('finding', 'source', 'repo', self.spec.base_commit, 'src/file', None, None,
                         checksum, 'root', 'supports')
        item = verify_evidence(claim, self.spec, ('src',), lambda path: data)
        msg = Message(str(uuid4()), run.run_id, 1, 'root', attempt.attempt_no, 'child', 'evidence', checksum)
        unauthorized = replace(msg, message_id=str(uuid4()), to_task='outside')
        with self.assertRaises(Conflict):
            self.store.publish_evidence(((msg, item), (unauthorized, item)), **owned)
        self.assertEqual(self.store.investigation_messages(run.run_id), ())
        first = self.store.publish_message(msg, evidence=item, **owned)
        self.assertEqual(self.store.publish_message(msg, evidence=item, **owned), first)
        with self.assertRaises(Conflict):
            self.store.publish_message(replace(msg, summary_code='changed'), evidence=item, **owned)
        self.assertEqual(len(self.store.investigation_messages(run.run_id)), 1)




@unittest.skipUnless(os.environ.get('AGENTIAC_SANDBOX_TEST') == '1', 'requires pinned local Docker image')
class DockerInvestigationTests(unittest.TestCase):
    def test_cli_uses_read_only_scoped_workers_and_records_evidence(self):
        import contextlib
        import fcntl
        import io
        import json
        import pwd
        import subprocess
        from types import SimpleNamespace
        from unittest.mock import patch

        import yaml
        from agentiac import adapters, agent_sandbox, command, declared
        from agentiac.execution import service as service_module

        image = subprocess.check_output([*agent_sandbox.DOCKER, 'image', 'inspect', '--format',
                                         '{{.Id}}', declared.resource('eval:baseline')], text=True).strip()
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            repository = site / 'repo'
            repository.mkdir()
            (repository / 'allowed').mkdir()
            (repository / 'allowed/fixture').write_text('fixture\n')
            (repository / 'excluded').write_text('private\n')
            subprocess.run(['git', 'init', '-q', str(repository)], check=True)
            subprocess.run(['git', '-C', str(repository), 'add', '.'], check=True)
            subprocess.run(['git', '-C', str(repository), '-c', 'user.name=Fixture', '-c',
                            'user.email=fixture@example.invalid', 'commit', '-qm', 'base'], check=True)
            node_path = site / 'fixture-node'
            node_path.write_text("""#!/usr/bin/python3
import errno
import hashlib
import json
import pathlib
import sys
import time
assert sys.argv[sys.argv.index('--tools') + 1] == 'read'
path = pathlib.Path('/work/allowed/fixture')
assert path.read_text() == 'fixture\\n'
assert not pathlib.Path('/work/excluded').exists()
try:
    path.write_text('denied')
except OSError as error:
    assert error.errno == errno.EROFS
else:
    raise AssertionError('workspace is writable')
prompt = sys.stdin.read()
assert 'allowed/fixture' in prompt
time.sleep(0.7)
body = {'evidence': [{'claim_id': 'observed', 'path': 'allowed/fixture', 'line_from': 1, 'line_to': 1,
                      'artifact_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'result': 'supports'}]}
print(json.dumps({'type': 'message_end', 'message': {'role': 'assistant',
    'content': [{'type': 'text', 'text': json.dumps(body)}]}}))
""")
            node_path.chmod(0o755)
            install = site / 'pi'
            install.mkdir()
            (site / 'agents').mkdir()
            (site / 'secrets').mkdir()
            (site / 'secrets/gateway.env').write_text('LITELLM_CODE_KEY=fixture\n')
            actor = pwd.getpwuid(os.getuid()).pw_name
            policy = {'enabled': True, 'repos': [{'id': 'repo', 'checkout_root': str(repository),
                      'tool_profile': 'read_only', 'allowed_principals': [actor]}]}
            (site / 'agents/execution.yml').write_text(yaml.safe_dump(policy))
            goal = site / 'goal'
            goal.write_text('Inspect the allowed fixture')
            profile = site / 'profile'
            profile.write_text(json.dumps({'id': 'research', 'alias': 'fixture', 'image': image,
                'pin': adapters.tree_digest(install), 'scope': ['allowed'],
                'model': {'id': 'fixture', 'contextWindow': 4096}, 'investigation': {
                    'limits': {'max_live': 2, 'max_attempts': 1},
                    'tasks': [{'id': name, 'depends_on': [], 'scope': ['allowed'], 'timeout_s': 10}
                              for name in ('left', 'right')]}}))
            graph = SimpleNamespace(agents=[{'id': 'pi', 'allowed_paths': ['/v1/chat/completions']}])
            output = io.StringIO()
            service = service_module.ExecutionService(site)
            args = ['run', 'submit', '--repo', 'repo', '--profile', str(profile), '--goal', str(goal),
                    '--deadline', '30', '--request-id', str(uuid4())]
            pi = adapters.adapter('pi')
            try:
                with (patch.object(command, 'ROOT', site), patch.object(pi, 'require_installed', return_value=node_path),
                      patch.object(adapters, 'node_binary', return_value=node_path), patch.object(adapters, 'PI_TREE', install),
                      patch.object(agent_sandbox, '_local_alias', return_value=True),
                      patch.object(declared, 'load', return_value=graph),
                      patch.object(declared, 'gateway_url', return_value='http://127.0.0.1:9'),
                      contextlib.redirect_stdout(output), contextlib.redirect_stderr(output)):
                    self.assertEqual(command.main(args), 1)
                    self.assertIn('max_live=1', output.getvalue())
                    output.truncate(0)
                    output.seek(0)
                    marker = site / 'artifacts/gateway/admission.managed'
                    marker.parent.mkdir(parents=True)
                    with marker.open('wb') as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        self.assertEqual(command.main(args), 0, output.getvalue())
                run_id = json.loads(output.getvalue())['run_id']
                self.assertEqual(service.store.get(run_id).state, 'succeeded')
                reports = service.store.investigation_messages(run_id)
                self.assertEqual({envelope['from_task'] for envelope, report in reports}, {'left', 'right'})
                self.assertTrue(all(report['path'] == 'allowed/fixture' for _, report in reports))
                events = service.store.events(run_id).items
                starting = [event.seq for event in events if event.kind == 'session.state' and event.state_to == 'starting']
                exited = [event.seq for event in events if event.kind == 'session.state' and event.state_to == 'terminated']
                self.assertLess(max(starting), min(exited))
            finally:
                for path in service.backend.root.glob('*'):
                    receipt = service.backend.inspect(path.name)
                    if receipt.container_id:
                        service.backend._docker('container', 'rm', '-f', receipt.container_id)


class ServiceStageErrorAndFollowUpTests(unittest.TestCase):
    def _make_stages(self, tmp):
        from types import SimpleNamespace
        from agentiac.execution.service import LocalStages

        root = Path(tmp)
        service = SimpleNamespace(
            root=root,
            site=root,
            store=SimpleNamespace(
                graph_revision=lambda run_id: 1,
                investigation_plan=lambda run_id, rev: {
                    'tasks': [
                        {'id': 't1', 'depends_on': [], 'role': 'researcher', 'read_artifacts': [],
                         'write_artifacts': ['evidence'], 'tool_profile': 'inspect', 'scope': [], 'timeout_s': 30},
                        {'id': 't2', 'depends_on': [], 'role': 'researcher', 'read_artifacts': [],
                         'write_artifacts': ['evidence'], 'tool_profile': 'inspect', 'scope': [], 'timeout_s': 30},
                    ],
                    'scopes': {'t1': ['src/a.py', 'src/b.py'], 't2': ['src/a.py', 'src/b.py']},
                    'limits': {'max_tasks': 8, 'max_depth': 4, 'max_fanout': 4, 'max_live': 2, 'role_live': []},
                },
                investigation_messages=lambda run_id: [],
            ),
            runtime=SimpleNamespace(start=lambda spec, key: None),
        )
        run = SimpleNamespace(
            run_id='run-1',
            policy_rev='p1',
            profile_digest='d1',
            spec=SimpleNamespace(repo_id='repo', base_commit='a' * 40, deadline_s=60, mode='read_only'),
        )
        return LocalStages(service, run, {'profile': {'scope': ('src',), 'verify': ['true'], 'image': 'img'}, 'goal': 'goal'}, None)

    def test_follow_up_skips_first_unschedulable_contradiction_and_schedules_second(self):
        from agentiac.execution.graph import GraphLimits, TaskSpecV1, validate_graph
        from agentiac.execution.service import digest

        with tempfile.TemporaryDirectory() as tmp:
            stages = self._make_stages(tmp)
            claim1, claim2 = 'claim-one', 'claim-two'
            messages = [
                ({'from_task': 't1'}, {'claim_id': claim1, 'path': 'outside/x.py', 'result': 'supports'}),
                ({'from_task': 't2'}, {'claim_id': claim1, 'path': 'outside/x.py', 'result': 'refutes'}),
                ({'from_task': 't1'}, {'claim_id': claim2, 'path': 'src/a.py', 'result': 'supports'}),
                ({'from_task': 't2'}, {'claim_id': claim2, 'path': 'src/a.py', 'result': 'refutes'}),
            ]
            t1 = TaskSpecV1('t1', (), 'researcher', (), ('evidence',), 'inspect', (), 30)
            t2 = TaskSpecV1('t2', (), 'researcher', (), ('evidence',), 'inspect', (), 30)
            base_plan = validate_graph((t1, t2), stages.run.spec, GraphLimits(),
                                       {'t1': ('src/a.py', 'src/b.py'), 't2': ('src/a.py', 'src/b.py')},
                                       parent_scope=stages.profile['scope'])
            plan = stages.follow_up(base_plan, 1, (claim1, claim2), messages)
            self.assertIsNotNone(plan)
            expected_id = 'followup-' + digest(claim2)[:20]
            self.assertIn(expected_id, [task.id for task in plan.tasks])

    def test_research_pre_launch_vs_post_launch_errors(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from agentiac import adapters, agent_sandbox

        with tempfile.TemporaryDirectory() as tmp:
            stages = self._make_stages(tmp)
            task = SimpleNamespace(id='t1', role='researcher')
            attempt = SimpleNamespace(start_key='k1', graph_rev=1)

            with patch.object(stages, '_research_scope', side_effect=agent_sandbox.SandboxError('bad')):
                res = stages.research(task, attempt, time.time() + 30)
            self.assertIs(res.passed, False)
            self.assertEqual(res.proof, 'never-started')

            with (patch.object(stages, '_research_scope', return_value=('src/a.py',)),
                  patch.object(stages, '_native_settings', return_value={'alias': 'a', 'model': 'm', 'image': 'i', 'pin': 'p'}),
                  patch.object(stages, '_base', return_value=b''),
                  patch('agentiac.execution.service._archive', return_value={'src/a.py': ('h', 1)}),
                  patch('agentiac.execution.service.secrets.read_key', return_value='tok'),
                  patch.object(adapters, 'RunRequest', return_value=object()),
                  patch.object(stages.service.runtime, 'start', side_effect=OSError('post-launch'))):
                res2 = stages.research(task, attempt, time.time() + 30)
            self.assertIsNone(res2.passed)

    def test_research_uses_bounded_relay_and_strict_evidence_prompt(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            stages = self._make_stages(tmp)
            task = SimpleNamespace(id='t1', role='researcher')
            attempt = SimpleNamespace(start_key='k3', graph_rev=1)
            captured = []

            def fake_start(spec, key):
                captured.append(spec)
                return None

            with (patch.object(stages, '_research_scope', return_value=('src/a.py',)),
                  patch.object(stages, '_native_settings', return_value={'alias': 'a', 'model': 'm', 'image': 'i', 'pin': 'p'}),
                  patch.object(stages, '_base', return_value=b''),
                  patch('agentiac.execution.service._archive', return_value={'src/a.py': ('h', 1)}),
                  patch('agentiac.execution.service.secrets.read_key', return_value='tok'),
                  patch.object(stages.service.runtime, 'start', side_effect=fake_start)):
                stages.research(task, attempt, time.time() + 30)
            self.assertEqual(len(captured), 1)
            payload = captured[0].payload
            self.assertEqual(payload.profile.max_requests, 24)
            self.assertIn('no other top-level keys', payload.request.task['issue'])

    def test_run_stage_pre_launch_vs_post_launch_errors(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from agentiac import agent_sandbox

        with tempfile.TemporaryDirectory() as tmp:
            stages = self._make_stages(tmp)
            attempt = SimpleNamespace(start_key='k2')

            with patch.object(stages, '_native_settings', side_effect=agent_sandbox.SandboxError('bad')):
                res = stages.run_stage('planner', attempt, None, time.time() + 30)
            self.assertIs(res.passed, False)
            self.assertEqual(res.proof, 'never-started')

            with (patch.object(stages, '_native_settings', return_value={'alias': 'a', 'model': 'm', 'image': 'i', 'pin': 'p'}),
                  patch.object(stages, '_base', return_value=b''),
                  patch('agentiac.execution.service._archive', return_value={}),
                  patch('agentiac.execution.service.secrets.read_key', return_value='tok'),
                  patch.object(stages.service.runtime, 'start', side_effect=OSError('post-launch'))):
                res2 = stages.run_stage('planner', attempt, None, time.time() + 30)
            self.assertIsNone(res2.passed)

    def test_research_uses_bounded_relay_and_strict_evidence_prompt(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            stages = self._make_stages(tmp)
            task = SimpleNamespace(id='t1', role='researcher')
            attempt = SimpleNamespace(start_key='k3', graph_rev=1)
            captured = []

            def fake_start(spec, key):
                captured.append(spec)
                return None

            with (patch.object(stages, '_research_scope', return_value=('src/a.py',)),
                  patch.object(stages, '_native_settings', return_value={'alias': 'a', 'model': 'm', 'image': 'i', 'pin': 'p'}),
                  patch.object(stages, '_base', return_value=b''),
                  patch('agentiac.execution.service._archive', return_value={'src/a.py': ('h', 1)}),
                  patch('agentiac.execution.service.secrets.read_key', return_value='tok'),
                  patch.object(stages.service.runtime, 'start', side_effect=fake_start)):
                stages.research(task, attempt, time.time() + 30)
            self.assertEqual(len(captured), 1)
            payload = captured[0].payload
            self.assertEqual(payload.profile.max_requests, 24)
            self.assertIn('no other top-level keys', payload.request.task['issue'])
