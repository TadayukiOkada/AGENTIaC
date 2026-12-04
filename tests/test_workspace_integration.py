"""Isolated worktrees and fenced candidate publication."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest
from uuid import uuid4

from agentiac.execution.contracts import Conflict, RunSpecV1
from agentiac.execution.store import ExecutionStore
from agentiac.execution.workspaces import Change, WorkspaceManager, ordered_changes


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        (self.repo / 'one').write_text('old one')
        (self.repo / 'two').write_text('old two')
        self.git('add', '.')
        self.git('commit', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD')
        self.store = ExecutionStore(self.root / 'ledger.sqlite')
        spec = RunSpecV1('repo', self.base, 'profile', 'goal', 'workspace_write', 60)
        self.run = self.store.submit(spec, actor='actor', request_id=str(uuid4()), profile_digest='a' * 64,
                                     policy_rev='policy')
        epoch = self.store.claim_owner(self.run.run_id, owner='owner', expected_epoch=0)
        self.owned = {'owner': 'owner', 'epoch': epoch}
        self.run = self.store.cas_transition(self.run.run_id, self.run.revision, 'active', **self.owned)
        self.manager = WorkspaceManager(self.root / 'work', self.repo, self.run.run_id, self.base)

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), '-c', 'user.name=Fixture',
                                        '-c', 'user.email=fixture@example.invalid', *args], text=True).strip()

    def worker(self, task, files, *, base=None):
        return self.manager.freeze(task, base or self.base, {name: (data, False) for name, data in files.items()},
                                   tuple(files))

    def test_independent_commits_integrate_in_reproducible_order(self):
        left = self.worker('left', {'one': b'new one'})
        right = self.worker('right', {'two': b'new two'})
        result = self.manager.integrate((right, left))
        self.assertEqual(result, self.manager.integrate((left, right)))
        self.assertEqual((self.repo / 'one').read_text(), 'old one')
        intent = self.manager.intent(result)
        settled = self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating',
                                            integration=intent, **self.owned)
        self.assertEqual(self.manager.publish(self.store, settled, **self.owned).state, 'succeeded')
        self.assertEqual(self.git('rev-parse', self.manager.ref), result)

    def test_cancel_before_intent_and_external_ref_change(self):
        commit = self.manager.integrate((self.worker('left', {'one': b'new'}),))
        intent = self.manager.intent(commit)
        self.store.cancel(self.run.run_id, self.run.revision, actor='actor', request_id=str(uuid4()))
        with self.assertRaises(Conflict):
            self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating', integration=intent, **self.owned)
        self.assertIsNone(self.manager.current())

    def test_overlapping_prefix_needs_dependency_and_scope_checked(self):
        parts = (Change('left', ('src',)), Change('right', ('src/file',)))
        with self.assertRaises(ValueError):
            ordered_changes(parts)
        serial = ordered_changes(tuple(reversed(parts)), serialize_overlaps=True)
        self.assertEqual(serial[0].id, 'left')
        self.assertEqual(serial[1].depends_on, ('left',))
        self.assertEqual([item.id for item in ordered_changes((parts[0], Change('right', ('src/file',), ('left',))))],
                         ['left', 'right'])
        with self.assertRaises(ValueError):
            self.manager.freeze('outside', self.base, {'two': (b'new', False)}, ('one',))

    def test_cancel_and_ref_intent_have_one_winner(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        commit = self.manager.integrate((self.worker('left', {'one': b'new'}),))
        intent = self.manager.intent(commit)
        ready = Barrier(2, timeout=3)

        def cancel():
            ready.wait()
            try:
                self.store.cancel(self.run.run_id, self.run.revision, actor='actor', request_id=str(uuid4()))
                return 'cancel'
            except Conflict:
                return 'lost'

        def begin():
            ready.wait()
            try:
                self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating',
                                          integration=intent, **self.owned)
                return 'integration'
            except Conflict:
                return 'lost'

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(cancel), pool.submit(begin)]
            winner, = [future.result() for future in results if future.result() != 'lost']
        self.assertIsNone(self.manager.current())
        row = self.store.get(self.run.run_id)
        if winner == 'integration':
            self.assertEqual(self.manager.publish(self.store, row, **self.owned).state, 'succeeded')
        else:
            self.assertEqual(row.state, 'cancelling')
            self.assertIsNone(self.store.integration_intent(row.run_id))

    def test_recovery_old_new_and_external_ref(self):
        commit = self.manager.integrate((self.worker('left', {'one': b'new'}),))
        intent = self.manager.intent(commit)
        pending = self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating',
                                            integration=intent, **self.owned)
        with self.assertRaisesRegex(Conflict, 'integration_committed'):
            self.store.cancel(self.run.run_id, pending.revision, actor='actor', request_id=str(uuid4()))
        self.git('update-ref', self.manager.ref, self.base)
        result = self.manager.publish(self.store, pending, **self.owned)
        self.assertEqual(result.state, 'needs_attention')
        self.assertEqual(self.manager.current(), self.base)
        with self.assertRaisesRegex(Conflict, 'integration_committed'):
            self.store.cancel(self.run.run_id, result.revision, actor='actor', request_id=str(uuid4()))
        self.assertTrue((self.manager.root / 'integration').is_dir())

    def test_crash_after_ref_cas_recovers_without_second_write(self):
        from unittest.mock import patch

        commit = self.manager.integrate((self.worker('left', {'one': b'new'}),))
        pending = self.store.cas_transition(self.run.run_id, self.run.revision, 'integrating',
                                            integration=self.manager.intent(commit), **self.owned)

        class Crash(BaseException):
            pass

        original = self.manager.current
        calls = 0

        def read_ref():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise Crash
            return original()

        with patch.object(self.manager, 'current', side_effect=read_ref), self.assertRaises(Crash):
            self.manager.publish(self.store, pending, **self.owned)
        self.assertEqual(self.store.get(self.run.run_id).state, 'integrating')
        self.assertEqual(self.manager.current(), commit)
        with patch.object(self.manager, '_git', wraps=self.manager._git) as git:
            self.assertEqual(self.manager.publish(self.store, pending, **self.owned).state, 'succeeded')
            self.assertFalse(any('update-ref' in call.args for call in git.call_args_list))

    def test_driver_lease_matches_clean_checkpoint_and_pair_messages(self):
        from agentiac.execution.contracts import TaskSpecV1
        from agentiac.execution.messages import Message

        writer = TaskSpecV1('driver-left', (), 'executor', (), (), 'workspace', ('one',), 10)
        reader = TaskSpecV1('navigator-left', (), 'navigator', (), (), 'workspace', (), 10)
        other = TaskSpecV1('driver-other', (), 'executor', (), (), 'workspace', ('one',), 10)
        self.store.accept_graph(self.run.run_id, 1, (writer, reader, other), **self.owned,
                                roles=('executor', 'navigator'), recipes=('workspace',), reason='fixture')
        args = {'runtime_pin': 'pin', 'config_id': 'cfg', 'config_ref': 'cfg'}
        attempt, session = self.store.start_attempt(self.run.run_id, 1, writer.id, 0, **self.owned,
            start_key=str(uuid4()), workspace_id='shared', common_dir_id='common', lease_s=10, **args)
        _, read_session = self.store.start_attempt(self.run.run_id, 1, reader.id, 0, **self.owned,
                                                   start_key=str(uuid4()), **args)
        self.assertIsNone(self.store.lease(read_session.session_id))
        with self.assertRaises(Conflict):
            self.store.start_attempt(self.run.run_id, 1, other.id, 0, **self.owned,
                start_key=str(uuid4()), workspace_id='shared', common_dir_id='common', lease_s=10, **args)
        session = self.store.transition_session(session.session_id, session.revision, 'starting', **self.owned)
        self.manager.prepare()
        path = self.manager.snapshot('driver-fixture', self.base)
        reader_path = self.manager.snapshot('navigator-fixture', self.base)
        self.assertNotEqual(path.stat().st_ino, reader_path.stat().st_ino)
        with self.assertRaises(Conflict):
            self.manager.assert_handoff(self.store, session.session_id, path, self.base)
        msg = Message(str(uuid4()), self.run.run_id, 1, writer.id, attempt.attempt_no, reader.id,
                      'question', 'a' * 64)
        checksum = self.store.publish_pair_message(msg, **self.owned)
        self.assertEqual(self.store.publish_pair_message(msg, **self.owned), checksum)
        self.assertEqual(len(self.store.pair_messages(self.run.run_id, 1, reader.id)), 1)
        self.store.transition_session(session.session_id, session.revision, 'terminated', proof='exited', **self.owned)
        self.manager.assert_handoff(self.store, session.session_id, path, self.base)
        (path / 'one').write_text('dirty')
        with self.assertRaises(Conflict):
            self.manager.assert_handoff(self.store, session.session_id, path, self.base)

    def test_rename_out_of_scope_and_type_changes_are_rejected(self):
        for mutation in ('rename', 'symlink', 'submodule'):
            with self.subTest(mutation=mutation):
                self.manager.prepare()
                path = self.manager.snapshot('invalid-' + mutation, self.base)
                if mutation == 'rename':
                    self.manager._git(path, 'mv', 'one', 'moved')
                elif mutation == 'symlink':
                    (path / 'one').unlink()
                    (path / 'one').symlink_to('two')
                    self.manager._git(path, 'add', 'one')
                else:
                    self.manager._git(path, 'update-index', '--cacheinfo', '160000', self.base, 'one')
                tree = self.manager._git(path, 'write-tree').stdout.decode().strip()
                bad = self.manager._commit(path, tree, self.base, 'invalid')
                with self.assertRaises(ValueError):
                    self.manager._delta(self.base, bad, ('one', 'two'))


@unittest.skipUnless(os.environ.get('AGENTIAC_SANDBOX_TEST') == '1', 'requires pinned local Docker image')
class DockerWorkspaceTests(unittest.TestCase):
    setUp = WorkspaceTests.setUp
    git = WorkspaceTests.git

    def test_cli_parallel_pair_workspaces_verify_review_and_publish(self):
        import contextlib
        import fcntl
        import io
        import json
        import pwd
        from types import SimpleNamespace
        from unittest.mock import patch

        import yaml
        from agentiac import adapters, agent_sandbox, command, declared
        from agentiac.execution.service import ExecutionService

        site = self.root
        node = site / 'fixture-node'
        node.write_text("""#!/usr/bin/python3
import errno, json, pathlib, re, sys, time
prompt = sys.stdin.read()
work = pathlib.Path('/work')
target = 'one' if 'Partition left' in prompt else 'two'
if prompt.startswith('Implement'):
    revision = 'revised ' if 'prior candidate was rejected' in prompt else 'new '
    (work / target).write_text(revision + target)
    time.sleep(0.8)
    raise SystemExit(0)
if prompt.startswith('Investigate'):
    assert sys.argv[sys.argv.index('--tools') + 1] == 'read'
    assert (work / target).read_text() == 'old ' + target
    try:
        (work / target).write_text('forbidden')
    except OSError as error:
        assert error.errno == errno.EROFS
    else:
        raise AssertionError('navigator checkout is writable')
    time.sleep(0.4)
    response = {'kind': 'proposal', 'text': 'fixture proposal'}
else:
    candidate = re.search(r'candidate ([a-f0-9]{40})', prompt).group(1)
    assert sys.argv[sys.argv.index('--tools') + 1] == 'read'
    values = [(work / name).read_text() for name in ('one', 'two')]
    assert values in (['new one', 'new two'], ['revised one', 'revised two'])
    response = {'accepted': values[0].startswith('revised'), 'candidate': candidate}
print(json.dumps({'type': 'message_end', 'message': {'role': 'assistant',
      'content': [{'type': 'text', 'text': json.dumps(response)}]}}))
""")
        node.chmod(0o755)
        install = site / 'pi'
        install.mkdir()
        image = subprocess.check_output([*agent_sandbox.DOCKER, 'image', 'inspect', '--format',
                                         '{{.Id}}', declared.resource('eval:baseline')], text=True).strip()
        (site / 'agents').mkdir()
        (site / 'secrets').mkdir()
        (site / 'secrets/gateway.env').write_text('LITELLM_CODE_KEY=fixture\n')
        actor = pwd.getpwuid(os.getuid()).pw_name
        (site / 'agents/execution.yml').write_text(yaml.safe_dump({'enabled': True, 'repos': [
            {'id': 'repo', 'checkout_root': str(self.repo), 'tool_profile': 'workspace_write',
             'allowed_principals': [actor]}]}))
        (site / 'goal').write_text('Update both fixtures')
        profile = site / 'profile.json'
        profile.write_text(json.dumps({'id': 'pair', 'alias': 'fixture', 'image': image,
            'pin': adapters.tree_digest(install), 'scope': ['one', 'two'],
            'model': {'id': 'fixture', 'contextWindow': 4096},
            'verify': ['/usr/bin/python3', '-c',
                       'from pathlib import Path; assert all(Path(n).read_text() in ("new " + n, "revised " + n) for n in ("one", "two"))'],
            'workspaces': {'max_live': 3, 'drivers': [
                {'id': name, 'scope': [path], 'depends_on': [], 'goal': 'Change the fixture'}
                for name, path in (('left', 'one'), ('right', 'two'))]}}))
        graph = SimpleNamespace(agents=[{'id': 'pi', 'allowed_paths': ['/v1/chat/completions']}])
        output = io.StringIO()
        service = ExecutionService(site)
        pi = adapters.adapter('pi')
        marker = site / 'artifacts/gateway/admission.managed'
        marker.parent.mkdir(parents=True)
        arguments = ['run', 'submit', '--repo', 'repo', '--profile', str(profile), '--goal', str(site / 'goal'),
                     '--request-id', str(uuid4()), '--deadline', '45']
        try:
            with (marker.open('wb') as gate, patch.object(command, 'ROOT', site),
                  patch.object(pi, 'require_installed', return_value=node),
                  patch.object(adapters, 'node_binary', return_value=node), patch.object(adapters, 'PI_TREE', install),
                  patch.object(agent_sandbox, '_local_alias', return_value=True),
                  patch.object(declared, 'load', return_value=graph),
                  patch.object(declared, 'gateway_url', return_value='http://127.0.0.1:9'),
                  contextlib.redirect_stdout(output), contextlib.redirect_stderr(output)):
                fcntl.flock(gate, fcntl.LOCK_EX)
                self.assertEqual(command.main(arguments), 0, output.getvalue())
            run = json.loads(output.getvalue())
            self.assertEqual(run['state'], 'succeeded', str(service.store.events(run['run_id']).items))
            manager = WorkspaceManager(service.root / 'workspaces' / run['run_id'], self.repo,
                                       run['run_id'], self.base)
            self.assertEqual(self.git('show', manager.ref + ':one'), 'revised one')
            self.assertEqual(self.git('show', manager.ref + ':two'), 'revised two')
            self.assertEqual(service.store.graph_revision(run['run_id']), 2)
            self.assertNotEqual(service.store.task_artifact(run['run_id'], 'workspace-verify', graph_rev=1),
                                service.store.task_artifact(run['run_id'], 'workspace-verify', graph_rev=2))
            self.assertEqual(self.git('rev-parse', 'HEAD'), self.base)
            self.assertEqual(self.git('status', '--porcelain'), '')
            for task in ('driver-left', 'driver-right'):
                self.assertEqual(service.store.pair_messages(run['run_id'], 1, task)[0]['kind'], 'proposal')
        finally:
            for path in service.backend.root.glob('*'):
                receipt = service.backend.inspect(path.name)
                if receipt.container_id:
                    service.backend._docker('container', 'rm', '-f', receipt.container_id)


class WorkspacePlanOrderTests(unittest.TestCase):
    def test_workspace_plan_orders_navigator_before_driver(self):
        from agentiac.execution.service import _workspace_plan

        profile = {
            'scope': ('src',),
            'workspaces': {'max_live': 1, 'drivers': [{'id': 'alpha', 'scope': ['src/a'], 'depends_on': [], 'goal': 'alpha'}]},
        }
        plan, _, _ = _workspace_plan(profile, 60)
        ids = [task.id for task in plan.tasks]
        self.assertLess(ids.index('navigator-alpha'), ids.index('driver-alpha'))
        driver = next(task for task in plan.tasks if task.id == 'driver-alpha')
        self.assertIn('navigator-alpha', driver.depends_on)

    def test_workspace_manager_prepare_enforces_private_modes(self):
        import stat

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / 'repo'
            repo.mkdir()
            subprocess.run(['git', '-C', str(repo), 'init', '-q', '-b', 'main'], check=True)
            (repo / 'f.txt').write_text('hello\n')
            subprocess.run(['git', '-C', str(repo), 'add', 'f.txt'], check=True)
            subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t',
                            'commit', '-q', '-m', 'init'], check=True)
            base = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            old_umask = os.umask(0o002)
            run_id = str(uuid4())
            try:
                manager = WorkspaceManager(root / 'workspaces' / run_id, repo, run_id, base)
                manager.prepare()
            finally:
                os.umask(old_umask)
            self.assertEqual(stat.S_IMODE((root / 'workspaces').stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((root / 'workspaces' / run_id / 'prepare.lock').stat().st_mode), 0o600)

    def test_workspace_prompt_scopes_navigator_and_forbids_extra_keys(self):
        from types import SimpleNamespace
        from agentiac.execution.service import WorkspaceStages
        from agentiac.execution.workspaces import Change

        stages = WorkspaceStages(
            SimpleNamespace(),
            SimpleNamespace(run_id='r1'),
            {'profile': {'scope': ('src',)}, 'goal': 'goal'},
            None,
            manager=None,
            changes=[Change('text', ('src/text.py', 'tests/test_text.py'), ())],
            descriptions={'text': 'add reverse_words'},
        )
        nav = stages._workspace_prompt(SimpleNamespace(id='navigator-text', role='navigator'),
                                       SimpleNamespace(graph_rev=1), 'a' * 40)
        self.assertIn("['src/text.py', 'tests/test_text.py']", nav)
        self.assertIn('no other keys', nav)
        rev = stages._workspace_prompt(SimpleNamespace(id='workspace-review', role='reviewer'),
                                       SimpleNamespace(graph_rev=1), 'a' * 40)
        self.assertIn('no other keys', rev)
