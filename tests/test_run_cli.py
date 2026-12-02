"""Exercise the public parser and its disabled default."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentiac import command


class WorkflowCLITests(unittest.TestCase):
    def test_help_exposes_managed_workflow_commands(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exited:
            command.main(['run', '--help'])
        self.assertEqual(exited.exception.code, 0)
        for verb in ('submit', 'show', 'events', 'cancel', 'resume'):
            self.assertIn(verb, output.getvalue())

    def test_disabled_site_does_not_create_execution_state(self):
        with (tempfile.TemporaryDirectory() as temporary,
              patch.object(command, 'ROOT', Path(temporary))):
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                code = command.main(['run', 'resume', 'b3204a29-152d-44e1-9d44-027764845c19'])
            self.assertEqual(code, 1)
            self.assertIn('disabled', output.getvalue())
            self.assertEqual(list(Path(temporary).iterdir()), [])


def _fixture_node(path):
    path.write_text("""#!/usr/bin/python3
import json
import pathlib
import re
import sys

work = pathlib.Path('/work')
prompt = sys.stdin.read()
result = work / '.agentiac-result.json'
if prompt.startswith('Plan this goal'):
    result.write_text(json.dumps({'steps': ['Update the file']}))
elif prompt.startswith('Complete this goal'):
    (work / 'source.txt').write_text('candidate')
elif prompt.startswith('Review the frozen candidate'):
    assert (work / 'source.txt').read_text() == 'candidate'
    checksum = re.search(r'candidate ([a-f0-9]{64})', prompt).group(1)
    result.write_text(json.dumps({'accepted': True, 'candidate': checksum}))
else:
    raise ValueError('unexpected fixture prompt')
""")
    path.chmod(0o755)


@unittest.skipUnless(os.environ.get('AGENTIAC_SANDBOX_TEST') == '1', 'requires pinned local Docker image')
class DockerWorkflowCLITests(unittest.TestCase):
    def test_cli_runs_serial_workflow_against_isolated_fixture(self):
        import json
        import pwd
        import subprocess
        from types import SimpleNamespace
        from uuid import uuid4

        import yaml
        from agentiac import adapters, agent_sandbox, declared
        from agentiac.execution.service import ExecutionService

        image = subprocess.check_output([*agent_sandbox.DOCKER, 'image', 'inspect', '--format',
                                         '{{.Id}}', declared.resource('eval:baseline')], text=True).strip()
        with tempfile.TemporaryDirectory() as temporary:
            site = Path(temporary)
            repo = site / 'repo'
            repo.mkdir()
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            (repo / 'source.txt').write_text('original')
            subprocess.run(['git', '-C', str(repo), 'add', 'source.txt'], check=True)
            subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Fixture', '-c',
                            'user.email=fixture@example.invalid', 'commit', '-qm', 'base'], check=True)
            node = site / 'fixture-node'
            _fixture_node(node)
            install = site / 'install'
            install.mkdir()
            (site / 'agents').mkdir()
            (site / 'secrets').mkdir()
            (site / 'secrets/gateway.env').write_text('LITELLM_MASTER_KEY=fixture\n')
            actor = pwd.getpwuid(os.getuid()).pw_name
            policy = {'enabled': True, 'repos': [{'id': 'repo', 'checkout_root': str(repo),
                      'tool_profile': 'workspace_write', 'allowed_principals': [actor]}]}
            (site / 'agents/execution.yml').write_text(yaml.safe_dump(policy))
            goal = site / 'goal'
            goal.write_text('Update the fixture')
            profile = site / 'profile.json'
            profile.write_text(json.dumps({'id': 'serial', 'alias': 'fixture', 'image': image,
                'pin': adapters.tree_digest(install), 'scope': ['source.txt'],
                'model': {'id': 'fixture', 'contextWindow': 4096},
                'verify': ['/usr/bin/python3', '-c',
                           'from pathlib import Path; assert Path("source.txt").read_text() == "candidate"']}))
            graph = SimpleNamespace(agents=[{'id': 'pi', 'allowed_paths': ['/v1/chat/completions']}])
            pi = adapters.adapter('pi')
            output = io.StringIO()
            key = str(uuid4())
            arguments = ['run', 'submit', '--repo', 'repo', '--profile', str(profile),
                         '--goal', str(goal), '--request-id', key, '--deadline', '30']
            service = ExecutionService(site)
            run = None
            try:
                with (patch.object(command, 'ROOT', site), patch.object(pi, 'require_installed', return_value=node),
                      patch.object(adapters, 'node_binary', return_value=node), patch.object(adapters, 'PI_TREE', install),
                      patch.object(agent_sandbox, '_local_alias', return_value=True),
                      patch.object(declared, 'load', return_value=graph),
                      patch.object(declared, 'gateway_url', return_value='http://127.0.0.1:9'),
                      contextlib.redirect_stdout(output), contextlib.redirect_stderr(output)):
                    self.assertEqual(command.main(arguments), 0, output.getvalue())
                    run = json.loads(output.getvalue().splitlines()[-1])
                    self.assertEqual(run['state'], 'succeeded', output.getvalue())
                    self.assertEqual(command.main(arguments), 0)
                    self.assertEqual(json.loads(output.getvalue().splitlines()[-1])['run_id'], run['run_id'])
                self.assertEqual((repo / 'source.txt').read_text(), 'original')
                artifact = service.store.task_artifact(run['run_id'], 'executor')
                for role in ('verifier', 'reviewer'):
                    self.assertEqual(service.store.task_artifact(run['run_id'], role), artifact)
            finally:
                if run:
                    for role in ('planner', 'executor', 'reviewer'):
                        pair = service.store.latest_attempt(run['run_id'], 1, role)
                        receipt = service.runtime.inspect(pair[0].start_key) if pair else None
                        if receipt and receipt.container_id:
                            service.backend._docker('container', 'rm', '-f', receipt.container_id)
