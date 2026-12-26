"""Daily pi launch isolation and repository-scoped resume, with a local pi stub."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'scripts'))
from agentiac import command

LAUNCH = """
import os
from pathlib import Path
import sys
import agent

root = Path(os.environ['DAILY_FIXTURE'])
agent.ROOT = root
agent.STATE = root / 'artifacts/agents/pi-daily'
agent.PICKS = agent.STATE / 'local-any'
agent.SKILLS = root / 'agents/skills'
agent.HOME = root / 'user-home'
agent.WORKTREES = root / 'worktrees'
agent.NODE = Path(sys.executable)
agent.PI = root / 'pi_stub.py'
agent.target = lambda alias: None
agent.read_key = lambda *args: 'fixture-key'
agent.gateway = lambda: 'http://gateway.invalid'
agent.main()
"""

PI_STUB = """
import json
import os
from pathlib import Path
import sys
import time

directory = Path(os.environ['PI_CODING_AGENT_DIR'])
barrier = Path(os.environ['DAILY_FIXTURE']) / 'barrier'
if os.environ.get('DAILY_WAIT'):
    (barrier / directory.name).touch()
    deadline = time.monotonic() + 15
    while len(list(barrier.iterdir())) < 2:
        if time.monotonic() > deadline:
            raise SystemExit('parallel launch did not arrive')
        time.sleep(0.01)
print(json.dumps({
    'directory': str(directory),
    'cwd': str(Path.cwd()),
    'argv': sys.argv[1:],
    'router': os.environ.get('AGENTIAC_ROUTER'),
    'loop_log': os.environ.get('AGENTIAC_LOOP_GUARD_LOG'),
    'compaction_log': os.environ.get('AGENTIAC_COMPACTION_GUARD_LOG'),
}))
"""


class DailyLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / 'artifacts/agents/pi-daily'
        self.state.mkdir(parents=True)
        self.repo = self.make_repo(self.root / 'original' / 'repo')
        self.worktrees = self.root / 'worktrees'
        self.worktrees.mkdir()
        (self.root / 'barrier').mkdir()
        self.config = self.root / 'agents/pi'
        self.config.mkdir(parents=True)
        models = [{'id': name, 'name': name, 'contextWindow': window, 'maxTokens': maximum}
                  for name, window, maximum in [('low', 65536, 8192), ('high', 32768, 4096), ('fixed', 16384, 2048)]]
        (self.config / 'models.json').write_text(json.dumps({'providers': {'local-infra': {'models': models}}}))
        (self.config / 'router.json').write_text(json.dumps({
            'low': 'low', 'high': 'high', 'cloud_repos': [], 'threshold': 500,
        }))
        (self.root / 'pi_stub.py').write_text(PI_STUB)

    @staticmethod
    def git(repo, *args):
        return subprocess.run(
            ['git', '-C', str(repo), *args], check=True, capture_output=True, text=True,
        ).stdout.strip()

    def make_repo(self, path):
        path.mkdir(parents=True)
        self.git(path, 'init', '-q')
        self.git(path, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit',
                 '--quiet', '--allow-empty', '-m', 'fixture')
        return path

    def start(self, *args, wait=False):
        env = {**os.environ, 'DAILY_FIXTURE': str(self.root), 'PYTHONPATH': str(CODE / 'scripts')}
        if wait:
            env['DAILY_WAIT'] = '1'
        process = subprocess.Popen(
            [sys.executable, '-c', LAUNCH, '--repo', str(self.repo), *args],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(self.close_process, process)
        return process

    @staticmethod
    def close_process(process):
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)

    def result(self, process):
        stdout, stderr = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 0, stderr)
        return json.loads(stdout.splitlines()[-1])

    def test_parallel_router_and_fixed_launches_keep_private_configs_and_shared_log_paths(self):
        original_settings = '{"quietStartup": true}\n'
        (self.state / 'settings.json').write_text(original_settings)
        router = self.start('--alias', 'router', '--loop-guard', wait=True)
        fixed = self.start('--alias', 'fixed', wait=True)
        routed, direct = self.result(router), self.result(fixed)

        self.assertNotEqual(routed['directory'], direct['directory'])
        self.assertNotEqual(routed['cwd'], direct['cwd'])
        for launch, aliases, reserve in ((routed, ['low', 'high'], 8192), (direct, ['fixed'], 4096)):
            run = Path(launch['directory'])
            self.assertEqual(run.parent, self.state.with_name('runs'))
            self.assertEqual(stat.S_IMODE(run.stat().st_mode), 0o700)
            models = json.loads((run / 'models.json').read_text())['providers']['local-infra']['models']
            self.assertEqual([model['id'] for model in models], aliases)
            settings = json.loads((run / 'settings.json').read_text())
            self.assertTrue(settings['quietStartup'])
            self.assertEqual(settings['compaction']['reserveTokens'], reserve)
            self.assertFalse((run / 'mcp.json').exists())
            self.assertEqual(launch['compaction_log'], str(self.state / 'compaction-guard-log.jsonl'))
            metadata = json.loads((run / 'launch.json').read_text())
            self.assertEqual(metadata['id'], run.name)
            self.assertEqual(metadata['schema_version'], 1)
            self.assertEqual(metadata['git_common_dir'], str(self.repo / '.git'))
            self.assertEqual(metadata['cwd'], launch['cwd'])
            self.assertIn(run.name, Path(launch['cwd']).name)
            for file in run.iterdir():
                self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
        router_path = Path(routed['router'])
        self.assertEqual(router_path.parent, Path(routed['directory']))
        self.assertEqual(json.loads(router_path.read_text())['log'], str(self.state / 'router-log.jsonl'))
        self.assertEqual(routed['loop_log'], str(self.state / 'loop-guard-log.jsonl'))
        self.assertIsNone(direct['router'])
        self.assertEqual((self.state / 'settings.json').read_text(), original_settings)
        self.assertFalse((self.state / 'models.json').exists())

    def write_session(self, directory, identifier, cwd, modified):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{identifier}.jsonl'
        path.write_text(json.dumps({'type': 'session', 'id': identifier, 'cwd': str(cwd)}) + '\n')
        os.utime(path, (modified, modified))
        return path

    def test_resume_uses_same_repo_with_linked_worktree_and_ignores_corrupt_run(self):
        saved = self.root / 'linked'
        self.git(self.repo, 'worktree', 'add', '--quiet', '--detach', str(saved))
        other = self.make_repo(self.root / 'another' / self.repo.name)
        legacy = self.state / 'sessions' / 'fixture'
        original = self.write_session(legacy, 'legacy-id', saved, 100)
        original_bytes = original.read_bytes()
        self.write_session(legacy, 'foreign-id', other, 400)

        launched = self.result(self.start('--alias', 'fixed', '--in-place'))
        run = Path(launched['directory'])
        newest = self.write_session(run / 'sessions', 'modern-id', self.repo, 200)
        bad_run = run.parent / 'broken'
        self.write_session(bad_run / 'sessions', 'bad-id', saved, 300)
        (bad_run / 'launch.json').write_text('{')

        latest = self.result(self.start('--alias', 'fixed', '--resume'))
        self.assertEqual(latest['argv'][-2:], ['--session', str(newest)])
        prior = self.result(self.start('--alias', 'fixed', '--resume-id', 'legacy-id'))
        self.assertEqual(prior['argv'][-2:], ['--session', str(original)])
        self.assertEqual(prior['cwd'], str(saved))
        self.assertEqual(original.read_bytes(), original_bytes)
        self.assertFalse((Path(prior['directory']) / 'sessions').exists())
        foreign = self.start('--alias', 'fixed', '--resume-id', 'foreign-id')
        _, stderr = foreign.communicate(timeout=30)
        self.assertNotEqual(foreign.returncode, 0)
        self.assertIn('for this repository', stderr)

    def test_conflicting_pi_flags_are_rejected_before_a_run_is_allocated(self):
        for flags in (('--session=anything',), ('--session-dir=/tmp/sessions',), ('-c',),
                      ('--no-session',), ('--fork', 'other')):
            with self.subTest(flags=flags):
                process = self.start('--resume', '--', *flags)
                _, stderr = process.communicate(timeout=30)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn('cannot be combined', stderr)
        self.assertFalse(self.state.with_name('runs').exists())

    def test_agent_dir_is_refused_so_the_generated_profile_stays_in_force(self):
        for flags in (('--agent-dir', '/tmp/other'), ('--agent-dir=/tmp/other',)):
            with self.subTest(flags=flags):
                process = self.start('--', *flags)
                _, stderr = process.communicate(timeout=30)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn('--agent-dir is chosen by this launcher', stderr)
        self.assertFalse(self.state.with_name('runs').exists())

    def test_saved_mcp_config_is_copied_privately_into_each_run(self):
        original_mcp = '{"mcpServers": {"demo": {"command": "echo"}}}\n'
        (self.state / 'mcp.json').write_text(original_mcp)
        router = self.start('--alias', 'router', wait=True)
        fixed = self.start('--alias', 'fixed', wait=True)
        for launch in (self.result(router), self.result(fixed)):
            mcp_path = Path(launch['directory']) / 'mcp.json'
            self.assertTrue(mcp_path.is_file())
            self.assertEqual(json.loads(mcp_path.read_text()), json.loads(original_mcp))
            self.assertEqual(stat.S_IMODE(mcp_path.stat().st_mode), 0o600)
        self.assertEqual((self.state / 'mcp.json').read_text(), original_mcp)

    def test_invalid_saved_mcp_config_fails_before_launch(self):
        for payload, expected in (('{', 'is not valid JSON'), ('[]', 'must contain a JSON object')):
            with self.subTest(payload=payload):
                (self.state / 'mcp.json').write_text(payload)
                process = self.start('--alias', 'fixed')
                _, stderr = process.communicate(timeout=30)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn('mcp.json', stderr)
                self.assertIn(expected, stderr)

    def test_public_code_parser_passes_the_exact_session_id(self):
        args = command.build_parser().parse_args(['code', str(self.repo), '--resume-id', 'test-id'])
        args.extra = []
        self.assertEqual(command.code(args)[-2:], ['--resume-id', 'test-id'])

    def test_personal_home_resources_stay_isolated_without_daily_declaration(self):
        user_pi = self.root / 'user-home/.pi/agent'
        (user_pi / 'skills/shared-skill').mkdir(parents=True)
        (user_pi / 'skills/shared-skill/SKILL.md').write_text('---\nname: shared-skill\ndescription: Use test.\n---\n')
        (user_pi / 'AGENTS.md').write_text('# Personal rules\n')
        (user_pi / 'mcp.json').write_text('{"mcpServers": {"personal": {"command": "echo"}}}\n')

        launch = self.result(self.start('--alias', 'fixed'))
        run = Path(launch['directory'])
        self.assertFalse((run / 'AGENTS.md').exists())
        self.assertFalse((run / 'mcp.json').exists())
        settings = json.loads((run / 'settings.json').read_text())
        self.assertNotIn('skills', settings)

    def test_declared_daily_resources_and_state_inherit_with_precedence_and_private_modes(self):
        user_pi = self.root / 'user-home/.pi/agent'
        (user_pi / 'skills/shared-skill').mkdir(parents=True)
        (user_pi / 'skills/shared-skill/SKILL.md').write_text('---\nname: shared-skill\ndescription: Use test.\n---\n')
        (user_pi / 'extensions').mkdir(parents=True)
        (user_pi / 'extensions/custom.ts').write_text('export default function () {}\n')
        (user_pi / 'prompts').mkdir(parents=True)
        (user_pi / 'prompts/review.md').write_text('Review prompt\n')
        (user_pi / 'themes').mkdir(parents=True)
        (user_pi / 'themes/light.json').write_text('{}\n')
        (user_pi / 'AGENTS.md').write_text('# Host rules\n')
        (user_pi / 'mcp.json').write_text(json.dumps({
            'mcpServers': {
                'shared': {'command': 'shared-bin'},
                'override-me': {'command': 'from-home'},
            },
            'homeTop': True,
        }))

        # Site-local STATE additions and overrides.
        (self.state / 'AGENTS.md').write_text('# Site daily rules\n')
        (self.state / 'skills/site-local').mkdir(parents=True)
        (self.state / 'skills/site-local/SKILL.md').write_text('---\nname: site-local\ndescription: Use local.\n---\n')
        (self.state / 'settings.json').write_text(json.dumps({
            'quietStartup': True,
            'skills': [str(self.root / 'saved-skill')],
        }))
        (self.state / 'mcp.json').write_text(json.dumps({
            'mcpServers': {
                'override-me': {'command': 'from-state'},
                'local-only': {'command': 'local-bin'},
            },
        }))
        (self.config / 'daily.json').write_text(json.dumps({
            'schema_version': 1,
            'context_files': ['~/.pi/agent/AGENTS.md', '~/.pi/agent/missing.md'],
            'skills': ['~/.pi/agent/skills', '~/.pi/agent/missing-skills'],
            'extensions': ['~/.pi/agent/extensions'],
            'prompts': ['~/.pi/agent/prompts'],
            'themes': ['~/.pi/agent/themes'],
            'mcp_configs': ['~/.pi/agent/mcp.json', '~/.pi/agent/missing-mcp.json'],
        }))

        launch = self.result(self.start('--alias', 'fixed'))
        run = Path(launch['directory'])

        # Merged context rules: declared host rules first, STATE rules second, 0600 mode.
        rules = run / 'AGENTS.md'
        self.assertTrue(rules.is_file())
        self.assertEqual(rules.read_text(), '# Host rules\n\n# Site daily rules\n')
        self.assertEqual(stat.S_IMODE(rules.stat().st_mode), 0o600)

        # Settings inherit saved entries, STATE dirs, and existing declared dirs in precedence order.
        settings = json.loads((run / 'settings.json').read_text())
        self.assertTrue(settings['quietStartup'])
        self.assertEqual(settings['skills'], [
            str(self.root / 'saved-skill'),
            str(self.state / 'skills'),
            str(user_pi / 'skills'),
        ])
        self.assertEqual(settings['extensions'], [str(user_pi / 'extensions')])
        self.assertEqual(settings['prompts'], [str(user_pi / 'prompts')])
        self.assertEqual(settings['themes'], [str(user_pi / 'themes')])

        # MCP configs deep-merge mcpServers with STATE/mcp.json taking precedence.
        mcp = json.loads((run / 'mcp.json').read_text())
        self.assertEqual(mcp['mcpServers'], {
            'shared': {'command': 'shared-bin'},
            'override-me': {'command': 'from-state'},
            'local-only': {'command': 'local-bin'},
        })
        self.assertTrue(mcp['homeTop'])
        self.assertEqual(stat.S_IMODE((run / 'mcp.json').stat().st_mode), 0o600)

    def test_no_skills_flag_suppresses_default_skill_argument(self):
        normal = self.result(self.start('--alias', 'fixed'))
        self.assertIn('--skill', normal['argv'])
        suppressed = self.result(self.start('--alias', 'fixed', '--', '--no-skills'))
        self.assertNotIn('--skill', suppressed['argv'])
        short = self.result(self.start('--alias', 'fixed', '--', '-ns'))
        self.assertNotIn('--skill', short['argv'])

    def test_invalid_daily_declaration_fails_before_allocating_run_or_worktree(self):
        (self.config / 'daily.json').write_text(json.dumps({'schema_version': 99}))
        process = self.start('--alias', 'fixed')
        _, stderr = process.communicate(timeout=30)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn('agents/pi/daily.json', stderr)
        self.assertFalse(self.state.with_name('runs').exists())
        self.assertEqual(list(self.worktrees.iterdir()), [])

    def test_malformed_declared_mcp_or_directory_context_file_fails_before_launch(self):
        user_pi = self.root / 'user-home/.pi/agent'
        user_pi.mkdir(parents=True)
        (user_pi / 'mcp.json').write_text('{"mcpServers": ["bad"]}')
        (self.config / 'daily.json').write_text(json.dumps({
            'schema_version': 1,
            'mcp_configs': ['~/.pi/agent/mcp.json'],
        }))
        process = self.start('--alias', 'fixed')
        _, stderr = process.communicate(timeout=30)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn('mcpServers must be a JSON object', stderr)

        (user_pi / 'mcp.json').unlink()
        (user_pi / 'dir-as-rules').mkdir()
        (self.config / 'daily.json').write_text(json.dumps({
            'schema_version': 1,
            'context_files': ['~/.pi/agent/dir-as-rules'],
        }))
        process2 = self.start('--alias', 'fixed')
        _, stderr2 = process2.communicate(timeout=30)
        self.assertNotEqual(process2.returncode, 0)
        self.assertIn('must be a file, not a directory', stderr2)
