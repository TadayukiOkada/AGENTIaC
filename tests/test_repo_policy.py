"""A03 offline policy, launch, and capability regressions."""
import datetime
import importlib.util
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import yaml

CORE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CORE / name) for name in ('src', 'scripts', 'gateway')]
import agent
import cloud_session
from agentiac import repo_policy

ACTOR = pwd.getpwuid(os.getuid()).pw_name
ALIAS = 'fixture-cloud'
KEY = 'fixture-signing-key'
NOW = int(time.time())


class CloudFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.repo = self.make_repo(self.root / 'original' / 'checkout')
        self.other = self.make_repo(self.root / 'other' / 'checkout')
        self.state = self.root / 'artifacts/agents/pi-daily'
        self.run = self.root / 'artifacts/agents/runs/fixture-run'
        self.run.mkdir(parents=True)
        self.config = {
            'enabled': True,
            'repos': [{
                'id': 'fixture-repo',
                'checkout_root': str(self.repo),
                'allowed_principals': [ACTOR],
                'tool_profile': 'workspace_write',
                'cloud_grants': [{
                    'id': 'fixture-grant', 'principal': ACTOR, 'provider': 'openai', 'model_alias': ALIAS,
                    'purpose': 'interactive', 'allowed_kinds': ['interactive_session'],
                    'approved_refs': [], 'policy_rev': 1, 'expires_at': self.stamp(NOW + 3600),
                }],
            }],
        }
        self.entry = self.config['repos'][0]
        self.grant = self.entry['cloud_grants'][0]
        self.write_policy()
        (self.root / 'gateway').mkdir()
        (self.root / 'gateway/config.yaml').write_text(yaml.safe_dump({
            'model_list': [{'model_name': ALIAS, 'litellm_params': {'model': 'litellm_proxy/provider'}}],
        }))
        (self.root / 'agents/pi').mkdir()
        (self.root / 'agents/pi/router.json').write_text(json.dumps({
            'low': 'fixture-local', 'high': ALIAS, 'threshold': 4, 'cloud_repos': [self.repo.name],
        }))
        for var, value in (('ROOT', self.root), ('STATE', self.state)):
            replacement = patch.object(agent, var, value)
            replacement.start()
            self.addCleanup(replacement.stop)

    @staticmethod
    def stamp(seconds):
        return datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc).isoformat()

    @staticmethod
    def git(path, *args):
        subprocess.run(['git', '-C', str(path), *args], check=True, capture_output=True)

    def make_repo(self, path):
        path.mkdir(parents=True)
        self.git(path, 'init', '-q')
        self.git(path, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                 'commit', '--allow-empty', '-qm', 'fixture')
        return path

    def write_policy(self):
        policy = self.root / repo_policy.EXECUTION
        policy.parent.mkdir(parents=True, exist_ok=True)
        policy.write_text(yaml.safe_dump(self.config))

    def authorization(self, path=None, actor=ACTOR, alias=ALIAS, now=NOW):
        checkout = repo_policy.checkout(path or self.repo)
        return repo_policy.authorize(self.root, checkout, actor, alias, now)

    def token(self):
        return cloud_session.issue(KEY, *self.authorization(), 'fixture-session', now=NOW)

    def args(self, alias=ALIAS, allow_cloud=False):
        return SimpleNamespace(alias=alias, allow_cloud=allow_cloud, repo=self.repo)

    def transcript(self, cwd, filename):
        directory = self.state / 'sessions'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        path.write_text(json.dumps({'type': 'session', 'id': filename, 'cwd': str(cwd)}) + '\n')
        return path


class RepositoryTests(CloudFixture):
    def test_registered_repo_is_distinct_from_a_same_name_checkout_and_git_overrides(self):
        self.assertEqual(self.authorization()[0]['id'], 'fixture-repo')
        with patch.dict(os.environ, {'GIT_DIR': str(self.repo / '.git'), 'GIT_WORK_TREE': str(self.repo)}):
            with self.assertRaises(repo_policy.PolicyError):
                self.authorization(self.other)
        for actor, alias in (('another-actor', ALIAS), (ACTOR, 'another-alias')):
            with self.assertRaises(repo_policy.PolicyError):
                self.authorization(actor=actor, alias=alias)

    def test_undeclared_alias_duplicate_and_missing_actor_are_diagnostics(self):
        self.grant['principal'] = 'another-actor'
        self.assertTrue(repo_policy.problems(self.config, {ALIAS}))
        self.grant['principal'] = ACTOR
        self.assertTrue(repo_policy.problems(self.config, {'another-alias'}))
        self.entry['cloud_grants'].append(dict(self.grant))
        self.assertIn('duplicate cloud grant ID', ' '.join(repo_policy.problems(self.config, {ALIAS})))

    def test_registered_checkout_cannot_move_and_leave_a_symlink_in_its_place(self):
        token = self.token()
        moved = self.root / 'moved'
        self.repo.rename(moved)
        self.repo.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(repo_policy.PolicyError):
            self.authorization(moved)
        with self.assertRaises(repo_policy.PolicyError):
            cloud_session.verify(self.root, cloud_session.decode(token, KEY), now=NOW + 1)

    def test_sovereignty_expiry_and_artifact_scope_deny_interactive_use(self):
        with self.assertRaises(repo_policy.PolicyError):
            self.authorization(now=NOW + 3600)
        self.entry['sovereignty_required'] = True
        self.write_policy()
        with self.assertRaises(repo_policy.PolicyError):
            self.authorization()
        self.entry['sovereignty_required'] = False
        self.grant['approved_refs'] = ['restricted']
        self.write_policy()
        with self.assertRaises(repo_policy.PolicyError):
            self.authorization()


class LaunchTests(CloudFixture):
    def test_router_needs_explicit_consent_and_basename_never_authorizes(self):
        common = repo_policy.checkout(self.repo).common
        self.assertEqual(agent.cloud_grant(self.args('router'), common, None, []), (None, None, []))
        scope, _, _ = agent.cloud_grant(self.args('router', True), common, None, [])
        self.assertEqual(scope[2]['model_alias'], ALIAS)
        self.config['enabled'] = False
        self.write_policy()
        with patch.object(agent, 'read_key') as read, self.assertRaises(repo_policy.PolicyError):
            agent.cloud_grant(self.args('router', True), common, None, [])
        read.assert_not_called()

    def test_manual_session_must_belong_to_the_repository_before_credential_access(self):
        common = repo_policy.checkout(self.repo).common
        foreign = self.transcript(self.other, 'other.jsonl')
        local = self.transcript(self.repo, 'local.jsonl')
        with patch.object(agent, 'read_key') as read:
            for args in (['--session', str(foreign)], ['--session-id', 'unbound'], ['--fork', str(local)]):
                with self.subTest(args=args), self.assertRaises(repo_policy.PolicyError):
                    agent.cloud_grant(self.args(), common, None, args)
            read.assert_not_called()
        scope, resumed, extra = agent.cloud_grant(self.args(), common, None, ['--session', str(local)])
        self.assertEqual(resumed, (local, self.repo))
        self.assertEqual(extra, [])
        self.assertEqual(scope[2]['id'], self.grant['id'])

    def test_registered_worktree_needs_a_launch_record_even_on_resume(self):
        linked = self.root / 'linked'
        self.git(self.repo, 'worktree', 'add', '--detach', str(linked))
        common = repo_policy.checkout(self.repo).common
        transcript = self.transcript(linked, 'linked.jsonl')
        with self.assertRaisesRegex(repo_policy.PolicyError, 'linked worktree was not recorded'):
            agent.cloud_grant(self.args(), common, (transcript, linked), [])
        (self.run / 'launch.json').write_text(json.dumps({
            'schema_version': 1, 'id': self.run.name, 'cwd': str(linked), 'git_common_dir': str(common),
        }))
        scope, resumed, _ = agent.cloud_grant(self.args(), common, (transcript, linked), [])
        self.assertEqual(resumed, (transcript, linked))
        with patch.object(agent, 'read_key', return_value=KEY):
            token = agent.launch_key(scope, linked, 'new-launch', False)
        self.assertNotEqual(token, KEY)
        self.assertEqual(cloud_session.verify(self.root, cloud_session.decode(token, KEY)), ALIAS)
        launch_args = SimpleNamespace(alias=ALIAS, thinking=None, loop_guard=False)
        model = {'id': ALIAS, 'name': 'fixture cloud', 'contextWindow': 65536, 'maxTokens': 8192}
        config = {'providers': {'local-infra': {'models': []}}}
        with patch.dict(os.environ, {'LITELLM_MASTER_KEY': 'fixture-master', 'LITELLM_CODE_CLOUD_KEY': KEY}), \
                patch.object(agent, 'model_entry', return_value=model):
            env, _, _ = agent.launch_config(launch_args, self.run, config, linked, token, True)
        self.assertEqual(env['LITELLM_CODE_KEY'], token)
        self.assertNotIn('LITELLM_MASTER_KEY', env)
        self.assertNotIn('LITELLM_CODE_CLOUD_KEY', env)
        self.assertNotIn(token, (self.run / 'models.json').read_text())


    def test_grant_revoked_between_authorization_and_exec_never_reads_signing_key(self):
        common = repo_policy.checkout(self.repo).common
        scope, _, _ = agent.cloud_grant(self.args(), common, None, [])
        self.entry['cloud_grants'].clear()
        self.write_policy()
        with patch.object(agent, 'read_key') as read, self.assertRaises(repo_policy.PolicyError):
            agent.launch_key(scope, self.repo, 'new-launch', False)
        read.assert_not_called()


class CapabilityTests(CloudFixture):
    def test_signed_scope_is_limited_to_a_short_lived_grant(self):
        token = self.token()
        claims = cloud_session.decode(token, KEY)
        self.assertEqual(claims['session_id'], 'fixture-session')
        self.assertEqual(claims['actor'], ACTOR)
        self.assertEqual(claims['exp'] - claims['iat'], cloud_session.TTL_S)
        self.assertEqual(cloud_session.verify(self.root, claims, now=NOW + 1), ALIAS)
        with self.assertRaises(repo_policy.PolicyError):
            cloud_session.verify(self.root, claims, now=claims['exp'])
        tampered = token[:-1] + ('0' if token[-1] != '0' else '1')
        for presented in (tampered, KEY, token + 'suffix'):
            with self.assertRaises(repo_policy.PolicyError):
                cloud_session.decode(presented, KEY)

    def test_revision_scope_revocation_and_unreadable_policy_invalidate_existing_claims(self):
        claims = cloud_session.decode(self.token(), KEY)
        self.grant['policy_rev'] += 1
        self.write_policy()
        with self.assertRaises(repo_policy.PolicyError):
            cloud_session.verify(self.root, claims, now=NOW + 1)
        self.grant['policy_rev'] -= 1
        self.grant['allowed_kinds'].append('extra')
        self.write_policy()
        with self.assertRaises(repo_policy.PolicyError):
            cloud_session.verify(self.root, claims, now=NOW + 1)
        self.entry['cloud_grants'].clear()
        self.write_policy()
        with self.assertRaises(repo_policy.PolicyError):
            cloud_session.verify(self.root, claims, now=NOW + 1)
        (self.root / repo_policy.EXECUTION).write_text('[')
        with self.assertRaises(repo_policy.PolicyError):
            cloud_session.verify(self.root, claims, now=NOW + 1)


class Denied(Exception):
    def __init__(self, *, status_code=None, code=None, **kwargs):
        self.status_code = status_code or code


class GatewayTests(CloudFixture, unittest.IsolatedAsyncioTestCase):
    def callbacks(self):
        stubs = {
            'fastapi': SimpleNamespace(HTTPException=Denied),
            'litellm.integrations.custom_logger': SimpleNamespace(CustomLogger=object),
            'litellm.proxy._types': SimpleNamespace(
                ProxyException=Denied, UserAPIKeyAuth=SimpleNamespace,
                LitellmUserRoles=SimpleNamespace(INTERNAL_USER='internal'),
            ),
        }
        modules = patch.dict(sys.modules, stubs)
        modules.start()
        self.addCleanup(modules.stop)
        (self.root / 'gateway/local-coder.json').write_text('{}')
        spec = importlib.util.spec_from_file_location('fixture_gateway_callbacks', CORE / 'gateway/gateway_callbacks.py')
        callbacks = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {'AGENTIAC_ROOT': str(self.root), 'LITELLM_CODE_KEY': 'local-fixture',
                                     'LITELLM_CODE_CLOUD_KEY': KEY, 'AGENTIAC_NODES': ''}):
            spec.loader.exec_module(callbacks)
        callbacks.SUBSCRIPTION = {ALIAS, 'other-cloud'}
        callbacks.ROUTES = {'local-alias': ()}
        callbacks._verify_loaded_model = AsyncMock()
        return callbacks

    def request(self, path='/v1/chat/completions'):
        return SimpleNamespace(url=SimpleNamespace(path=path))

    async def test_auth_and_hook_enforce_the_exact_alias_and_current_grant(self):
        callbacks = self.callbacks()
        token = self.token()
        auth = await callbacks.custom_auth(self.request(), token)
        self.assertEqual(set(auth.models), {'local-alias', ALIAS})
        with patch.object(callbacks, '_require_chatgpt_signin') as upstream:
            body = {'model': ALIAS, 'stream': True}
            self.assertIs(await callbacks.metadata_logger.async_pre_call_hook(auth, None, body, 'completion'), body)
            upstream.assert_called_once()
        for key, model in (('local-fixture', ALIAS), (token, 'other-cloud')):
            auth = await callbacks.custom_auth(self.request(), key)
            with self.assertRaises(Denied) as denied:
                await callbacks.metadata_logger.async_pre_call_hook(auth, None, {'model': model}, 'completion')
            self.assertEqual(denied.exception.status_code, 403)
        auth = await callbacks.custom_auth(self.request(), token)
        self.entry['cloud_grants'].clear()
        self.write_policy()
        with self.assertRaises(Denied) as denied:
            await callbacks.metadata_logger.async_pre_call_hook(auth, None, {'model': ALIAS}, 'completion')
        self.assertEqual(denied.exception.status_code, 403)
        with self.assertRaises(Denied) as denied:
            await callbacks.custom_auth(self.request(), token)
        self.assertEqual(denied.exception.status_code, 403)

    async def test_static_cloud_key_and_admin_route_are_denied_but_local_survives(self):
        callbacks = self.callbacks()
        for path, key in (('/v1/chat/completions', KEY), ('/key/generate', self.token())):
            with self.assertRaises(Denied) as denied:
                await callbacks.custom_auth(self.request(path), key)
            self.assertEqual(denied.exception.status_code, 403)
        (self.root / repo_policy.EXECUTION).write_text('[')
        auth = await callbacks.custom_auth(self.request(), 'local-fixture')
        data = {'model': 'local-alias'}
        self.assertIs(await callbacks.metadata_logger.async_pre_call_hook(auth, None, data, 'completion'), data)
        callbacks._verify_loaded_model.assert_awaited_once_with('local-alias')
        self.assertIsNone(await callbacks.custom_auth(self.request(), 'framework-managed'))
