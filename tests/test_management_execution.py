"""Dashboard operations accept intents and only read saved state."""
import importlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import yaml

from agentiac.execution.service import ExecutionService
from agentiac.operations.plan import RoutePlan
from agentiac.operations.plan_store import PlanStore

api = importlib.import_module('agentiac.management.app')
ORIGIN = 'http://127.0.0.1:8000'


class DashboardExecutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        subprocess.run(['git', '-C', str(self.repo), 'init', '-q'], check=True)
        subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=Fixture', '-c',
                        'user.email=fixture@example.invalid', 'commit', '--allow-empty', '-qm', 'base'], check=True)
        (self.root / 'agents/execution-profiles').mkdir(parents=True)
        (self.root / 'agents/execution.yml').write_text(yaml.safe_dump({
            'enabled': True, 'repos': [{'id': 'repo', 'checkout_root': str(self.repo),
             'tool_profile': 'workspace_write', 'allowed_principals': ['fixture']}]}))
        (self.root / 'agents/dashboard-execution.yml').write_text(yaml.safe_dump({
            'enabled': True, 'run_intents': True, 'plan_approvers': ['fixture'], 'apply_requesters': []}))
        profile = {'id': 'local', 'alias': 'fixture', 'image': 'sha256:' + 'a' * 64, 'pin': 'b' * 64,
                   'model': {'id': 'fixture', 'contextWindow': 4096}, 'scope': ['src'], 'verify': ['/usr/bin/true']}
        (self.root / 'agents/execution-profiles/local.json').write_text(json.dumps(profile))
        self.permission = 'operator'
        root = patch.object(api, 'ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)
        api.app.dependency_overrides[api.require_session] = lambda: {
            'actor': 'fixture', 'permission': self.permission, 'csrf_token': 'fixture-token'}
        self.addCleanup(api.app.dependency_overrides.clear)
        self.client = TestClient(api.app, base_url=ORIGIN)
        self.headers = {'Origin': ORIGIN, 'X-CSRF-Token': 'fixture-token'}
        self.request = {'repo_id': 'repo', 'profile': 'local', 'goal': 'private fixture goal',
                        'request_id': str(uuid4()), 'deadline_s': 30}

    def post(self, path, body):
        return self.client.post('/api/v1' + path, json=body, headers=self.headers)

    def submit(self):
        with (patch('agentiac.execution.service.declared.load'),
              patch('agentiac.execution.service.agent_sandbox._local_alias', return_value=True),
              patch.object(ExecutionService, 'execute', side_effect=AssertionError('HTTP executed a Run'))):
            result = self.post('/runs', self.request)
        self.assertEqual(result.status_code, 202, result.text)
        return result.json()['run']

    def test_shared_service_accepts_and_replays_without_execution(self):
        first = self.submit()
        again = self.submit()
        self.assertEqual(first['run_id'], again['run_id'])
        self.assertEqual(first['state'], 'queued')
        self.assertNotIn('private fixture goal', str(again))
        run_path = '/api/v1/runs/' + first['run_id']
        self.assertEqual(self.client.get(run_path).json()['run']['revision'], first['revision'])
        self.assertEqual(self.client.get('/api/v1/runs').json()['runs'][0]['run_id'], first['run_id'])
        self.assertEqual(self.client.get(run_path + '/events?cursor=bad').status_code, 410)
        event = self.client.get(run_path + '/events').json()
        self.assertEqual(event['events'][0]['kind'], 'run.state')
        self.assertEqual(self.client.get(run_path + '/events', params={'cursor': event['next_cursor']}).json()['events'], [])
        base = {'request_id': str(uuid4()), 'expected_revision': first['revision']}
        with patch.object(ExecutionService, 'execute', side_effect=AssertionError('HTTP ran cancellation')):
            self.assertEqual(self.post('/runs/' + first['run_id'] + '/cancel', base).status_code, 202)
            self.assertEqual(self.post('/runs/' + first['run_id'] + '/cancel', base).status_code, 202)
            base['request_id'] = str(uuid4())
            self.assertEqual(self.post('/runs/' + first['run_id'] + '/cancel', base).status_code, 409)

    def test_viewer_denied_and_gets_do_not_execute_or_create_ledger(self):
        self.permission = 'viewer'
        self.assertEqual(self.post('/runs', self.request).status_code, 403)
        with (patch.object(ExecutionService, 'execute', side_effect=AssertionError('HTTP executed a Run')),
              patch('subprocess.Popen', side_effect=AssertionError('GET spawned a process'))):
            for route in ('runs', 'plans', 'capacity'):
                self.assertEqual(self.client.get('/api/v1/' + route).status_code, 200)
        self.assertFalse((self.root / 'artifacts').exists())

    def test_plan_approval_requires_digest_and_current_preview(self):
        plan = RoutePlan('old', 'new', 'a' * 64, 'b' * 64, 'c' * 64, 'endpoint')
        ledger = PlanStore(self.root)
        ledger.prepare_route(plan)
        path = '/plans/' + plan.digest
        preview = self.client.get('/api/v1' + path).json()
        self.assertEqual(preview['target'], 'new')
        payload = {'digest': plan.digest, 'expected_revision': preview['revision'],
                   'expires_at': int(ledger.clock()) + 300}
        self.assertEqual(self.post(path + '/approve', {**payload, 'digest': 'd' * 64}).status_code, 409)
        self.assertEqual(self.post(path + '/approve', {**payload, 'expected_revision': '0' * 64}).status_code, 409)
        with patch.object(PlanStore, 'apply', side_effect=AssertionError('HTTP applied an operation')):
            self.assertEqual(self.post(path + '/approve', payload).status_code, 202)
            self.assertEqual(self.post(path + '/approve', payload).status_code, 202)
        self.assertEqual(self.client.get('/api/v1' + path).json()['state'], 'approved')

    def test_repository_access_is_checked_on_reads_and_cancel(self):
        queued = self.submit()
        policy_path = self.root / 'agents/execution.yml'
        policy = yaml.safe_load(policy_path.read_text())
        policy['repos'][0]['allowed_principals'] = ['different']
        policy_path.write_text(yaml.safe_dump(policy))
        path = '/runs/' + queued['run_id']
        self.assertEqual(self.client.get('/api/v1/runs').json()['runs'], [])
        self.assertEqual(self.client.get('/api/v1' + path).status_code, 404)
        self.assertEqual(self.client.get('/api/v1' + path + '/events').status_code, 404)
        body = {'expected_revision': queued['revision'], 'request_id': str(uuid4())}
        self.assertEqual(self.post(path + '/cancel', body).status_code, 404)
        self.assertEqual(self.post('/runs', self.request).status_code, 403)

    def test_apply_intent_is_separate_and_never_applies(self):
        plan = RoutePlan('old', 'new', 'a' * 64, 'b' * 64, 'c' * 64, 'endpoint')
        ledger = PlanStore(self.root)
        ledger.prepare_route(plan)
        ledger.approve(plan.digest, actor='fixture', expires_at=int(ledger.clock()) + 200)
        path = '/plans/' + plan.digest
        record = self.client.get('/api/v1' + path).json()
        payload = {'digest': plan.digest, 'expected_revision': record['revision'], 'request_id': str(uuid4())}
        self.assertEqual(self.post(path + '/apply-intent', payload).status_code, 403)
        self.permission = 'admin'
        self.assertEqual(self.post(path + '/apply-intent', payload).status_code, 403)
        settings_path = self.root / 'agents/dashboard-execution.yml'
        settings = yaml.safe_load(settings_path.read_text())
        settings['apply_requesters'] = ['fixture']
        settings_path.write_text(yaml.safe_dump(settings))
        with patch.object(PlanStore, 'apply', side_effect=AssertionError('HTTP applied an operation')):
            self.assertEqual(self.post(path + '/apply-intent', {**payload, 'expected_revision': '0' * 64}).status_code,
                             409)
            self.assertEqual(self.post(path + '/apply-intent', payload).status_code, 202)
            self.assertEqual(self.post(path + '/apply-intent', payload).json()['request_id'], payload['request_id'])
        self.assertEqual(self.client.get('/api/v1' + path).json()['state'], 'approved')

    def test_saved_event_cursor_detects_different_snapshot(self):
        from agentiac.management.cache import encode_cursor

        run = self.submit()
        path = '/api/v1/runs/' + run['run_id'] + '/events'
        first = self.client.get(path).json()
        stale = encode_cursor('run-events:' + run['run_id'] + ':fixture',
                              str(first['events'][0]['seq']) + ':' + '0' * 64)
        self.assertEqual(self.client.get(path, params={'cursor': stale}).status_code, 410)
        self.assertEqual(self.client.get(path).json()['events'], first['events'])

    def test_capacity_is_declared_limits_and_no_runtime_collection(self):
        (self.root / 'infra').mkdir()
        (self.root / 'infra/serving.yml').write_text(yaml.safe_dump({
            'version': 1, 'pools': {'pool': {'slots': 2, 'kv': 4096, 'prefill': 2}},
            'endpoints': {'endpoint': {'pool': 'pool', 'slots': 1, 'kv': 4096, 'prefill': 1}},
            'profiles': {'profile': {'endpoint': 'endpoint', 'context': 4096}},
            'aliases': {'alias': 'profile'},
            'limits': {'principal_slots': 1, 'run_slots': 1, 'session_slots': 1,
                       'queue_bytes': 8192, 'queue_items': 8, 'quantum': 1, 'max_skips': 1},
        }))
        with patch('subprocess.Popen', side_effect=AssertionError('GET spawned a process')):
            result = self.client.get('/api/v1/capacity')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['state'], 'declared')
        self.assertEqual(result.json()['endpoints'][0]['slots'], 1)

    def test_deployed_intent_gate_limits_later_local_flag_changes(self):
        with patch.dict('os.environ', {'AGENTIAC_DASHBOARD_INTENTS': ''}):
            runs = self.client.get('/api/v1/runs')
            self.assertEqual(runs.status_code, 200)
            self.assertFalse(runs.json()['can_submit'])
            self.assertEqual(self.post('/runs', self.request).status_code, 403)
        with patch.dict('os.environ', {'AGENTIAC_DASHBOARD_INTENTS': 'run-intents'}):
            self.assertTrue(self.client.get('/api/v1/runs').json()['can_submit'])
            self.assertEqual(self.submit()['state'], 'queued')
