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
