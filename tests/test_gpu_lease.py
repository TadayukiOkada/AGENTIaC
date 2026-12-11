"""A host that declares `gpu_lease` is claimed only with the site's GPU lease, and released with it."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from agentiac import paths  # noqa: E402
SITE = paths.root()
import borrow  # noqa: E402


def done(code, out=''):
    return subprocess.CompletedProcess([], code, out, '')


class LeaseTests(unittest.TestCase):
    def setUp(self):
        for name in ('claims', 'mutation'):  # never the real artifacts/
            patcher = mock.patch.object(borrow, name)
            self.addCleanup(patcher.stop)
            patcher.start()
        for name in ('enable_ondemand', 'start_tunnel', 'warm', 'weight_guard'):
            patcher = mock.patch.object(borrow, name, mock.Mock())
            self.addCleanup(patcher.stop)
            patcher.start()
        for patcher in (mock.patch('builtins.print'),
                        mock.patch.object(borrow.declared, 'optional_setting', return_value=['lease-cmd', 'gpu'])):
            self.addCleanup(patcher.stop)
            patcher.start()
        hosts = borrow.hosts()
        self.name = next(h for h, f in hosts.items() if f.get('strata_backend'))
        self.host = dict(hosts[self.name], gpu_lease=True)

    def test_a_host_without_gpu_lease_runs_no_lease_command(self):
        with mock.patch.object(borrow.subprocess, 'run') as run:
            borrow.lease(self.name, dict(self.host, gpu_lease=False), 'acquire', 'p')
        run.assert_not_called()

    def test_a_leased_host_needs_a_lease_command(self):
        borrow.declared.optional_setting.return_value = None
        with self.assertRaises(SystemExit):
            borrow.lease(self.name, self.host, 'acquire', 'p')

    def test_the_lease_command_gets_the_site_capability_interface(self):
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(0)) as run:
            borrow.lease(self.name, self.host, 'acquire', 'why')
            borrow.lease(self.name, self.host, 'release')
        self.assertEqual(run.call_args_list[0].args[0], ['lease-cmd', 'gpu', 'acquire', self.name, '--holder', 'agentiac',
                                                         '--purpose', 'why', '--until', borrow.LEASE_TERM])
        self.assertEqual(run.call_args_list[1].args[0], ['lease-cmd', 'gpu', 'release', self.name, '--holder', 'agentiac'])

    def test_a_refused_lease_claims_nothing(self):
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(1, 'REFUSED: held by CC_X')):
            with self.assertRaises(SystemExit) as raised:
                borrow.claim(self.name, self.host, False, 30, False)
        self.assertIn('held by CC_X', str(raised.exception))
        borrow.enable_ondemand.assert_not_called()
        borrow.claims.write.assert_not_called()

    def test_a_missing_lease_command_claims_nothing(self):
        with mock.patch.object(borrow.subprocess, 'run', side_effect=FileNotFoundError('lease-cmd')):
            with self.assertRaises(SystemExit):
                borrow.claim(self.name, self.host, False, 30, False)
        borrow.enable_ondemand.assert_not_called()

    def test_a_granted_lease_comes_before_the_claim(self):
        order = []
        borrow.enable_ondemand.side_effect = lambda *a, **k: order.append('front')
        with mock.patch.object(borrow.subprocess, 'run', side_effect=lambda argv, **k: order.append(argv[2]) or done(0)):
            borrow.claim(self.name, self.host, False, 30, False)
        self.assertEqual(order, ['acquire', 'front'])
        borrow.claims.write.assert_called_once()

    def test_a_claim_that_fails_before_its_front_gives_the_lease_back(self):
        borrow.claims.read.return_value = None
        borrow.enable_ondemand.side_effect = subprocess.CalledProcessError(1, 'x')
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(0)) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                borrow.claim(self.name, self.host, False, 30, False)
        self.assertEqual([c.args[0][2] for c in run.call_args_list], ['acquire', 'release'])

    def test_a_claim_that_fails_after_its_front_keeps_the_lease(self):
        borrow.claims.read.return_value = None
        borrow.start_tunnel.side_effect = subprocess.CalledProcessError(1, 'x')
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(0)) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                borrow.claim(self.name, self.host, False, 30, False)
        self.assertEqual([c.args[0][2] for c in run.call_args_list], ['acquire'])

    def test_a_failed_release_of_the_lease_only_warns(self):
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(1, 'no')):
            borrow.lease(self.name, self.host, 'release')   # no exception
        warning = print.call_args   # builtins.print is patched in setUp
        self.assertIn('not released', warning.args[0])
        self.assertIs(warning.kwargs['file'], sys.stderr)

    def test_a_release_gives_the_lease_back_after_clearing_the_record(self):
        default = json.loads(borrow.route.ROUTES.read_text())['default']
        hosts = borrow.hosts()
        name = next(h for h, f in hosts.items() if f.get('borrowed') and default not in borrow.targets_on(h))
        report = done(0, 'units=\nuser_units=\ncontainers=\ngpu_apps=\n')
        calls = []
        borrow.claims.clear.side_effect = lambda *a: calls.append('clear')
        with mock.patch.object(borrow, 'on_host', return_value=report), \
             mock.patch.object(borrow.subprocess, 'run', side_effect=lambda argv, **k: calls.append(argv[2]) or done(1)), \
             mock.patch.object(borrow.route, 'current', return_value=default):
            borrow.release(name, dict(hosts[name], gpu_lease=True))
        self.assertEqual([c for c in calls if c in ('clear', 'release')], ['clear', 'release'])

    def test_a_release_that_leaves_units_behind_keeps_the_lease(self):
        default = json.loads(borrow.route.ROUTES.read_text())['default']
        hosts = borrow.hosts()
        name = next(h for h, f in hosts.items() if f.get('borrowed') and default not in borrow.targets_on(h))
        report = done(0, 'units=agent-infra-front\nuser_units=\ncontainers=\ngpu_apps=\n')
        with mock.patch.object(borrow, 'on_host', return_value=report), \
             mock.patch.object(borrow.subprocess, 'run', return_value=done(1)) as run, \
             mock.patch.object(borrow.route, 'current', return_value=default):
            with self.assertRaises(SystemExit):
                borrow.release(name, dict(hosts[name], gpu_lease=True))
        self.assertNotIn('release', [c.args[0][2] for c in run.call_args_list if len(c.args[0]) > 2])


if __name__ == '__main__':
    unittest.main()
