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
        self.host = dict(hosts[self.name], gpu_lease=True, borrowed=True)

    def lease_calls(self, run):
        return [c.args[0][2] for c in run.call_args_list if c.args[0][:2] == ['lease-cmd', 'gpu']]

    def test_a_host_without_gpu_lease_runs_no_lease_command(self):
        with mock.patch.object(borrow.subprocess, 'run') as run:
            borrow.lease(self.name, dict(self.host, gpu_lease=False), 'acquire', 'p')
        run.assert_not_called()

    def test_a_leased_host_needs_a_usable_lease_command(self):
        for command in (None, [], [None], ['lease-cmd', '']):
            borrow.declared.optional_setting.return_value = command
            with mock.patch.object(borrow.subprocess, 'run') as run:
                with self.assertRaisesRegex(SystemExit, 'lease_command'):
                    borrow.lease(self.name, self.host, 'acquire', 'p')
                borrow.lease(self.name, self.host, 'release')   # only warns
            run.assert_not_called()

    def test_only_a_borrowed_worker_may_be_leased(self):
        for host in (dict(self.host, borrowed=False), dict(self.host, ansible_connection='local')):
            with mock.patch.object(borrow.subprocess, 'run') as run:
                with self.assertRaisesRegex(SystemExit, 'not a borrowed worker'):
                    borrow.claim(self.name, host, False, 30, False)
            run.assert_not_called()
            borrow.enable_ondemand.assert_not_called()

    def test_the_lease_command_gets_the_site_capability_interface(self):
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(0)) as run:
            borrow.lease(self.name, self.host, 'acquire', 'why')
            borrow.lease(self.name, self.host, 'release')
        self.assertEqual(run.call_args_list[0].args[0], ['lease-cmd', 'gpu', 'acquire', self.name, '--holder', 'agentiac',
                                                         '--purpose', 'why', '--until', borrow.LEASE_TERM])
        self.assertEqual(run.call_args_list[1].args[0], ['lease-cmd', 'gpu', 'release', self.name, '--holder', 'agentiac'])

    def test_a_result_without_captured_output_is_read(self):
        result = subprocess.CompletedProcess([], 1, None, None)
        with mock.patch.object(borrow.subprocess, 'run', return_value=result):
            with self.assertRaisesRegex(SystemExit, 'not granted'):
                borrow.lease(self.name, self.host, 'acquire', 'p')

    def test_a_refused_lease_claims_nothing(self):
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(1, 'REFUSED: held by CC_X')) as run:
            with self.assertRaises(SystemExit) as raised:
                borrow.claim(self.name, self.host, False, 30, False)
        self.assertIn('held by CC_X', str(raised.exception))
        self.assertEqual(self.lease_calls(run), ['acquire'])
        borrow.enable_ondemand.assert_not_called()
        borrow.claims.write.assert_not_called()

    def test_a_missing_lease_binary_claims_nothing(self):
        with mock.patch.object(borrow.subprocess, 'run', side_effect=FileNotFoundError('lease-cmd')) as run:
            with self.assertRaisesRegex(SystemExit, 'not granted.*\n.*lease-cmd'):
                borrow.claim(self.name, self.host, False, 30, False)
        self.assertEqual(run.call_args.args[0][:3], ['lease-cmd', 'gpu', 'acquire'])
        borrow.enable_ondemand.assert_not_called()

    def test_a_lease_command_timeout_is_reported_as_unknown(self):
        with mock.patch.object(borrow.subprocess, 'run', side_effect=subprocess.TimeoutExpired('lease-cmd', 120)):
            with self.assertRaisesRegex(SystemExit, 'may still have granted'):
                borrow.claim(self.name, self.host, False, 30, False)
        borrow.enable_ondemand.assert_not_called()

    def test_a_granted_lease_comes_before_the_claim(self):
        order = []
        borrow.enable_ondemand.side_effect = lambda *a, **k: order.append('front')
        with mock.patch.object(borrow.subprocess, 'run', side_effect=lambda argv, **k: order.append(argv[2]) or done(0)):
            borrow.claim(self.name, self.host, False, 30, False)
        self.assertEqual(order, ['acquire', 'front'])
        borrow.claims.write.assert_called_once()

    def test_a_failed_or_interrupted_claim_keeps_the_lease(self):
        for step, error in (('enable_ondemand', subprocess.CalledProcessError(1, 'x')),
                            ('enable_ondemand', KeyboardInterrupt()),
                            ('start_tunnel', subprocess.CalledProcessError(1, 'x'))):
            getattr(borrow, step).side_effect = error
            with mock.patch.object(borrow.subprocess, 'run', return_value=done(0)) as run:
                with self.assertRaises(type(error)):
                    borrow.claim(self.name, self.host, False, 30, False)
            getattr(borrow, step).side_effect = None
            self.assertEqual(self.lease_calls(run), ['acquire'], step)
        borrow.claims.read.assert_not_called()

    def test_a_failed_claim_on_an_unleased_host_reads_no_record(self):
        borrow.enable_ondemand.side_effect = subprocess.CalledProcessError(1, 'x')
        with mock.patch.object(borrow.subprocess, 'run') as run:
            with self.assertRaises(subprocess.CalledProcessError):
                borrow.claim(self.name, dict(self.host, gpu_lease=False), False, 30, False)
        run.assert_not_called()
        borrow.claims.read.assert_not_called()

    def test_a_failed_release_of_the_lease_only_warns(self):
        with mock.patch.object(borrow.subprocess, 'run', return_value=done(1, 'no')):
            borrow.lease(self.name, self.host, 'release')   # no exception
        warning = print.call_args   # builtins.print is patched in setUp
        self.assertIn('not released', warning.args[0])
        self.assertIs(warning.kwargs['file'], sys.stderr)

    def release(self, report_text, clear=None):
        default = json.loads(borrow.route.ROUTES.read_text())['default']
        hosts = borrow.hosts()
        name = next(h for h, f in hosts.items() if f.get('borrowed') and default not in borrow.targets_on(h))
        calls = self.calls = []
        borrow.claims.clear.side_effect = clear or (lambda *a: calls.append('clear'))
        with mock.patch.object(borrow, 'on_host', return_value=done(0, report_text)) as on_host, \
             mock.patch.object(borrow.subprocess, 'run',
                               side_effect=lambda argv, **k: calls.append(tuple(argv[:3])) or done(1)), \
             mock.patch.object(borrow.route, 'current', return_value=default):
            try:
                borrow.release(name, dict(hosts[name], gpu_lease=True))
                code = 0
            except SystemExit as exc:
                code = exc.code
        on_host.assert_called_once()   # the teardown ran
        lease = [c for c in calls if c == 'clear' or c[:3] == ('lease-cmd', 'gpu', 'release')]
        return code, lease

    CLEAN = 'units=\nuser_units=\ncontainers=\ngpu_apps=\nprobes=ok\n'

    def test_a_clean_release_gives_the_lease_back_then_clears_the_record(self):
        code, lease = self.release(self.CLEAN)
        self.assertEqual((code, lease), (0, [('lease-cmd', 'gpu', 'release'), 'clear']))

    def test_a_release_that_leaves_units_behind_keeps_the_lease(self):
        code, lease = self.release('units=agent-infra-front\nuser_units=\ncontainers=\ngpu_apps=\nprobes=ok\n')
        self.assertEqual((code, lease), (1, ['clear']))
        self.assertIn('agent-infra-front', json.dumps([c.args for c in print.call_args_list]))

    def test_a_release_whose_queries_failed_keeps_the_lease(self):
        for text in ('units=\nuser_units=\ncontainers=\ngpu_apps=\nprobes=failed\n',
                     'units=\nuser_units=\ngpu_apps=\nprobes=ok\n',
                     'units=\nuser_units=\ncontainers=\ngpu_apps=\n'):
            code, lease = self.release(text)
            self.assertEqual(lease, ['clear'], text)

    def test_a_failing_record_clear_does_not_strand_the_lease(self):
        def fail(*a):
            raise OSError('disk full')
        with self.assertRaises(OSError):
            self.release(self.CLEAN, clear=fail)
        self.assertIn(('lease-cmd', 'gpu', 'release'), self.calls)   # given back before the bookkeeping failed


if __name__ == '__main__':
    unittest.main()
