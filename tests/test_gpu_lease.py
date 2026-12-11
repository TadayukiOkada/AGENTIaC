"""A host that declares `gpu_lease` is claimed only with the site's GPU lease, and released with it."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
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
        self.host = dict(hosts[self.name], gpu_lease=True, borrowed=True, ondemand_persistent=False)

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

    def test_a_lease_command_with_a_nul_is_refused(self):
        borrow.declared.optional_setting.return_value = ['lease-cmd', 'a\0b']
        with self.assertRaisesRegex(SystemExit, 'lease_command'):
            borrow.lease(self.name, self.host, 'acquire', 'p')
        self.assertFalse(borrow.lease(self.name, self.host, 'release'))

    def test_only_a_borrowed_non_persistent_worker_may_be_leased(self):
        for host in (dict(self.host, borrowed=False), dict(self.host, ansible_connection='local'),
                     dict(self.host, ondemand_persistent=True)):
            with mock.patch.object(borrow.subprocess, 'run') as run:
                with self.assertRaisesRegex(SystemExit, 'not a borrowed, non-persistent worker'):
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
        borrow.claims.read.return_value = None   # no record yet: the old rollback gave the lease back here
        for step, error in (('enable_ondemand', subprocess.CalledProcessError(1, 'x')),
                            ('enable_ondemand', KeyboardInterrupt()),
                            ('start_tunnel', subprocess.CalledProcessError(1, 'x'))):
            getattr(borrow, step).side_effect = error
            with mock.patch.object(borrow.subprocess, 'run', return_value=done(0)) as run:
                with self.assertRaises(type(error)):
                    borrow.claim(self.name, self.host, False, 30, False)
            getattr(borrow, step).side_effect = None
            self.assertEqual(self.lease_calls(run), ['acquire'], step)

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

    def release(self, report_text, clear=None, lease_code=0, leased=True):
        default = json.loads(borrow.route.ROUTES.read_text())['default']
        hosts = borrow.hosts()
        name = next(h for h, f in hosts.items() if f.get('borrowed') and default not in borrow.targets_on(h))
        calls = self.calls = []
        borrow.claims.clear.side_effect = clear or (lambda *a: calls.append('clear'))
        with mock.patch.object(borrow, 'on_host', return_value=done(0, report_text)) as on_host, \
             mock.patch.object(borrow.subprocess, 'run',
                               side_effect=lambda argv, **k: calls.append(tuple(argv[:3])) or
                               done(lease_code if argv[0] == 'lease-cmd' else 1)), \
             mock.patch.object(borrow.route, 'current', return_value=default):
            try:
                borrow.release(name, dict(hosts[name], gpu_lease=leased))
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

    def owner(self):
        return borrow.mutation.hold_or_exit.return_value.__enter__.return_value

    def test_a_release_whose_teardown_is_not_verified_keeps_the_record_and_the_lease(self):
        for text in ('units=\nuser_units=\ncontainers=\ngpu_apps=\nprobes=failed\n',
                     'units=agent-infra-x\nuser_units=\ncontainers=\ngpu_apps=\nprobes=failed\n',
                     'units=\nuser_units=\ngpu_apps=\nprobes=ok\n',
                     'units=\nuser_units=\ncontainers=\ngpu_apps=\n'):
            code, lease = self.release(text)
            self.assertEqual((code, lease), (1, []), text)
            self.assertTrue(any('"gpu_lease_released": false' in str(c.args[0]) for c in print.call_args_list))
        self.owner().settled.assert_not_called()   # uncertain: the serving change stays open until reconciled

    def test_a_refused_give_back_fails_the_release_but_settles_the_teardown(self):
        code, lease = self.release(self.CLEAN, lease_code=1)
        self.assertEqual((code, lease), (1, [('lease-cmd', 'gpu', 'release'), 'clear']))
        self.assertTrue(any('"gpu_lease_released": false' in str(c.args[0]) for c in print.call_args_list))
        self.owner().settled.assert_called_once()   # a retry of release is not blocked by its own fence

    def test_an_unleased_release_is_unchanged(self):
        for text in (self.CLEAN, 'units=\nuser_units=\ncontainers=\ngpu_apps=\n'):
            code, lease = self.release(text, leased=False)
            self.assertEqual((code, lease), (0, ['clear']))
        self.assertNotIn('gpu_lease_released', json.dumps([str(c.args) for c in print.call_args_list]))

    def test_a_failing_record_clear_does_not_strand_the_lease(self):
        def fail(*a):
            raise OSError('disk full')
        with self.assertRaises(OSError):
            self.release(self.CLEAN, clear=fail)
        self.assertIn(('lease-cmd', 'gpu', 'release'), self.calls)   # given back before the bookkeeping failed


class ReleaseScriptTests(unittest.TestCase):
    """The teardown script itself, run with fake systemctl/docker: probes=ok only when every query answered."""
    SYSTEMCTL = r'''#!/bin/sh
case " $* " in
  *" list-units "*)
    [ -n "$FAIL_LIST" ] && exit 1
    case " $* " in *" --user "*) [ -n "$FAIL_USER" ] && exit 1;; esac
    case " $* " in *deactivating*) [ -n "$STOPPING" ] && echo "$STOPPING loaded deactivating running x";; esac
    exit 0;;
  *" is-active "*user@*) [ -n "$NO_SYSTEM_BUS" ] && exit 1
    [ -n "$USER_MANAGER" ] && { echo active; exit 0; }; echo inactive; exit 3;;
  *" is-active "*) exit 3;;
esac
exit 0
'''

    def run_script(self, docker=True, user_manager=True, host=None, **env):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, runtime = Path(tmp) / 'bin', Path(tmp) / 'run'
            bin_dir.mkdir()
            (runtime / 'systemd').mkdir(parents=True)
            if user_manager:
                sock = socket.socket(socket.AF_UNIX)
                sock.bind(str(runtime / 'systemd' / 'private'))
                self.addCleanup(sock.close)
            for tool in ('awk', 'xargs', 'cut', 'echo', 'id'):
                (bin_dir / tool).symlink_to(shutil.which(tool))
            scripts = {'systemctl': self.SYSTEMCTL, 'sudo': '#!/bin/sh\n[ "$1" = -n ] && shift\nexec "$@"\n',
                       'nvidia-smi': '#!/bin/sh\nexit 0\n'}
            if docker:
                scripts['docker'] = '#!/bin/sh\n[ -n "$FAIL_DOCKER" ] && exit 1\nexit 0\n'
            for name, body in scripts.items():
                (bin_dir / name).write_text(body)
                (bin_dir / name).chmod(0o755)
            done = subprocess.run([shutil.which('bash'), '-s'], input=borrow.release_script(host or {'gpu_lease': True}),
                                  capture_output=True, text=True, timeout=60,
                                  env={'PATH': str(bin_dir), 'HOME': tmp, 'XDG_RUNTIME_DIR': str(runtime), **env})
        self.assertEqual(done.returncode, 0, done.stderr)
        return borrow.parse_report(done.stdout)

    def left(self, report):
        return report['units'] + report['user_units'] + report['containers']

    def test_an_unleased_host_runs_the_teardown_unchanged(self):
        self.assertEqual(borrow.release_script({}), borrow.RELEASE % borrow.WORKER_SCOPE)
        self.assertEqual(borrow.release_script({'ansible_connection': 'local'}), borrow.RELEASE % borrow.CONTROL_SCOPE)

    def test_a_clean_host_is_verified(self):
        for kwargs in ({}, {'docker': False}, {'user_manager': False, 'FAIL_USER': '1'}):
            report = self.run_script(**kwargs)
            self.assertTrue(report['complete'], kwargs)
            self.assertEqual(self.left(report), [], kwargs)

    def test_failed_queries_are_not_verified(self):
        for kwargs in ({'FAIL_LIST': '1'}, {'FAIL_DOCKER': '1'}, {'FAIL_USER': '1'},
                       # a running user manager behind a stale XDG_RUNTIME_DIR: the system manager knows it
                       {'FAIL_USER': '1', 'user_manager': False, 'USER_MANAGER': '1'},
                       {'FAIL_USER': '1', 'user_manager': False, 'NO_SYSTEM_BUS': '1'}):
            report = self.run_script(**kwargs)   # with a user manager, its failed query counts
            self.assertFalse(report['complete'], kwargs)
            self.assertEqual(self.left(report), [], kwargs)

    def test_a_unit_still_stopping_is_left(self):
        report = self.run_script(STOPPING=f'{borrow.PREFIX}-x.service')
        self.assertIn(f'{borrow.PREFIX}-x.service', self.left(report))


if __name__ == '__main__':
    unittest.main()
