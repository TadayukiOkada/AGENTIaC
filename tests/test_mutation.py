"""Serving-ownership and deployment crash recovery against isolated local processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from agentiac import mutation

CHILD = '''
import sys
import time
from agentiac import mutation

root, operation, wait_s, hold_s = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
try:
    with mutation.hold(root, operation, wait_s=wait_s):
        time.sleep(hold_s)
    print('held')
except mutation.Unresolved as error:
    print('unresolved', error.holder['operation'])
except mutation.Busy as error:
    print('busy', error.holder.get('operation'))
'''

DEPLOY = '''
import os
import sys
from agentiac import mutation

side_effect = """
from pathlib import Path
import sys
import time

root = Path.cwd()
(root / 'ready').touch()
deadline = time.monotonic() + 10
while not (root / 'finish').exists() and time.monotonic() < deadline:
    time.sleep(0.02)
sys.exit(int(sys.argv[1]))
"""
sys.exit(mutation.supervise(sys.argv[1], 'ops deploy', [sys.executable, '-c', side_effect, sys.argv[2]], os.environ))
'''


class MutationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    @staticmethod
    def environment(**extra):
        return {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), **extra}

    def child(self, operation='child', wait_s=0, hold_s=0, *, wait=True, **extra):
        argv = [sys.executable, '-c', CHILD, str(self.root), operation, str(wait_s), str(hold_s)]
        if wait:
            return subprocess.run(argv, env=self.environment(**extra), capture_output=True, text=True,
                                  check=True, timeout=15).stdout.strip()
        process = subprocess.Popen(argv, env=self.environment(**extra), stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.stop, process)
        return process

    @staticmethod
    def stop(process):
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)

    def journal(self):
        return [json.loads(line) for line in (self.root / mutation.JOURNAL).read_text().splitlines()]

    def eventually(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            self.assertLess(time.monotonic(), deadline, 'operation did not reach expected state')
            time.sleep(0.02)

    def start_deploy(self, code=0):
        process = subprocess.Popen([sys.executable, '-c', DEPLOY, str(self.root), str(code)], env=self.environment())
        self.addCleanup(self.stop, process)
        self.eventually((self.root / 'ready').exists)
        self.addCleanup((self.root / 'finish').touch)
        return process

    def test_forged_environment_cannot_avoid_lock_or_choose_another_state_root(self):
        override = self.root / 'override'
        with mutation.hold(self.root, 'claim worker-a'):
            self.assertEqual(self.child(**{mutation.HELD: str(os.getpid()), mutation.STATE_ROOT: str(override)}),
                             'busy claim worker-a')
            self.assertFalse(override.exists())
        self.assertEqual(self.child(**{mutation.HELD: 'forged'}), 'held')

    def test_nested_ownership_is_root_and_lifetime_scoped(self):
        with mutation.hold(self.root, 'claim worker-a') as owner:
            mutation.require(self.root, owner)
            with self.assertRaises(PermissionError):
                mutation.require(self.root / 'other', owner)
            with self.assertRaises(mutation.Busy):
                with mutation.hold(self.root, 'route'):
                    self.fail('a second open of the same lock must be excluded')
        with self.assertRaises(PermissionError):
            mutation.require(self.root, owner)

    def test_wrong_inode_nonce_and_independent_open_are_refused(self):
        with mutation.hold(self.root, 'claim worker-a') as owner, tempfile.TemporaryFile() as unrelated:
            with self.assertRaises(PermissionError):
                mutation._verify_descriptor(self.root, unrelated.fileno(), owner.pid, owner.nonce)
            with self.assertRaises(PermissionError):
                mutation._verify_descriptor(self.root, owner.fd, owner.pid, 'forged')
            with (self.root / mutation.LOCK).open('r+') as separately_opened:
                with self.assertRaises(BlockingIOError):
                    mutation._verify_descriptor(self.root, separately_opened.fileno(), owner.pid, owner.nonce)

    def test_validation_exception_is_terminal_and_releases_without_fencing(self):
        with self.assertRaises(ValueError):
            with mutation.hold(self.root, 'route set x'):
                raise ValueError('validation failed')
        end = self.journal()[-1]
        self.assertEqual((end['event'], end['ok'], end['outcome'], end['residual']), ('end', False, 'failed', []))
        self.assertEqual(self.child(), 'held')

    def test_the_journal_keeps_existing_fields_and_one_start_and_end(self):
        with mutation.hold(self.root, 'claim worker-b', env={'AGENTIAC_ACTOR': 'fixture'}) as owner:
            self.assertEqual(json.loads((self.root / mutation.LOCK).read_text())['operation'], 'claim worker-b')
            owner.begin()
        start, end = self.journal()
        self.assertEqual((start['event'], end['event']), ('start', 'end'))
        self.assertEqual((start['actor'], end['actor']), ('fixture', 'fixture'))
        self.assertEqual(start['id'], end['id'])
        self.assertEqual((end['ok'], end['outcome'], end['residual']), (True, 'succeeded', []))
        self.assertFalse((self.root / mutation.INTENT).exists())

    def test_waiting_process_acquires_after_holder_releases(self):
        holder = self.child('reclaim', hold_s=0.4, wait=False)
        lock = self.root / mutation.LOCK
        self.eventually(lambda: lock.exists() and b'reclaim' in lock.read_bytes())
        with mutation.hold(self.root, 'recover', wait_s=3):
            pass
        self.assertEqual(holder.communicate(timeout=10)[0].strip(), 'held')

    def test_busy_error_names_the_holder(self):
        with mutation.hold(self.root, 'ops deploy'):
            with self.assertRaisesRegex(SystemExit, 'ops deploy'):
                with mutation.hold_or_exit(self.root, 'claim worker-a'):
                    self.fail('lock must exclude another operation')

    def test_deploy_holds_until_child_exits_and_records_terminal_success(self):
        process = self.start_deploy()
        self.assertEqual(self.child(), 'busy ops deploy')
        self.assertTrue((self.root / mutation.INTENT).is_file())
        (self.root / 'finish').touch()
        self.assertEqual(process.wait(timeout=10), 0)
        end = self.journal()[-1]
        self.assertEqual((end['operation'], end['event'], end['outcome']), ('ops deploy', 'end', 'succeeded'))
        self.assertEqual(self.child(), 'held')

    def test_nonzero_exit_is_journalled_and_keeps_uncertain_remote_work_fenced(self):
        process = self.start_deploy(code=9)
        (self.root / 'finish').touch()
        self.assertEqual(process.wait(timeout=10), 9)
        end = self.journal()[-1]
        self.assertEqual((end['ok'], end['returncode'], end['outcome']), (False, 9, 'uncertain'))
        self.assertEqual(end['residual'][0]['state'], 'unconfirmed')
        self.assertEqual(self.child(), 'unresolved ops deploy')

    def test_killed_monitor_cannot_release_live_child_or_clear_unconfirmed_intent(self):
        process = self.start_deploy()
        process.kill()
        self.assertLess(process.wait(timeout=10), 0)
        self.assertEqual(self.child(), 'busy ops deploy')
        intent = json.loads((self.root / mutation.INTENT).read_text())
        with self.assertRaises(mutation.Busy):
            mutation.reconcile(self.root, intent['id'])
        (self.root / 'finish').touch()
        self.eventually(lambda: self.child() == 'unresolved ops deploy')
        self.assertEqual([row['event'] for row in self.journal()], ['start'])
        with self.assertRaises(ValueError):
            mutation.reconcile(self.root, 'wrong-intent')
        mutation.reconcile(self.root, intent['id'])
        self.assertEqual(self.journal()[-1]['reconciled_intent'], intent['id'])
        self.assertEqual(self.child(), 'held')

    def test_missing_program_has_no_remote_work_or_residual(self):
        with self.assertRaises(FileNotFoundError):
            mutation.supervise(self.root, 'ops deploy', [str(self.root / 'missing')], self.environment())
        self.assertEqual(self.journal()[-1]['outcome'], 'failed')
        self.assertEqual(self.child(), 'held')

    def test_corrupt_intent_is_never_interpreted_as_no_work(self):
        with mutation.hold(self.root, 'setup'):
            pass
        (self.root / mutation.INTENT).write_text('{')
        with self.assertRaises(mutation.Unresolved) as raised:
            with mutation.hold(self.root, 'recover'):
                self.fail('a corrupt intent must fence mutations')
        corrupt_id = raised.exception.holder['id']
        self.assertTrue(corrupt_id.startswith('corrupt:'))
        with self.assertRaises(ValueError):
            mutation.reconcile(self.root, 'wrong-intent')
        mutation.reconcile(self.root, corrupt_id)
        end = self.journal()[-1]
        self.assertEqual(end['reconciled_intent'], corrupt_id)
        self.assertIn('corrupt_intent_sha256', end)
        self.assertEqual(self.child(), 'held')

    def test_owner_succeeded_journals_succeeded_after_failed(self):
        with mutation.hold(self.root, 'calibrate') as owner:
            owner.begin()
            owner.failed()
            owner.succeeded()
        end = self.journal()[-1]
        self.assertTrue(end['ok'])
        self.assertEqual(end['outcome'], 'succeeded')
        self.assertEqual(end['returncode'], 0)

    def test_legacy_claim_record_test_seam_retains_its_mapping(self):
        self.assertEqual(mutation.state_root('/x', {}), Path('/x'))
        self.assertEqual(mutation.state_root('/x', {mutation.STATE_ROOT: '/y'}), Path('/y'))


if __name__ == '__main__':
    unittest.main()
