"""Isolated cross-layer release rehearsal."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('execution_soak', CODE / 'scripts/execution-soak.py')
soak = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(soak)


class SoakTests(unittest.TestCase):
    def test_each_fault_reconciles_without_releasing_uncertain_work(self):
        with tempfile.TemporaryDirectory() as directory:
            rig = soak.Rehearsal(Path(directory))
            for index, fault in enumerate(soak.FAULTS):
                with self.subTest(fault=fault):
                    rig.exercise(index, fault)
            observed = rig.sample()
        self.assertEqual(observed['active_writer_leases'], 0)
        self.assertEqual(observed['outstanding_requests'], 0)
        self.assertEqual(observed['peak_physical_instances'], 2)
        self.assertEqual(observed['peak_requests'], 2)
        self.assertEqual(observed['peak_agents'], 1)

    def test_seed_is_repeatable_and_covers_all_faults(self):
        from itertools import islice

        first = tuple(islice(soak.schedule(7), len(soak.FAULTS)))
        self.assertEqual(first, tuple(islice(soak.schedule(7), len(soak.FAULTS))))
        self.assertCountEqual(first, soak.FAULTS)

    def test_completed_short_run_cannot_pass_the_day_long_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            report = soak.run(Path(directory), 1, 1, interval=0.01)
        self.assertEqual(report['soak'], 'short-fixture')
        self.assertEqual(report['release_gate'], 'operator-evidence-required')
        self.assertGreater(report['iterations'], 0)
