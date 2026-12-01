"""Check the example-site test manifest independently of the modules it lists."""
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'tests/example-site.txt'
INTERPRETERS = {'.venv-dashboard/bin/python'}


def manifest_errors(contents, tracked_modules):
    errors = []
    registered = set()
    for line_number, line in enumerate(contents.splitlines(), 1):
        row = line.split()
        if not row or row[0].startswith('#'):
            continue
        module, *interpreter = row
        if module in registered:
            errors.append(f'line {line_number}: duplicate module {module}')
        registered.add(module)
        if interpreter and (len(interpreter) != 1 or interpreter[0] not in INTERPRETERS):
            errors.append(f'line {line_number}: unknown interpreter field: {" ".join(interpreter)}')

    errors.extend(f'unregistered module {module}' for module in sorted(tracked_modules - registered))
    errors.extend(f'untracked module {module}' for module in sorted(registered - tracked_modules))
    return errors


class ManifestTests(unittest.TestCase):
    def test_accepts_default_and_dashboard_interpreters(self):
        self.assertEqual(manifest_errors(
            '# comment\n\ntest_controls\ntest_ui .venv-dashboard/bin/python',
            {'test_controls', 'test_ui'},
        ), [])

    def test_rejects_bad_registrations(self):
        for contents, diagnostic in (
            ('', 'unregistered module test_controls'),
            ('test_controls\ntest_controls', 'line 2: duplicate module test_controls'),
            ('test_controls\ntest_removed', 'untracked module test_removed'),
            ('test_controls python3', 'line 1: unknown interpreter field: python3'),
            ('test_controls .venv-dashboard/bin/python extra',
             'line 1: unknown interpreter field: .venv-dashboard/bin/python extra'),
        ):
            with self.subTest(contents=contents):
                self.assertIn(diagnostic, manifest_errors(contents, {'test_controls'}))

    def test_every_tracked_core_module_is_registered(self):
        output = subprocess.check_output(
            ['git', 'ls-files', '-z', '--', ':(top,glob)tests/test_*.py'],
            cwd=ROOT, text=True,
        )
        modules = {Path(path).stem for path in output.split('\0') if path}
        self.assertTrue(modules, 'git must list Core test modules')
        self.assertEqual(manifest_errors(MANIFEST.read_text(), modules), [])


if __name__ == '__main__':
    unittest.main()
