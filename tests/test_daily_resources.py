"""Unit tests for optional `agents/pi/daily.json` declarations and `declared` graph validation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
sys.path.insert(0, str(CODE / 'tests'))
from agentiac import daily_resources, declared  # noqa: E402
from test_declared import write_synthetic_site  # noqa: E402


class DailyResourcesSchemaTests(unittest.TestCase):
    def test_missing_file_returns_empty_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(daily_resources.read(root))
            self.assertEqual(daily_resources.resolve(root), daily_resources.empty())

    def test_valid_declaration_accepts_absolute_home_and_site_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'site'
            home = Path(tmp) / 'home'
            (root / 'agents/pi').mkdir(parents=True)
            doc = {
                'schema_version': 1,
                'context_files': ['~/.pi/agent/AGENTS.md', 'agents/shared-rules.md', '/opt/shared/AGENTS.md'],
                'skills': ['~/.pi/agent/skills', 'agents/extra-skills'],
                'extensions': ['~/.pi/agent/extensions'],
                'prompts': ['~/.pi/agent/prompts'],
                'themes': ['~/.pi/agent/themes'],
                'mcp_configs': ['~/.pi/agent/mcp.json'],
            }
            (root / daily_resources.PATH).write_text(json.dumps(doc))
            self.assertEqual(daily_resources.problems(doc), [])
            resolved = daily_resources.resolve(root, home=home)
            self.assertEqual(resolved['context_files'], [
                home / '.pi/agent/AGENTS.md',
                (root / 'agents/shared-rules.md').resolve(),
                Path('/opt/shared/AGENTS.md'),
            ])
            self.assertEqual(resolved['skills'], [
                home / '.pi/agent/skills',
                (root / 'agents/extra-skills').resolve(),
            ])
            self.assertEqual(resolved['mcp_configs'], [home / '.pi/agent/mcp.json'])

    def test_problems_reject_unknown_keys_bad_version_duplicates_and_bad_paths(self):
        self.assertEqual(daily_resources.problems(['not-a-dict']),
                         ['agents/pi/daily.json: must contain a JSON object'])
        found = daily_resources.problems({
            'schema_version': 2,
            'extra_key': [],
            'skills': 'not-a-list',
            'context_files': [
                '',
                '~',
                '~other/AGENTS.md',
                '~/../escape.md',
                '../escape.md',
                '/a/../b.md',
                '/trailing/slash/',
                '.',
                '~/.pi/agent/AGENTS.md',
                '~/.pi/agent/AGENTS.md',
            ],
        })
        self.assertTrue(any('unknown field(s): extra_key' in item for item in found), found)
        self.assertTrue(any('schema_version must be 1' in item for item in found), found)
        self.assertTrue(any('skills: must be a list of paths' in item for item in found), found)
        self.assertTrue(any('duplicate path' in item for item in found), found)
        # All 8 invalid path specs must be flagged.
        invalid_items = [item for item in found if 'must be a canonical absolute' in item]
        self.assertEqual(len(invalid_items), 8, found)

    def test_site_relative_symlink_escaping_root_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'site'
            outside = Path(tmp) / 'outside.md'
            outside.write_text('# outside\n')
            (root / 'agents/pi').mkdir(parents=True)
            (root / 'agents/escape.md').symlink_to(outside)
            (root / daily_resources.PATH).write_text(json.dumps({
                'schema_version': 1,
                'context_files': ['agents/escape.md'],
            }))
            with self.assertRaises(daily_resources.DailyResourceError) as raised:
                daily_resources.resolve(root)
            self.assertIn('resolves outside the site root', str(raised.exception))

    def test_malformed_json_raises_daily_resource_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'agents/pi').mkdir(parents=True)
            (root / daily_resources.PATH).write_text('{broken')
            with self.assertRaises(daily_resources.DailyResourceError):
                daily_resources.resolve(root)


class DeclaredIntegrationTests(unittest.TestCase):
    def test_declared_references_validate_optional_daily_pi_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_synthetic_site(root)
            self.assertEqual(declared.references(declared.load(root)), [])

            daily = root / daily_resources.PATH
            daily.write_text(json.dumps({
                'schema_version': 1,
                'context_files': ['~/.pi/agent/AGENTS.md'],
                'skills': ['~/.pi/agent/skills'],
                'mcp_configs': ['~/.pi/agent/mcp.json'],
            }))
            self.assertEqual(declared.references(declared.load(root)), [])

            daily.write_text(json.dumps({
                'schema_version': 1,
                'skills': ['../outside'],
                'bogus': True,
            }))
            problems = declared.references(declared.load(root))
            self.assertTrue(any('unknown field(s): bogus' in item for item in problems), problems)
            self.assertTrue(any('agents/pi/daily.json skills:' in item for item in problems), problems)


if __name__ == '__main__':
    unittest.main()
