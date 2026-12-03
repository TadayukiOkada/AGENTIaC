"""Allowlisted, pinned discovery and immutable update drafts."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from agentiac.discovery import discover, save_draft, verify_artifacts


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.artifact = b'model fixture'
        self.metadata = {
            'revision': 'a' * 40, 'repository': 'fixture/model', 'license': 'mit',
            'license_sha256': 'b' * 64,
            'files': [{'path': 'model.bin', 'bytes': len(self.artifact),
                       'sha256': hashlib.sha256(self.artifact).hexdigest()}],
        }
        self.body = json.dumps(self.metadata).encode()
        self.item = {'kind': 'model', 'url': 'https://models.example.invalid/model.json',
                     'metadata_sha256': hashlib.sha256(self.body).hexdigest(),
                     'repository': 'fixture/model', 'revision': 'a' * 40, 'licenses': ['mit'],
                     'license_sha256': 'b' * 64, 'max_bytes': 1000}
        self.policy = {'origins': ['https://models.example.invalid'], 'candidates': {'fixture': self.item}}
        self.calls = []

    def fetch(self, url, timeout):
        self.calls.append((url, timeout))
        stream = io.BytesIO(self.body)
        stream.geturl = lambda: url
        return stream

    def test_repeated_discovery_has_one_draft_and_verifies_real_bytes(self):
        discovered = discover(self.policy, 'fixture', fetch=self.fetch)
        first = save_draft(self.root, discovered)
        second = save_draft(self.root, discover(self.policy, 'fixture', fetch=self.fetch))
        self.assertEqual(first, second)
        (self.root / 'model.bin').write_bytes(self.artifact)
        self.assertEqual(verify_artifacts(self.root, discovered), discovered.files)
        (self.root / 'model.bin').write_bytes(b'other fixture')
        with self.assertRaises(ValueError):
            verify_artifacts(self.root, discovered)

    def test_disallowed_origin_is_refused_before_fetch(self):
        self.item['url'] = 'https://foreign.example.invalid/model.json'
        with self.assertRaises(ValueError):
            discover(self.policy, 'fixture', fetch=self.fetch)
        self.assertEqual(self.calls, [])

    def test_digest_license_and_size_fail_closed(self):
        for key, value in (('metadata_sha256', 'f' * 64), ('license_sha256', 'c' * 64), ('max_bytes', 1)):
            with self.subTest(key=key):
                original = self.item[key]
                self.item[key] = value
                with self.assertRaises(ValueError):
                    discover(self.policy, 'fixture', fetch=self.fetch)
                self.item[key] = original

    def test_changed_response_url_cannot_supply_approved_metadata(self):
        def redirect(url, timeout):
            stream = io.BytesIO(self.body)
            stream.geturl = lambda: 'https://foreign.example.invalid/model.json'
            return stream

        with self.assertRaisesRegex(ValueError, 'redirect'):
            discover(self.policy, 'fixture', fetch=redirect)

    def test_same_revision_different_metadata_preserves_first_draft(self):
        initial = discover(self.policy, 'fixture', fetch=self.fetch)
        path = save_draft(self.root, initial)
        original = path.read_bytes()
        self.metadata['files'][0]['bytes'] += 1
        self.body = json.dumps(self.metadata).encode()
        self.item['metadata_sha256'] = hashlib.sha256(self.body).hexdigest()
        changed = discover(self.policy, 'fixture', fetch=self.fetch)
        with self.assertRaisesRegex(ValueError, 'different metadata'):
            save_draft(self.root, changed)
        self.assertEqual(path.read_bytes(), original)
