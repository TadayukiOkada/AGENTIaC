"""Exercise the public parser and its disabled default."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentiac import command


class WorkflowCLITests(unittest.TestCase):
    def test_help_exposes_managed_workflow_commands(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exited:
            command.main(['run', '--help'])
        self.assertEqual(exited.exception.code, 0)
        for verb in ('submit', 'show', 'events', 'cancel', 'resume'):
            self.assertIn(verb, output.getvalue())

    def test_disabled_site_does_not_create_execution_state(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(command, 'ROOT', Path(temporary)):
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                code = command.main(['run', 'resume', 'b3204a29-152d-44e1-9d44-027764845c19'])
            self.assertEqual(code, 1)
            self.assertIn('disabled', output.getvalue())
            self.assertEqual(list(Path(temporary).iterdir()), [])
