"""Worker receipts bind the launched engine and verified bytes to one live process."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentiac import identities, load_receipt

CORE = Path(__file__).resolve().parents[1]
IMAGE = 'sha256:' + 'c' * 64
READY_PORT = 18886
ENGINE_PORT = 8080
ENDPOINT = 'fixture-inference'
MODEL = 'fixture.gguf'
PROCESS = 17

spec = importlib.util.spec_from_file_location('receipt_profile_fixture', CORE / 'scripts/serve-profile.py')
profile_launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile_launcher)


class LaunchFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.proc = self.root / 'proc'
        boot = self.proc / 'sys/kernel/random/boot_id'
        boot.parent.mkdir(parents=True)
        boot.write_text('boot-fixture')
        self.weights = self.root / 'weights'
        self.weights.mkdir()
        (self.weights / MODEL).write_bytes(b'pinned model bytes')
        model = {'revision': 'model-revision', 'files': [{'path': MODEL, 'size': 18,
                  'sha256': hashlib.sha256(b'pinned model bytes').hexdigest()}]}
        (self.weights / 'verified.json').write_text(json.dumps(model))
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'model': model, 'context': 1024}, indent=2))
        self.command = ['fixture-engine', '/model/' + MODEL, '--max-context', '1024', '--port', str(ENGINE_PORT)]
        self.argv = ['docker', 'run', '-e', 'ENGINE_THREADS=2', IMAGE, *self.command]
        self.settings = {'manifest_bytes': self.manifest.read_bytes(), 'model': model, 'weights': self.weights,
                         'argv': self.argv, 'image': IMAGE, 'image_tag': None, 'endpoint': ENDPOINT,
                         'port': READY_PORT, 'context': 1024, 'epoch': 'fixture-unit-epoch'}
        self.inspect = {'Id': 'container-id', 'State': {'Running': True, 'Pid': PROCESS}, 'Image': IMAGE,
                        'Path': self.command[0], 'Args': self.command[1:], 'Config': {'Env': ['ENGINE_THREADS=2']},
                        'Mounts': [{'Type': 'bind', 'Source': str(self.weights), 'Destination': '/model', 'RW': False}],
                        'HostConfig': {'NetworkMode': 'bridge'}, 'NetworkSettings': {
                            'Ports': {f'{ENGINE_PORT}/tcp': [{'HostIp': '127.0.0.1', 'HostPort': str(READY_PORT)}]}}}
        self.process(self.command)
        self.receipt_path = self.root / load_receipt.NAME

    def process(self, argv, start=424242):
        folder = self.proc / str(PROCESS)
        folder.mkdir(exist_ok=True)
        (folder / 'stat').write_text(f'{PROCESS} (engine with ) marker) S ' + '0 ' * 18 + str(start))
        (folder / 'cmdline').write_bytes(b'\0'.join(os.fsencode(word) for word in argv) + b'\0')
        executable = folder / 'exe'
        if not executable.exists():
            executable.write_text('fixture binary')

    def capture(self, **overrides):
        return load_receipt.Launch(**{**self.settings, **overrides})

    def observe(self, launch, initial=None, inspected=None):
        inspected = self.inspect if inspected is None else inspected
        return launch.observe(inspected, initial or launch.process_identity(self.inspect, proc=self.proc),
                              proc=self.proc, hardware=lambda: 'a' * 64)

    def live(self):
        return load_receipt.read_live(self.receipt_path, ENDPOINT, READY_PORT, proc=self.proc)

    def test_after_readiness_manifest_edits_do_not_rewrite_observed_identity(self):
        launch = self.capture()
        self.manifest.write_text('changed before readiness')
        receipt = self.observe(launch)
        load_receipt.publish(self.receipt_path, receipt)
        self.manifest.write_text('changed again after readiness')
        live = self.live()
        self.assertEqual(live, receipt['receipt'])
        self.assertEqual(live['manifest_sha256'], hashlib.sha256(self.settings['manifest_bytes']).hexdigest())
        self.assertEqual(self.receipt_path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn('ENGINE_THREADS=2', self.receipt_path.read_text())
        self.assertNotIn(str(self.weights), json.dumps(live))
        self.assertEqual(identities.observed_receipt({'state': 'ready', 'load_receipt': live,
                                                     'load_receipt_status': 'observed'}), live)

    def test_pid_reuse_after_readiness_makes_the_saved_receipt_unknown(self):
        load_receipt.publish(self.receipt_path, self.observe(self.capture()))
        self.process(self.command, start=424243)
        self.assertIsNone(self.live())

    def test_pid_reuse_during_readiness_prevents_publication(self):
        launch = self.capture()
        initial = launch.process_identity(self.inspect, proc=self.proc)
        self.process(self.command, start=424243)
        with self.assertRaisesRegex(ValueError, 'generation changed'):
            self.observe(launch, initial)

    def test_a_same_pid_exec_or_changed_options_disqualify_observation(self):
        launch = self.capture()
        initial = launch.process_identity(self.inspect, proc=self.proc)
        self.process([*self.command, '--unknown'])
        with self.assertRaisesRegex(ValueError, 'argv differs'):
            self.observe(launch, initial)
        self.process(self.command)
        config = {**self.inspect, 'Config': {'Env': ['ENGINE_THREADS=4']}}
        with self.assertRaisesRegex(ValueError, 'environment'):
            self.observe(launch, initial, config)

    def replaced(self, engine=None):
        """A launch through `--entrypoint` whose launcher becomes a server, with or without an engine child."""
        model = '/model/' + MODEL
        options = ['--max-context', '1024', '--port', str(ENGINE_PORT)]
        declared = {'from': ['launcher', 'serve'], 'to': ['python', '-m', 'server', '--model'],
                    **({'engine': engine} if engine else {})}
        argv = ['docker', 'run', '-e', 'ENGINE_THREADS=2', '--entrypoint', 'launcher', IMAGE, 'serve', model, *options]
        self.inspect.update(Path='launcher', Args=['serve', model, *options])
        self.running = ['python', '-m', 'server', '--model', model, *options]
        return self.capture(argv=argv, process=declared)

    def engine(self, path, argv, **where):
        """The server's child running the file at PATH, as the kernel shows it: `exe` is that very file."""
        shown = self.proc / str(where.get('pid', PROCESS + 1)) / 'exe'
        shown.unlink(missing_ok=True)  # first: `child` writes through an earlier link into the engine file
        self.child([str(path), *argv], **where)
        shown.unlink()
        shown.symlink_to(path)

    def child(self, argv, start=500, pid=PROCESS + 1, parent=PROCESS):
        folder = self.proc / str(pid)
        folder.mkdir(exist_ok=True)
        (folder / 'stat').write_text(f'{pid} (child) S {parent} ' + '0 ' * 17 + str(start))
        (folder / 'cmdline').write_bytes(b'\0'.join(os.fsencode(word) for word in argv) + b'\0')
        (folder / 'exe').write_text('engine binary')

    def test_a_declared_launcher_that_replaces_itself_is_observed_as_the_process_it_becomes(self):
        launch = self.replaced()
        self.process(self.running)
        record = self.observe(launch)
        self.assertNotIn('engine_process', record)
        self.assertEqual(record['receipt']['process_argv_digest'], load_receipt.digest(self.running))
        load_receipt.publish(self.receipt_path, record)
        self.assertEqual(self.live(), record['receipt'])
        self.process([*self.running, '--unknown'])
        self.assertIsNone(self.live())
        with self.assertRaisesRegex(ValueError, 'argv differs'):
            launch.process_identity(self.inspect, proc=self.proc)

    def test_the_replacement_may_still_be_coming_when_docker_returns_but_not_forever(self):
        launch = self.replaced()
        self.process(['launcher', *self.inspect['Args']])
        with patch.object(load_receipt.time, 'sleep', side_effect=lambda _: self.process(self.running)) as sleep:
            launch.process_identity(self.inspect, proc=self.proc)
        sleep.assert_called_once()
        self.process(['launcher', *self.inspect['Args']])
        with patch.object(load_receipt, 'REEXEC_WAIT_S', 0), self.assertRaisesRegex(ValueError, 'argv differs'):
            launch.process_identity(self.inspect, proc=self.proc)

    def test_an_undeclared_or_wrong_replacement_stays_unobserved(self):
        self.replaced()
        plain = self.capture(argv=['docker', 'run', '--entrypoint=launcher', IMAGE, *self.inspect['Args']])
        self.process(self.running)
        with self.assertRaisesRegex(ValueError, 'argv differs'):
            plain.process_identity(self.inspect, proc=self.proc)
        for declared, problem in (({'from': ['other'], 'to': ['python']}, 'does not describe'),
                                  ({'from': ['fixture-engine']}, 'from, to')):
            with self.subTest(declared=declared), self.assertRaisesRegex(ValueError, problem):
                self.capture(process=declared)
        with self.assertRaisesRegex(ValueError, 'entrypoint'):
            self.capture(argv=['docker', 'run', '--entrypoint', 'a', '--entrypoint=b', IMAGE, *self.command])

    def test_the_engine_child_must_hold_the_model_and_its_restart_makes_the_receipt_unknown(self):
        launch = self.replaced(engine='/opt/engine')
        self.process(self.running)
        with self.assertRaisesRegex(ValueError, '0 engine processes'):
            self.observe(launch)
        self.child(['/opt/engine', '--model', '/model/other.gguf'])
        with self.assertRaisesRegex(ValueError, 'model path'):
            self.observe(launch)
        self.child(['/opt/engine', '--model', '/model/' + MODEL])
        self.child(['/opt/engine', '--model', '/model/' + MODEL], pid=PROCESS + 2, parent=1)  # another server's
        self.child(['helper'], pid=PROCESS + 3)
        record = self.observe(launch)
        load_receipt.publish(self.receipt_path, record)
        self.assertEqual(self.live(), record['receipt'])
        self.child(['/opt/engine', '--model', '/model/' + MODEL], start=501)
        self.assertIsNone(self.live())
        self.child(['/opt/engine', '--model', '/model/' + MODEL], pid=PROCESS + 4)
        with self.assertRaisesRegex(ValueError, '2 engine processes'):
            self.observe(launch)

    def test_context_image_mount_and_port_must_match_the_launch(self):
        with self.assertRaisesRegex(ValueError, 'context'):
            self.capture(context=2048)
        launch = self.capture()
        for discrepancy in ({'Image': 'sha256:' + 'b' * 64}, {'Mounts': []},
                            {'NetworkSettings': {'Ports': {}}}):
            with self.subTest(discrepancy=discrepancy), self.assertRaises(ValueError):
                self.observe(launch, inspected={**self.inspect, **discrepancy})
        edited = list(self.argv)
        edited[edited.index('1024')] = '2048'
        other = self.capture(argv=edited, context=2048)
        actual = [word if word != '1024' else '2048' for word in self.command]
        self.process(actual)
        second = {**self.inspect, 'Args': actual[1:]}
        initial = other.process_identity(second, proc=self.proc)
        self.assertEqual(self.observe(other, initial, second)['receipt']['context_per_request'], 2048)

    def test_weight_changes_and_wrong_pin_markers_refuse_a_receipt(self):
        launch = self.capture()
        (self.weights / MODEL).write_bytes(b'changed model')
        with self.assertRaisesRegex(ValueError, 'artifacts changed'):
            self.observe(launch)
        with self.assertRaises(ValueError):
            self.capture()
        (self.weights / 'verified.json').write_text(json.dumps({'revision': 'model-revision', 'files': 1}))
        with self.assertRaises(TypeError):
            self.capture()

    def test_corrupt_boot_or_legacy_identity_does_not_count_as_observation(self):
        receipt = self.observe(self.capture())
        load_receipt.publish(self.receipt_path, receipt)
        (self.proc / 'sys/kernel/random/boot_id').write_text('new-boot')
        self.assertIsNone(self.live())
        self.receipt_path.write_text('{')
        self.assertIsNone(self.live())
        self.assertIsNone(identities.observed_receipt({'state': 'ready', 'identity': {'manifest_hash': 'expected'}}))

    def test_manual_external_profile_remains_unknown(self):
        self.assertIsNone(profile_launcher.capture_launch(self.root, b'{}', {'local_model_path': '/external.gguf'},
                                                           {}, IMAGE, self.argv, ENDPOINT))

    def test_profile_publishes_after_observing_the_cidfile_container(self):
        launch = self.capture()
        result = self.observe(launch)
        running = unittest.mock.Mock()
        running.poll.return_value = None
        running.wait.return_value = 0

        @contextlib.contextmanager
        def popen(argv):
            Path(argv[argv.index('--cidfile') + 1]).write_text(self.inspect['Id'])
            yield running

        with patch.object(profile_launcher.subprocess, 'Popen', side_effect=popen), \
                patch.object(profile_launcher, 'inspect_container', return_value=self.inspect), \
                patch.object(profile_launcher, 'ready', return_value=True), \
                patch.object(launch, 'process_identity', return_value=(self.inspect['Id'],)), \
                patch.object(launch, 'observe', return_value=result) as observe:
            self.assertEqual(profile_launcher.serve_observed(self.root, {'port': READY_PORT},
                                                             ENDPOINT, self.argv, launch), 0)
        observe.assert_called_once_with(self.inspect, (self.inspect['Id'],))
        self.assertEqual(self.live(), result['receipt'])

    def test_strata_launch_publishes_and_validates_systemd_procfs_receipt(self):
        strata_root = self.root / 'strata'
        (strata_root / 'data/models/repo').mkdir(parents=True)
        weight = strata_root / 'data/models/repo/model.gguf'
        weight.write_bytes(b'strata-weight')
        weight_sha = hashlib.sha256(b'strata-weight').hexdigest()
        engine = strata_root / 'engine.bin'
        engine.write_bytes(b'strata-engine')
        engine_sha = hashlib.sha256(b'strata-engine').hexdigest()
        prepared = {
            'stage': 'prepared',
            'weights': {'model.gguf': weight_sha},
            'engine': str(engine),
            'engine_sha256': engine_sha,
        }
        prepared_path = strata_root / 'prepare-b-state.json'
        prepared_path.write_text(json.dumps(prepared))
        runtime_config = strata_root / 'runtime-b-config.json'
        runtime_config.write_text('{}')
        backend = {
            'id': 'b',
            'source_revision': 'rev1',
            'files': [{'path': 'sub/model.gguf', 'size': 13, 'sha256': weight_sha}],
        }
        server_argv = [str(strata_root / '.venv/bin/python'), 'serve/server.py', '--port', str(READY_PORT)]
        engine_argv = ['--max-context', '262144']
        self.process(server_argv)
        launch = load_receipt.StrataLaunch(
            manifest_bytes=b'{"id":"b"}',
            backend=backend,
            prepared=prepared,
            prepared_path=prepared_path,
            root=strata_root,
            runtime_config=runtime_config,
            serve_argv=['sudo', '-n', 'systemd-run', *server_argv],
            server_argv=server_argv,
            engine_argv=engine_argv,
            endpoint=ENDPOINT,
            port=READY_PORT,
            context=262144,
            epoch='static-deploy-epoch',
        )
        self.engine(engine, ['--serve', '--native', str(weight), *engine_argv])
        record = launch.observe(PROCESS, proc=self.proc, hardware=lambda: 'b' * 64)
        self.assertEqual(record['receipt']['provenance'], load_receipt.STRATA_PROVENANCE)
        self.assertEqual(record['receipt']['claim_or_deploy_epoch'], 'static-deploy-epoch')
        load_receipt.publish(self.receipt_path, record)
        self.assertEqual(self.live(), record['receipt'])
        self.process([*server_argv, '--tamper'])
        self.assertIsNone(self.live())

    def test_strata_launch_accepts_prepared_exe_key_and_rejects_missing_or_mismatched(self):
        strata_root = self.root / 'strata-exe'
        (strata_root / 'data/models/repo').mkdir(parents=True)
        weight = strata_root / 'data/models/repo/model.gguf'
        weight.write_bytes(b'strata-weight')
        weight_sha = hashlib.sha256(b'strata-weight').hexdigest()
        engine = strata_root / 'engine.bin'
        engine.write_bytes(b'strata-engine')
        engine_sha = hashlib.sha256(b'strata-engine').hexdigest()
        other_engine = strata_root / 'other.bin'
        other_engine.write_bytes(b'other-engine')
        prepared_path = strata_root / 'prepare-b-state.json'
        runtime_config = strata_root / 'runtime-b-config.json'
        runtime_config.write_text('{}')
        backend = {
            'id': 'b',
            'source_revision': 'rev1',
            'files': [{'path': 'sub/model.gguf', 'size': 13, 'sha256': weight_sha}],
        }
        server_argv = [str(strata_root / '.venv/bin/python'), 'serve/server.py', '--port', str(READY_PORT)]
        engine_argv = ['--max-context', '262144']
        self.process(server_argv)

        prepared_exe_only = {
            'stage': 'prepared',
            'weights': {'model.gguf': weight_sha},
            'exe': str(engine),
            'engine_sha256': engine_sha,
        }
        prepared_path.write_text(json.dumps(prepared_exe_only))
        launch = load_receipt.StrataLaunch(
            manifest_bytes=b'{"id":"b"}',
            backend=backend,
            prepared=prepared_exe_only,
            prepared_path=prepared_path,
            root=strata_root,
            runtime_config=runtime_config,
            serve_argv=['sudo', '-n', 'systemd-run', *server_argv],
            server_argv=server_argv,
            engine_argv=engine_argv,
            endpoint=ENDPOINT,
            port=READY_PORT,
            context=262144,
            epoch='managed-epoch',
        )
        self.engine(engine, ['--serve', '--native', str(weight), *engine_argv])
        record = launch.observe(PROCESS, proc=self.proc, hardware=lambda: 'b' * 64)
        load_receipt.publish(self.receipt_path, record)
        self.assertEqual(self.live(), record['receipt'])

        for bad_prepared, pattern in (
            ({'stage': 'prepared', 'weights': {'model.gguf': weight_sha}, 'engine_sha256': engine_sha},
             'missing engine executable path'),
            ({**prepared_exe_only, 'engine': str(other_engine)}, 'disagree'),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                load_receipt.StrataLaunch(
                    manifest_bytes=b'{"id":"b"}',
                    backend=backend,
                    prepared=bad_prepared,
                    prepared_path=prepared_path,
                    root=strata_root,
                    runtime_config=runtime_config,
                    serve_argv=['sudo', '-n', 'systemd-run', *server_argv],
                    server_argv=server_argv,
                    engine_argv=engine_argv,
                    endpoint=ENDPOINT,
                    port=READY_PORT,
                    context=262144,
                    epoch='managed-epoch',
                )

    def shape_engine(self):
        """An engine installed as a Strata component: its own context flag, a named `exe`, a second tokenizer folder."""
        self.strata = self.root / 'shape'
        files = {'shape/model.strata': b'shape-weights', 'shape/tokenizer/tokenizer.json': b'pinned-tokenizer'}
        for path, content in files.items():
            target = self.strata / 'data/models' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        served = self.strata / 'data/models/shape/tokenizer-serve/tokenizer.json'
        served.parent.mkdir()
        served.write_bytes(b'what the server derives')
        self.binary = engine = self.strata / 'home/engine/strata-shape'
        engine.parent.mkdir(parents=True)
        engine.write_bytes(b'shape-engine')
        self.model = str(self.strata / 'data/models/shape/model.strata')
        self.backend = {'id': 's', 'source_revision': 'rev', 'engine_binary': 'strata-shape',
                        'engine_options': {'max_context': '--ctx'},
                        'files': [{'path': path, 'size': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
                                  for path, content in files.items()]}
        self.prepared = {'stage': 'prepared', 'engine': str(engine), 'exe': 'component:strata-shape',
                         'engine_sha256': hashlib.sha256(b'shape-engine').hexdigest(),
                         'weights': {Path(row['path']).name: row['sha256'] for row in self.backend['files']}}
        self.server = [str(self.strata / '.venv/bin/python'), 'serve/server.py', '--port', str(READY_PORT)]
        for name in ('prepare-s-state.json', 'runtime-s-config.json'):
            (self.strata / name).write_text('{}')

    def shape_launch(self, engine_argv=('--model', 'm', '--ctx', '262144'), **prepared):
        return load_receipt.StrataLaunch(
            manifest_bytes=b'{"id":"s"}', backend=self.backend, prepared={**self.prepared, **prepared},
            prepared_path=self.strata / 'prepare-s-state.json', root=self.strata,
            runtime_config=self.strata / 'runtime-s-config.json', serve_argv=['systemd-run', *self.server],
            server_argv=self.server, engine_argv=list(engine_argv), endpoint=ENDPOINT, port=READY_PORT,
            context=262144, epoch='claim')

    def test_a_shape_engine_is_observed_and_the_pinned_tokenizer_is_the_one_bound(self):
        self.shape_engine()
        launch = self.shape_launch()
        self.serve_shape()
        record = self.shape_observe(launch)
        self.assertEqual(record['receipt']['context_per_request'], 262144)
        bound = [path for path in record['artifacts'] if path.endswith('tokenizer.json')]
        self.assertEqual(bound, [str(self.strata / 'data/models/shape/tokenizer/tokenizer.json')])
        load_receipt.publish(self.receipt_path, record)
        self.assertEqual(self.live(), record['receipt'])
        Path(bound[0]).write_bytes(b'edited-tokenizer')
        self.assertIsNone(self.live())

    def serve_shape(self, *argv, binary=None, **where):
        self.process(self.server)
        self.engine(binary or self.binary, argv or ['--serve', '--model', self.model, '--ctx', '262144'], **where)

    def shape_observe(self, launch):
        return launch.observe(PROCESS, proc=self.proc, hardware=lambda: 'b' * 64)

    def test_a_strata_receipt_describes_the_engine_that_runs_not_the_config(self):
        self.shape_engine()
        launch = self.shape_launch()
        other = self.binary.with_name('another-build')
        other.write_bytes(b'shape-engine')
        for wrong, argv in (
                ('actual context', ('--serve', '--model', self.model, '--ctx', '131072')),
                ('actual context', ('--serve', '--model', self.model, '--max-context', '262144')),
                ('not pinned', ('--serve', '--model', '/elsewhere/model.strata', '--ctx', '262144')),
                ('not pinned', ('--serve', '--model', '/elsewhere/m.strata', '--draft', self.model, '--ctx', '262144')),
                ('not pinned', ('--serve', '--ctx', '262144'))):
            with self.subTest(argv=argv), self.assertRaisesRegex(ValueError, wrong):
                self.serve_shape(*argv)
                self.shape_observe(launch)
        self.serve_shape()
        shown = self.proc / str(PROCESS + 1) / 'exe'  # the prepared path as argv[0], another file behind it
        shown.unlink()
        shown.symlink_to(other)
        self.assertEqual(launch.engine_process(PROCESS, proc=self.proc), [])
        with self.assertRaisesRegex(ValueError, '0 engine processes'):
            self.shape_observe(launch)

    def test_an_engine_replaced_between_the_probe_and_the_receipt_is_not_the_one_that_was_ready(self):
        self.shape_engine()
        launch = self.shape_launch()
        self.serve_shape()
        probed = launch.engine_process(PROCESS, proc=self.proc)
        record = launch.observe(PROCESS, probed, proc=self.proc, hardware=lambda: 'b' * 64)
        self.assertEqual(record['engine_process'], probed)
        self.assertEqual(record['receipt']['actual_options_digest'], load_receipt.digest(
            {'engine_args': ['--serve', '--model', self.model, '--ctx', '262144']}))
        self.serve_shape(start=501)
        for before in (probed, []):
            with self.subTest(before=before), self.assertRaisesRegex(ValueError, 'while its readiness was probed'):
                launch.observe(PROCESS, before, proc=self.proc, hardware=lambda: 'b' * 64)

    def test_an_engine_restarted_under_the_same_server_makes_a_strata_receipt_unknown(self):
        self.shape_engine()
        launch = self.shape_launch()
        self.serve_shape()
        record = self.shape_observe(launch)
        load_receipt.publish(self.receipt_path, record)
        self.assertEqual(self.live(), record['receipt'])
        load_receipt.publish(self.receipt_path, {key: record[key] for key in ('receipt', 'artifacts')})
        self.assertIsNone(self.live())  # an older version's record, which cannot tell
        load_receipt.publish(self.receipt_path, record)
        self.serve_shape(start=501)
        self.assertIsNone(self.live())

    def test_an_engine_that_reads_a_pack_need_not_name_the_pinned_files(self):
        self.shape_engine()
        launch = self.shape_launch(pack=str(self.strata / 'data/packs/shape'))
        self.serve_shape('--serve', '--pack', str(self.strata / 'data/packs/shape'), '--ctx', '262144')
        self.assertTrue(load_receipt.valid(self.shape_observe(launch)['receipt']))

    def test_only_the_declared_component_stands_for_the_engine_path(self):
        self.shape_engine()
        with self.assertRaises(OSError):
            self.shape_launch(exe='component:another-engine')
        with self.assertRaisesRegex(ValueError, 'missing engine executable path'):
            self.shape_launch(engine=None)

    def test_the_context_comes_from_the_declared_flag_alone(self):
        self.shape_engine()
        for argv in (['--ctx', '131072'], ['--max-context', '262144'], ['--ctx', '262144', '--ctx', '131072']):
            with self.subTest(argv=argv), self.assertRaisesRegex(ValueError, 'actual context'):
                self.shape_launch(engine_argv=argv)

    def test_a_pin_that_is_not_where_it_is_declared_must_have_a_unique_name(self):
        self.shape_engine()
        (self.strata / 'data/models/shape/tokenizer').rename(self.strata / 'data/models/shape/elsewhere')
        with self.assertRaisesRegex(ValueError, 'missing or ambiguous'):
            self.shape_launch()
