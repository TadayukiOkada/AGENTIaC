"""Deterministic schedule, report schema, and loopback fixture boundaries."""
import importlib.util
import json
from pathlib import Path
import sys
from threading import Lock, Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import unittest
from unittest.mock import patch

from test_serving_drivers import observation

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/serving-bench.py'
SPEC = importlib.util.spec_from_file_location('serving_bench', SCRIPT)
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)


def cohort(**changes):
    return bench.Cohort.parse({'seed': 11, 'repetitions': 2, 'contexts': [256, 512], 'temperatures': ['cold', 'warm'],
                               'workloads': ['mixed', 'uniform'], **changes})


class FixtureAPI:
    def __init__(self):
        self.sample = 0
        self.calls = []
        self.lock = Lock()

    def describe(self):
        return {'engine': 'llama.cpp', 'build_digest': 'b' * 64, 'fixture': 'agentiac-serving-v1'}

    def reset(self, block, timeout):
        self.sample = 0
        self.concurrency = block['concurrency']

    def observe(self, timeout):
        with self.lock:
            self.sample += 1
            return observation(self.sample, *([self.sample] * self.concurrency))

    def request(self, payload, timeout):
        self.calls.append(payload)
        return {'state': 'complete', 'decode_tokens': 12, 'ttft_s': 0.5, 'latency_s': 2, 'queue_s': 0.1,
                'prefill_tok_s': 0.0, 'decode_tok_s': 6}


class BenchmarkTests(unittest.TestCase):
    def test_schedule_is_seeded_and_complete(self):
        with patch.object(bench, 'measure', side_effect=lambda _, e, c, block, **kw: block):
            first = bench.benchmark(FixtureAPI(), cohort(), (1, 2, 4))
            second = bench.benchmark(FixtureAPI(), cohort(), (4, 2, 1))
        self.assertEqual(first, second)
        self.assertEqual(len(first['results']), 48)
        self.assertEqual({row['concurrency'] for row in first['results']}, {1, 2, 4})
        evidence = first.pop('evidence_digest')
        self.assertEqual(evidence, bench.digest(first))

    def test_prompt_seeds_match_across_caps_and_identify_the_cohort_policy(self):
        with patch.object(bench, 'measure', side_effect=lambda _, e, c, block, **kw: block):
            report = bench.benchmark(FixtureAPI(), cohort(), (1, 2, 4))
            baseline = bench.benchmark(FixtureAPI(), cohort(), (1,))

        def seeds(rows):
            return {(row['repetition'], row['context'], row['temperature'], row['workload']): row['seed']
                    for row in rows}

        expected = seeds(baseline['results'])
        self.assertEqual(len(set(expected.values())), len(expected))
        for cap in (1, 2, 4):
            self.assertEqual(seeds(row for row in report['results'] if row['concurrency'] == cap), expected)
        parameters = report['cohort']
        self.assertEqual(report['cohort_digest'], bench.digest(parameters))
        self.assertNotEqual(report['cohort_digest'], bench.digest(
            {key: value for key, value in parameters.items() if key != 'prompt_seed_policy'}))

    def test_fake_clock_and_missing_values_are_preserved(self):
        api = FixtureAPI()
        block = {'concurrency': 2, 'seed': 42, 'context': 512, 'workload': 'mixed'}
        ticks = iter((10, 14))
        report = bench.measure(api, 'llama.cpp', cohort(), block, clock=lambda: next(ticks))
        self.assertEqual(report['completed'], 2)
        self.assertEqual(sorted(call['context'] for call in api.calls), [128, 512])
        self.assertEqual(report['stats']['elapsed_s'], 4)
        self.assertEqual(report['stats']['total_decode_tok_s'], 6)
        self.assertEqual(report['stats']['prefill_tok_s']['p95'], 0.0)
        self.assertIsNone(report['stats']['vram_peak_bytes'])

    def test_startup_budget_is_separate_from_the_request_budget(self):
        fixture = FixtureAPI()
        paired = cohort(contexts=[256], temperatures=['cold'], workloads=['uniform'],
                        repetitions=1, startup_s=220, duration_s=1)
        with patch.object(fixture, 'reset', wraps=fixture.reset) as reset, \
                patch.object(fixture, 'request', wraps=fixture.request) as request:
            report = bench.benchmark(fixture, paired, (1, 2))
        self.assertEqual([call.args[1] for call in reset.call_args_list], [220, 220])
        self.assertEqual([call.args[1] for call in request.call_args_list], [1, 1, 1])
        self.assertEqual(report['cohort']['startup_s'], 220)
        with self.assertRaisesRegex(ValueError, 'cohort bounds'):
            cohort(startup_s=301)

    def test_request_error_invalidates_evidence(self):
        api = FixtureAPI()
        with patch.object(api, 'request', side_effect=TimeoutError):
            report = bench.measure(api, 'llama.cpp', cohort(),
                                   {'concurrency': 1, 'seed': 1, 'context': 1, 'workload': 'uniform'})
        self.assertEqual(report['parallel']['state'], 'unknown')
        self.assertEqual(report['completed'], 0)

    def test_only_a_numeric_loopback_origin_is_accepted(self):
        for target in ('https://127.0.0.1:1', 'http://192.0.2.1:1', 'http://localhost:1',
                       'http://127.0.0.1:1/production', 'http://127.0.0.1:1/?x=1'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                bench.Fixture(target)

    def test_cli_writes_new_artifact_after_fixture_handshake(self):
        served = FixtureAPI()
        paths = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                paths.append(self.path)
                if self.path.endswith('/describe'):
                    self.send(served.describe())
                else:
                    self.send(served.observe(1))

            def do_POST(self):
                paths.append(self.path)
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path.endswith('/reset'):
                    served.reset(payload, 1)
                    self.send({})
                else:
                    self.send(served.request(payload, 1))

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, tempfile.TemporaryDirectory() as directory:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(directory)
                config = root / 'cohort.json'
                config.write_text(json.dumps({'seed': 1, 'repetitions': 1, 'contexts': [256],
                                              'temperatures': ['warm'], 'workloads': ['uniform']}))
                out = root / 'result.json'
                with patch.object(sys, 'argv', [str(SCRIPT), '--endpoint', f'http://127.0.0.1:{server.server_port}',
                                                '--concurrency', '1', '--config', str(config), '--out', str(out)]):
                    bench.main()
                self.assertEqual(json.loads(out.read_text())['schema_version'], 1)
                self.assertEqual(paths[0], '/serving-fixture/v1/describe')
            finally:
                server.shutdown()
                thread.join()
