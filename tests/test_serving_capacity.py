"""Admission guards and scheduler with fake time and deterministic local workloads."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import unittest

import yaml

from agentiac.serving.capacity import Capacity, Request, Reservation
from agentiac.serving.policy import Policy


def config():
    return {
        'version': 1,
        'pools': {'gpu': {'slots': 3, 'kv': 12, 'prefill': 8}},
        'endpoints': {
            'one': {'pool': 'gpu', 'slots': 2, 'kv': 10, 'prefill': 8},
            'two': {'pool': 'gpu', 'slots': 2, 'kv': 10, 'prefill': 8},
        },
        'profiles': {'model': {'endpoint': 'one', 'context': 10},
                     'small': {'endpoint': 'two', 'context': 8}},
        'aliases': {'daily': 'model', 'suite': 'model', 'other': 'small'},
        'limits': {'principal_slots': 2, 'run_slots': 1, 'session_slots': 1, 'queue_bytes': 100,
                   'queue_items': 10, 'quantum': 2, 'max_skips': 2},
    }


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.cap = Capacity(Policy.parse(config()), clock=lambda: self.now)
        self.generations = {'one': 'generation-1', 'two': 'generation-2'}

    def request(self, name, **kwargs):
        return replace(Request(name, 'daily', name, name, name, 10, 20, 4, 3), **kwargs)

    def submit(self, name, **kwargs):
        self.assertEqual(self.cap.submit(self.request(name, **kwargs)).state, 'queued')

    def reserve(self, expected):
        result = self.cap.reserve(self.generations)
        self.assertIsInstance(result, Reservation)
        self.assertEqual(result.request_id, expected)
        return result

    def test_example_and_policy_validation(self):
        example = Path(__file__).resolve().parents[1] / 'examples/site/infra/serving.yml'
        policy = Policy.parse(yaml.safe_load(example.read_text()))
        self.assertEqual(policy.endpoints['example-endpoint'].slots, 1)
        bad = config()
        bad['endpoints']['one']['slots'] = 4
        with self.assertRaises(ValueError):
            Policy.parse(bad)
        bad = config()
        bad['profiles']['model']['context'] = 11
        with self.assertRaises(ValueError):
            Policy.parse(bad)

    def test_cross_alias_slot_limits_share_physical_endpoint(self):
        self.submit('a')
        self.submit('b', alias='suite')
        self.reserve('a')
        self.reserve('b')
        self.submit('c', alias='suite', prefill=1, kv=1)
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        self.cap.finalize('a', 'generation-1')
        self.reserve('c')

    def test_pool_prefill_and_kv_guards_are_released_separately(self):
        self.submit('a', prefill=6, kv=8)
        self.reserve('a')
        self.submit('b', alias='other', prefill=3, kv=4)
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        self.cap.first_token('a', 'generation-1')
        self.cap.first_token('a', 'generation-1')
        self.reserve('b')
        self.submit('c', alias='other', prefill=1, kv=1)
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        self.cap.finalize('b', 'generation-2')
        self.reserve('c')

    def test_pool_slots_are_shared_across_different_endpoints(self):
        for name, alias in (('a', 'daily'), ('b', 'daily'), ('c', 'other')):
            self.submit(name, alias=alias, kv=1, prefill=1)
            self.reserve(name)
        self.submit('d', alias='other', kv=1, prefill=1)
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        self.cap.finalize('a', 'generation-1')
        self.reserve('d')

    def test_different_queue_costs_do_not_starve_the_long_principal(self):
        self.submit('long', principal='batch', prefill=8, kv=9)
        for index in range(4):
            name = f'short-{index}'
            self.submit(name, principal='interactive', prefill=1, kv=1)
            result = self.cap.reserve(self.generations)
            self.assertIsInstance(result, Reservation)
            if result.request_id == 'long':
                return
            self.assertEqual(result.request_id, name)
            self.cap.finalize(name, 'generation-1')
        self.fail('long request never received its DRR allocation')

    def test_bounded_fair_bypass_reserves_long_head_after_two_skips(self):
        self.submit('held', prefill=1, kv=2)
        self.reserve('held')
        self.submit('long', kv=10, prefill=8)
        for name in ('short1', 'short2'):
            self.submit(name, kv=1, prefill=1)
            self.reserve(name)
            self.cap.finalize(name, 'generation-1')
        self.submit('short3', kv=1, prefill=1)
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        self.cap.finalize('held', 'generation-1')
        self.reserve('long')

    def test_fifo_and_principal_rotation(self):
        self.submit('a1', principal='a', prefill=1, kv=1)
        self.submit('a2', principal='a', prefill=1, kv=1)
        self.submit('b1', principal='b', prefill=1, kv=1)
        self.reserve('a1')
        self.reserve('b1')
        self.cap.finalize('a1', 'generation-1')
        self.reserve('a2')

    def test_run_session_and_principal_guards_hold_across_endpoints(self):
        self.submit('a', principal='p', run='r', session='s', prefill=1, kv=1)
        self.reserve('a')
        self.submit('run-blocked', alias='other', principal='p', run='r', prefill=1, kv=1)
        self.submit('session-blocked', alias='other', principal='p', session='s', prefill=1, kv=1)
        self.submit('b', alias='other', principal='p', prefill=1, kv=1)
        self.reserve('b')
        self.submit('principal-blocked', alias='other', principal='p', prefill=1, kv=1)
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')

    def test_missing_estimate_and_oversized_request_do_not_change_queue(self):
        self.assertEqual(self.cap.submit(self.request('unknown', prefill=None)).reason, 'missing-estimate')
        self.assertEqual(self.cap.submit(self.request('oversized', kv=11)).reason, 'request-exceeds-profile')
        self.assertEqual(self.cap.submit(self.request('large', body_bytes=101)).reason, 'request-exceeds-queue')
        self.submit('expires', body_bytes=100, deadline=11)
        decision = self.cap.submit(self.request('waits'))
        self.assertEqual((decision.reason, decision.retry_after), ('queue-full', 1.0))
        self.now = 11
        self.submit('waits')
        current = self.cap.snapshot()
        self.assertEqual(current['expired'], ('expires',))
        self.assertEqual(current['queue_bytes'], 10)

    def test_generation_quarantine_and_idempotent_release(self):
        self.submit('a')
        self.reserve('a')
        with self.assertRaises(ValueError):
            self.cap.finalize('a', 'wrong')
        quarantine = self.cap.quarantine('a', 'generation-1')
        self.assertEqual(self.cap.finalize('a', 'generation-1'), quarantine)
        self.assertEqual(self.cap.reconcile('a', 'generation-1', observed='unknown'), quarantine)
        self.submit('b')
        self.generations['one'] = 'new-generation'
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        result = self.cap.reconcile('a', 'generation-1', observed='stopped')
        self.assertEqual(self.cap.finalize('a', 'generation-1'), result)
        self.assertEqual(self.cap.reconcile('a', 'generation-1', observed='stopped'), result)
        self.assertEqual(self.cap.snapshot()['usage'], {})
        self.reserve('b')

    def test_parallel_reserve_never_exceeds_limits(self):
        for index in range(6):
            self.submit(f'req-{index}', prefill=1, kv=1)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: self.cap.reserve(self.generations), range(6)))
        self.assertEqual(sum(isinstance(result, Reservation) for result in results), 2)
        self.assertEqual(self.cap.snapshot()['usage'][('endpoint', 'one', 'slots')], 2)

    def test_cold_load_is_endpoint_keyed_and_old_ticket_cannot_finish_a_new_attempt(self):
        first = self.cap.begin_cold_load('one', 'epoch', 'sha')
        self.assertIsNotNone(first)
        self.assertIsNone(self.cap.begin_cold_load('one', 'other', 'sha'))
        self.submit('queued')
        self.assertEqual(self.cap.reserve(self.generations).state, 'waiting')
        self.assertTrue(self.cap.finish_cold_load('one', first))
        second = self.cap.begin_cold_load('one', 'epoch', 'sha')
        self.assertNotEqual(first, second)
        self.assertFalse(self.cap.finish_cold_load('one', first))
        self.assertTrue(self.cap.finish_cold_load('one', second))
