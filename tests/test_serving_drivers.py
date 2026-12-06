"""Engine slot evidence never substitutes HTTP concurrency for decode progress."""
import unittest

from agentiac.serving.drivers import parallel_evidence, parse_observation


def observation(timestamp, *counters, generation='a' * 64, loads=1):
    return {'time_s': timestamp, 'generation': generation, 'loads': loads, 'ram_bytes': 1024,
            'slots': [{'id': index, 'id_task': index + 10, 'is_processing': True,
                       'next_token': {'n_decoded': tokens}} for index, tokens in enumerate(counters)]}


class DriverTests(unittest.TestCase):
    def prove(self, *samples, engine='llama.cpp'):
        return parallel_evidence(parse_observation(engine, sample) for sample in samples)

    def test_overlapping_sequence_progress_is_observed(self):
        result = self.prove(observation(1, 2, 3), observation(2, 4, 6))
        self.assertEqual(result['state'], 'observed')
        self.assertEqual(result['peak_active_sequences'], 2)
        self.assertEqual(result['decode_overlap_intervals'], [{'start_s': 1, 'end_s': 2, 'sequences': 2}])

    def test_two_open_streams_or_two_slots_are_insufficient(self):
        result = self.prove(observation(1, 2, 3), observation(2, 4, 3))
        self.assertEqual(result['state'], 'not-observed')
        self.assertEqual(result['peak_active_sequences'], 2)

    def test_slot_reuse_never_counts_as_continuous_progress(self):
        first, second = observation(1, 2, 3), observation(2, 4, 6)
        second['slots'][1]['id_task'] = 20
        self.assertEqual(self.prove(first, second)['state'], 'not-observed')

    def test_reload_or_regression_invalidates_the_block(self):
        first = observation(1, 2, 3)
        for last in (observation(2, 4, 6, generation='b' * 64), observation(2, 4, 6, loads=2),
                     observation(2, 1, 6), observation(1, 4, 6)):
            self.assertEqual(self.prove(first, last)['state'], 'unknown')

    def test_other_engine_aggregates_do_not_prove_parallelism(self):
        for engine in ('vllm', 'ollama', 'strata'):
            with self.subTest(engine=engine):
                result = self.prove(observation(1, 2, 3), observation(2, 4, 6), engine=engine)
                self.assertEqual(result['state'], 'unknown')
                self.assertIsNone(result['peak_active_sequences'])

    def test_infernix_parallel_evidence_requires_multi_row_decode_batches(self):
        def sample(time_s, running, rounds, row_rounds):
            return {**observation(time_s), 'metrics': {
                'max_concurrency': 2, 'requests_running': running,
                'decode_rounds_total': rounds, 'decode_row_rounds_total': row_rounds}}

        before = sample(1, 2, 10, 10)
        serial = sample(2, 2, 13, 13)
        self.assertEqual(self.prove(before, serial, engine='infernix')['state'], 'not-observed')
        concurrent = sample(3, 1, 15, 17)
        result = self.prove(before, serial, concurrent, engine='infernix')
        self.assertEqual(result['state'], 'observed')
        self.assertEqual(result['peak_active_sequences'], 2)
        self.assertEqual(result['decode_overlap_intervals'], [{'start_s': 2, 'end_s': 3, 'sequences': 2}])

        restarted = {**concurrent, 'generation': 'b'*64}
        rollback = sample(4, 2, 11, 14)
        invalid_delta = sample(4, 2, 16, 21)
        for last in (restarted, rollback, invalid_delta):
            self.assertEqual(self.prove(before, serial, last, engine='infernix')['state'], 'unknown')

    def test_infernix_interval_rules(self):
        def sample(time_s, rounds, row_rounds, running=0, cap=4):
            return {**observation(time_s), 'metrics': {
                'max_concurrency': cap, 'requests_running': running,
                'decode_rounds_total': rounds, 'decode_row_rounds_total': row_rounds}}

        # A batch between two polls proves its size even when the running gauge read zero both times.
        missed = self.prove(sample(1, 10, 10), sample(2, 12, 14), engine='infernix')
        self.assertEqual(missed['state'], 'observed')
        self.assertEqual(missed['decode_overlap_intervals'][0]['sequences'], 2)
        self.assertEqual(missed['peak_active_sequences'], 2)
        # Two rounds and five rows: one of the two rounds held at least three rows.
        self.assertEqual(self.prove(sample(1, 0, 0), sample(2, 2, 5), engine='infernix')
                         ['decode_overlap_intervals'][0]['sequences'], 3)
        # Batches before the first sample are not evidence, and an idle interval is not a failure.
        self.assertEqual(self.prove(sample(1, 10, 15), sample(2, 13, 18), sample(3, 13, 18),
                                    engine='infernix')['state'], 'not-observed')
        # A larger server cap is accepted.
        self.assertEqual(self.prove(sample(1, 0, 0, cap=16), sample(2, 2, 20, cap=16),
                                    engine='infernix')['decode_overlap_intervals'][0]['sequences'], 10)
        for later in (sample(2, 12, 15, cap=2), sample(1, 12, 15), sample(0.5, 12, 15),
                      sample(2, 9, 9), sample(2, 11, 16)):
            with self.subTest(later=later):
                result = self.prove(sample(1, 10, 10), later, engine='infernix')
                self.assertEqual(result['state'], 'unknown')
                self.assertEqual(result['decode_overlap_intervals'], [])
        # Each snapshot is possible, but rows grew more slowly than rounds.
        self.assertEqual(self.prove(sample(1, 10, 20), sample(2, 14, 22), engine='infernix')['state'], 'unknown')
        # An invalid interval after a valid one discards the block.
        result = self.prove(sample(1, 10, 10), sample(2, 12, 15), sample(3, 11, 15), engine='infernix')
        self.assertEqual((result['state'], result['decode_overlap_intervals']), ('unknown', []))
        mixed = [parse_observation('infernix', sample(1, 10, 10)), parse_observation('vllm', observation(2))]
        self.assertEqual(parallel_evidence(mixed)['reason'], 'incomplete Infernix observations')

    def test_infernix_rejects_an_impossible_batch_counter(self):
        sample = {**observation(1), 'metrics': {
            'max_concurrency': 2, 'requests_running': 2,
            'decode_rounds_total': 3, 'decode_row_rounds_total': 7}}
        with self.assertRaisesRegex(ValueError, 'invalid Infernix'):
            parse_observation('infernix', sample)

    def test_pinned_server_wraps_the_decode_counter_in_a_single_item_list(self):
        last = observation(2, 4, 6)
        for slot in last['slots']:
            slot['next_token'] = [slot['next_token']]
        self.assertEqual(self.prove(observation(1, 2, 3), last)['state'], 'observed')
        last['slots'][0]['next_token'].append({'n_decoded': 5})
        with self.assertRaises(ValueError):
            parse_observation('llama.cpp', last)

    def test_duplicate_tasks_are_rejected(self):
        sample = observation(1, 2, 3)
        sample['slots'][1]['id_task'] = sample['slots'][0]['id_task']
        with self.assertRaises(ValueError):
            parse_observation('llama.cpp', sample)
