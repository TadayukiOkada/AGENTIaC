"""Normalize read-only engine observations and assess concurrent decode progress."""
from dataclasses import dataclass
import math
import re


def natural(value):
    if type(value) is not int or value < 0:
        raise ValueError('expected a nonnegative engine counter')
    return value


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('expected a finite nonnegative timestamp or metric')
    return value


def sha256(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{64}', value):
        raise ValueError('expected a SHA-256 digest')
    return value


@dataclass(frozen=True)
class Observation:
    time_s: float
    generation: str
    loads: int
    active: tuple[tuple[tuple[int, int], int], ...] | None
    ram_bytes: int | None
    vram_bytes: int | None
    infernix: tuple[int, int, int, int] | None = None


def parse_observation(engine, payload):
    """Read llama.cpp sequence counters or Infernix decode batch counters."""
    timestamp = finite(payload['time_s'])
    generation = sha256(payload['generation'])
    loads = natural(payload['loads'])
    ram = payload.get('ram_bytes')
    vram = payload.get('vram_bytes')
    if ram is not None:
        natural(ram)
    if vram is not None:
        natural(vram)
    if engine == 'infernix':
        engine_metrics = payload['metrics']
        cap, running, rounds, row_rounds = (
            natural(engine_metrics[key]) for key in
            ('max_concurrency', 'requests_running', 'decode_rounds_total', 'decode_row_rounds_total'))
        if cap < 1 or running > cap or not rounds <= row_rounds <= cap * rounds:
            raise ValueError('invalid Infernix decode batch counters')
        return Observation(timestamp, generation, loads, None, ram, vram, (cap, running, rounds, row_rounds))
    if engine != 'llama.cpp':
        # Engine-wide gauge totals or HTTP streams cannot identify concurrent sequences.
        return Observation(timestamp, generation, loads, None, ram, vram)
    active = {}
    slots = set()
    if not isinstance(payload['slots'], list):
        raise ValueError('expected a llama.cpp slot list')
    for row in payload['slots']:
        slot = natural(row['id'])
        if slot in slots or type(row['is_processing']) is not bool:
            raise ValueError('invalid or duplicate llama.cpp slot')
        slots.add(slot)
        if row['is_processing']:
            task = natural(row['id_task'])
            token = row['next_token']
            if isinstance(token, list) and len(token) == 1:
                token = token[0]
            if not isinstance(token, dict):
                raise ValueError('ambiguous llama.cpp sequence decode counters')
            active[slot, task] = natural(token['n_decoded'])
    if len({task for _, task in active}) != len(active):
        raise ValueError('a llama.cpp task appeared in multiple slots')
    return Observation(timestamp, generation, loads, tuple(sorted(active.items())), ram, vram)


def parallel_evidence(observations):
    """Use intervals with positive decode progress on distinct continuously sampled sequences."""
    rows = tuple(observations)
    peak = None
    intervals = []
    reasons = []
    if len(rows) < 2:
        reasons.append('insufficient observation samples')
    elif len({row.generation for row in rows}) != 1 or len({row.loads for row in rows}) != 1:
        reasons.append('loaded instance changed during observation')
    elif any(row.infernix is not None for row in rows):
        if any(row.infernix is None for row in rows):
            reasons.append('incomplete Infernix observations')
        else:
            peak = max(row.infernix[1] for row in rows)
            for before, after in zip(rows, rows[1:]):
                cap, _, rounds, row_rounds = before.infernix
                next_cap, _, next_rounds, next_row_rounds = after.infernix
                rounds_delta = next_rounds - rounds
                rows_delta = next_row_rounds - row_rounds
                if before.time_s >= after.time_s or cap != next_cap or not 0 <= rounds_delta <= rows_delta <= cap * rounds_delta:
                    reasons.append('invalid Infernix decode counter interval')
                    break
                if rows_delta > rounds_delta:
                    # At least one actual decode batch had this many rows.
                    sequences = (rows_delta + rounds_delta - 1) // rounds_delta
                    intervals.append({'start_s': before.time_s, 'end_s': after.time_s, 'sequences': sequences})
                    # A batch between two polls can be missed by the running gauge.
                    peak = max(peak, sequences)
    elif any(row.active is None for row in rows):
        reasons.append('engine sequence-level observations unavailable')
    else:
        peak = max(len(row.active) for row in rows)
        for before, after in zip(rows, rows[1:]):
            if before.time_s >= after.time_s:
                reasons.append('sample timestamps did not strictly increase')
                break
            old, new = dict(before.active), dict(after.active)
            shared = old.keys() & new.keys()
            if any(new[key] < old[key] for key in shared):
                reasons.append('engine sequence counter regressed')
                break
            decoded = sum(new[key] > old[key] for key in shared)
            if decoded > 1:
                intervals.append({'start_s': before.time_s, 'end_s': after.time_s, 'sequences': decoded})
    return {'state': 'unknown' if reasons else 'observed' if intervals else 'not-observed',
            'reason': reasons[0] if reasons else None, 'peak_active_sequences': peak,
            'decode_overlap_intervals': [] if reasons else intervals,
            'samples': len(rows), 'generations': sorted({row.generation for row in rows}),
            'load_counts': sorted({row.loads for row in rows})}
