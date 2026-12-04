"""In-memory, serialized reservation accounting, independent of transport."""
from collections import Counter
from dataclasses import dataclass, replace
import math
from threading import RLock
import time

from .policy import identifier


@dataclass(frozen=True)
class Request:
    request_id: str
    alias: str
    principal: str
    run: str
    session: str
    body_bytes: int
    deadline: float
    kv: int | None
    prefill: int | None


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str | None = None
    retry_after: float | None = None


@dataclass(frozen=True)
class Reservation:
    request_id: str
    endpoint: str
    generation: str
    state: str = 'active'
    prefilling: bool = True


@dataclass(frozen=True)
class _Queued:
    request: Request
    endpoint: str
    pool: str
    skips: int = 0

    def charges(self, prefilling=True):
        r = self.request
        return Counter({('principal', r.principal): 1, ('run', r.principal, r.run): 1,
                        ('session', r.principal, r.session): 1,
                        ('endpoint', self.endpoint, 'slots'): 1, ('pool', self.pool, 'slots'): 1,
                        ('endpoint', self.endpoint, 'kv'): r.kv, ('pool', self.pool, 'kv'): r.kv,
                        ('endpoint', self.endpoint, 'prefill'): r.prefill if prefilling else 0,
                        ('pool', self.pool, 'prefill'): r.prefill if prefilling else 0})


class Capacity:
    def __init__(self, policy, *, clock=time.monotonic, max_history=4096):
        self.policy = policy
        self.clock = clock
        self._max_history = max_history
        self._lock = RLock()
        self._queues = {}
        self._deficits = {}
        self._queued = {}
        self._bytes = 0
        self._history = {}
        self._active = set()
        self._expired = {}
        self._usage = Counter()
        self._cold = {}
        self._cold_sequence = 0

    def _limit(self, key):
        if key[0] in ('endpoint', 'pool'):
            block = self.policy.endpoints if key[0] == 'endpoint' else self.policy.pools
            return getattr(block[key[1]], key[2])
        return getattr(self.policy, key[0] + '_slots')

    def _remove(self, item):
        request = item.request
        queue = self._queues[request.principal]
        queue.remove(request.request_id)
        del self._queued[request.request_id]
        self._bytes -= request.body_bytes
        if not queue:
            del self._queues[request.principal]
            self._deficits.pop(request.principal, None)

    def _prune_history(self):
        if len(self._history) > self._max_history:
            for key in list(self._history):
                if len(self._history) <= self._max_history:
                    break
                if self._history[key][1].state not in ('active', 'uncertain'):
                    del self._history[key]
        while len(self._expired) > self._max_history:
            self._expired.pop(next(iter(self._expired)))

    def _expire(self):
        now = self.clock()
        for item in tuple(self._queued.values()):
            if item.request.deadline <= now:
                self._remove(item)
                self._expired[item.request.request_id] = None
        self._prune_history()

    def submit(self, request):
        """Validate estimates and enqueue without consuming serving capacity."""
        with self._lock:
            self._expire()
            for name in ('request_id', 'alias', 'principal', 'run', 'session'):
                identifier(getattr(request, name))
            if request.request_id in self._queued or request.request_id in self._history or request.request_id in self._expired:
                return Decision('rejected', 'duplicate-id')
            if (type(request.deadline) not in (int, float) or not math.isfinite(request.deadline)
                    or request.deadline <= self.clock()):
                return Decision('rejected', 'deadline')
            profile_name = self.policy.aliases.get(request.alias)
            if profile_name is None:
                return Decision('rejected', 'unknown-alias')
            profile = self.policy.profiles[profile_name]
            endpoint = self.policy.endpoints[profile.endpoint]
            if request.kv is None or request.prefill is None:
                return Decision('rejected', 'missing-estimate')
            if (type(request.kv) is not int or type(request.prefill) is not int
                    or not 0 < request.prefill <= request.kv <= profile.context
                    or request.prefill > endpoint.prefill):
                return Decision('rejected', 'request-exceeds-profile')
            if type(request.body_bytes) is not int or not 0 < request.body_bytes <= self.policy.queue_bytes:
                return Decision('rejected', 'request-exceeds-queue')
            if (len(self._queued) >= self.policy.queue_items
                    or self._bytes + request.body_bytes > self.policy.queue_bytes):
                return Decision('rejected', 'queue-full', 1.0)
            item = _Queued(request, profile.endpoint, endpoint.pool)
            self._queued[request.request_id] = item
            self._queues.setdefault(request.principal, []).append(request.request_id)
            self._bytes += request.body_bytes
            return Decision('queued')

    def reserve(self, generations):
        """Run a DRR scheduling pass using the caller's current endpoint generations.

        Each principal owns a FIFO. A blocked head may be bypassed up to max_skips
        times within its FIFO. A head at the skip bound fences overlapping capacity.
        """
        with self._lock:
            self._expire()
            if not self._queued:
                return Decision('waiting', 'empty')
            generations = dict(generations)
            for endpoint, generation in generations.items():
                if endpoint not in self.policy.endpoints:
                    raise ValueError('unknown endpoint generation')
                identifier(generation)
            live = {self._history[key][1].endpoint: self._history[key][1].generation for key in self._active}
            principals = tuple(self._queues)
            fence = next((item for item in self._queued.values() if item.skips >= self.policy.max_skips and item.endpoint not in self._cold
                          and generations.get(item.endpoint)), None)
            fenced_keys = set(fence.charges()) if fence else set()
            # Advance through empty deficit rounds without busy looping as requests can be very large.
            eligible = [(p, self._queued[key]) for p in principals for key in self._queues[p]
                        if generations.get(self._queued[key].endpoint) and self._queued[key].endpoint not in self._cold]
            feasible = [(p, item) for p, item in eligible
                        if (item == fence or not fenced_keys.intersection(item.charges()))
                        and live.get(item.endpoint, generations[item.endpoint]) == generations[item.endpoint]
                        and all(self._usage[key] + units <= self._limit(key)
                                for key, units in item.charges().items())]
            if not feasible:
                return Decision('waiting', 'generation-or-capacity', 1.0)
            quantum = self.policy.quantum
            rounds = min(max(1, (item.request.prefill - self._deficits.get(p, 0) + quantum - 1) // quantum)
                         for p, item in feasible)
            feasible_ids = {item.request.request_id for _, item in feasible}
            for principal in principals:
                queue = self._queues.pop(principal)
                self._queues[principal] = queue
                max_cost = max(self._queued[key].request.prefill for key in queue)
                credit = min(max_cost, self._deficits.get(principal, 0) + rounds * quantum)
                self._deficits[principal] = credit
                bypassed = []
                for key in queue:
                    item = self._queued[key]
                    if key in feasible_ids and item.request.prefill <= credit:
                        charges = item.charges()
                        for older in self._queued.values():
                            if older == item:
                                break
                            if (older in bypassed or (generations.get(older.endpoint)
                                    and set(charges).intersection(older.charges()))):
                                self._queued[older.request.request_id] = replace(
                                    older, skips=min(self.policy.max_skips, older.skips + 1))
                        self._deficits[principal] -= item.request.prefill
                        self._remove(item)
                        reservation = Reservation(key, item.endpoint, generations[item.endpoint])
                        self._usage.update(item.charges())
                        self._history[key] = item, reservation
                        self._active.add(key)
                        return reservation
                    bypassed.append(item)
                    if item.skips >= self.policy.max_skips:
                        break
            return Decision('waiting', 'fifo-fence', 1.0)

    def try_reserve(self, request, generations):
        """Atomically validate and reserve capacity without leaving a queued entry on refusal."""
        with self._lock:
            self._expire()
            for name in ('request_id', 'alias', 'principal', 'run', 'session'):
                identifier(getattr(request, name))
            if request.request_id in self._queued or request.request_id in self._history or request.request_id in self._expired:
                return Decision('rejected', 'duplicate-id')
            if (type(request.deadline) not in (int, float) or not math.isfinite(request.deadline)
                    or request.deadline <= self.clock()):
                return Decision('rejected', 'deadline')
            profile_name = self.policy.aliases.get(request.alias)
            if profile_name is None:
                return Decision('rejected', 'unknown-alias')
            profile = self.policy.profiles[profile_name]
            endpoint = self.policy.endpoints[profile.endpoint]
            if request.kv is None or request.prefill is None:
                return Decision('rejected', 'missing-estimate')
            if (type(request.kv) is not int or type(request.prefill) is not int
                    or not 0 < request.prefill <= request.kv <= profile.context
                    or request.prefill > endpoint.prefill):
                return Decision('rejected', 'request-exceeds-profile')
            if type(request.body_bytes) is not int or not 0 < request.body_bytes <= self.policy.queue_bytes:
                return Decision('rejected', 'request-exceeds-queue')
            generations = dict(generations)
            for ep, gen in generations.items():
                if ep not in self.policy.endpoints:
                    raise ValueError('unknown endpoint generation')
                identifier(gen)
            gen = generations.get(profile.endpoint)
            if not gen or profile.endpoint in self._cold:
                return Decision('waiting', 'generation-or-capacity', 1.0)
            live = {self._history[key][1].endpoint: self._history[key][1].generation for key in self._active}
            if live.get(profile.endpoint, gen) != gen:
                return Decision('waiting', 'generation-or-capacity', 1.0)
            item = _Queued(request, profile.endpoint, endpoint.pool)
            charges = item.charges()
            if not all(self._usage[key] + units <= self._limit(key) for key, units in charges.items()):
                return Decision('waiting', 'generation-or-capacity', 1.0)
            reservation = Reservation(request.request_id, item.endpoint, gen)
            self._usage.update(charges)
            self._history[request.request_id] = item, reservation
            self._active.add(request.request_id)
            return reservation

    def _owned(self, request_id, generation):
        item, reservation = self._history[request_id]
        if reservation.generation != generation:
            raise ValueError('reservation generation differs')
        return item, reservation

    def first_token(self, request_id, generation):
        with self._lock:
            item, reservation = self._owned(request_id, generation)
            if reservation.state == 'active' and reservation.prefilling:
                prefill = Counter({key: val for key, val in item.charges().items() if key[-1] == 'prefill'
                                   and key[0] in ('pool', 'endpoint')})
                self._usage.subtract(prefill)
                reservation = replace(reservation, prefilling=False)
                self._history[request_id] = item, reservation
            return reservation

    def quarantine(self, request_id, generation):
        with self._lock:
            item, reservation = self._owned(request_id, generation)
            if reservation.state == 'active':
                reservation = replace(reservation, state='uncertain')
                self._history[request_id] = item, reservation
            return reservation

    def _finish(self, item, reservation, state):
        self._usage.subtract(item.charges(reservation.prefilling))
        self._active.remove(reservation.request_id)
        result = replace(reservation, state=state, prefilling=False)
        self._history[reservation.request_id] = item, result
        self._prune_history()
        return result

    def finalize(self, request_id, generation):
        """Record a known terminal result. Unknown outcomes use quarantine."""
        with self._lock:
            item, reservation = self._owned(request_id, generation)
            if reservation.state == 'active':
                return self._finish(item, reservation, 'complete')
            return reservation

    def reconcile(self, request_id, generation, *, observed):
        """Release a quarantined request only with an explicit terminal observation."""
        with self._lock:
            item, reservation = self._owned(request_id, generation)
            if reservation.state == 'uncertain' and observed in ('complete', 'stopped'):
                return self._finish(item, reservation, observed)
            return reservation

    def begin_cold_load(self, endpoint, deploy_epoch, config_digest):
        """Claim the single cold-load slot for an endpoint, independently of its serving reservations."""
        with self._lock:
            identifier(deploy_epoch)
            identifier(config_digest)
            if endpoint not in self.policy.endpoints:
                raise ValueError('unknown endpoint')
            if endpoint in self._cold or self._usage[('endpoint', endpoint, 'slots')]:
                return None
            self._cold_sequence += 1
            ticket = (deploy_epoch, config_digest, self._cold_sequence)
            self._cold[endpoint] = ticket
            return ticket

    def finish_cold_load(self, endpoint, ticket):
        with self._lock:
            if endpoint not in self._cold or self._cold[endpoint] != ticket:
                return False
            del self._cold[endpoint]
            return True

    def snapshot(self):
        with self._lock:
            self._expire()
            return {'queued': tuple(self._queued), 'queue_bytes': self._bytes,
                    'expired': tuple(sorted(self._expired)),
                    'usage': {key: value for key, value in self._usage.items() if value},
                    'reservations': {key: row for key, (_, row) in self._history.items()},
                    'cold_loads': dict(self._cold)}


@dataclass(frozen=True)
class CalibrationPermit:
    """A ledger receipt authorizing only a dedicated benchmark endpoint."""
    digest: str
    endpoint: str
    profile_digest: str
    credential_digest: str
    issued_at: float
    expires_at: float
    max_concurrency: int
    memory_floor_bytes: int

    @classmethod
    def parse(cls, receipt):
        from agentiac.operations.plan import CalibrationPlan

        if not isinstance(receipt, dict) or receipt.get('state') != 'verified':
            raise ValueError('calibration requires a verified ledger receipt')
        plan = CalibrationPlan.parse(receipt.get('plan'))
        approval = receipt.get('approval') or {}
        permit = receipt.get('permit') or {}
        issued = permit.get('issued_at')
        expires = permit.get('expires_at')
        approved_until = approval.get('expires_at')
        if (not approval.get('actor') or receipt.get('digest') != plan.digest
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in (issued, expires, approved_until))
                or not issued < expires <= min(issued + plan.ttl_s, approved_until)):
            raise ValueError('calibration receipt does not match its approval')
        return cls(plan.digest, plan.endpoint, plan.profile_digest, plan.credential_digest, issued, expires,
                   plan.max_concurrency, plan.memory_floor_bytes)

    def allowed(self, credential, *, endpoint, profile_digest, concurrency, available_bytes, now):
        import hashlib
        import hmac

        return (isinstance(credential, str) and len(credential) >= 32
                and hmac.compare_digest(hashlib.sha256(credential.encode()).hexdigest(), self.credential_digest)
                and endpoint == self.endpoint and profile_digest == self.profile_digest
                and type(concurrency) is int and 1 <= concurrency <= self.max_concurrency
                and type(available_bytes) is int and available_bytes >= self.memory_floor_bytes
                and self.issued_at <= now < self.expires_at)
