"""Explicit artifact-only managed egress. No live provider is configured by default."""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import stat
from threading import Thread
import time

from agentiac import adapters, repo_policy
from .contracts import bounded_int, digest, hash_id, request_key, text_id
from .graph import path_id


MAX_ARTIFACT = 16384
UNITS_PER_MILLION = 1_000_000
MAX_RATE = 10**9
FORBIDDEN = frozenset(('secret', 'secrets', 'credentials', 'prompts', 'transcript', 'transcripts',
                       '.env', '.ssh', '.aws', '.codex', '.claude'))


@dataclass(frozen=True)
class Artifact:
    path: str
    sha256: str
    kind: str

    def __post_init__(self):
        path_id(self.path)
        if self.kind not in repo_policy.MANAGED_KINDS or any(
                part.casefold() in FORBIDDEN or part.casefold().endswith(('.env', '.pem', '.key', '.jsonl'))
                for part in Path(self.path).parts):
            raise ValueError('artifact is not eligible for managed egress')
        hash_id(self.sha256)


@dataclass(frozen=True)
class Price:
    provider: str
    model: str
    input_per_million: int
    output_per_million: int
    expires_at: int

    def __post_init__(self):
        text_id(self.provider)
        text_id(self.model)
        bounded_int(self.input_per_million, 1, MAX_RATE)
        bounded_int(self.output_per_million, 1, MAX_RATE)
        bounded_int(self.expires_at, 1, 2**53 - 1)

    @property
    def fingerprint(self):
        return digest(asdict(self))

    def cost(self, input_tokens, output_tokens):
        return ((input_tokens * self.input_per_million + output_tokens * self.output_per_million
                 + UNITS_PER_MILLION - 1) // UNITS_PER_MILLION)


@dataclass(frozen=True)
class ChargeIntent:
    charge_id: str
    run_id: str
    repo: str
    base_commit: str
    actor: str
    role: str
    provider: str
    model: str
    grant_id: str
    artifact: Artifact
    max_output_tokens: int
    deadline: int
    price_digest: str
    policy_rev: int = 1

    def __post_init__(self):
        for identifier in (self.charge_id, self.run_id):
            request_key(identifier)
        for identifier in (self.repo, self.actor, self.provider, self.model, self.grant_id):
            text_id(identifier)
        if self.role not in ('planner', 'reviewer') or not isinstance(self.artifact, Artifact):
            raise ValueError('only structured planner and reviewer artifacts are supported')
        if not isinstance(self.base_commit, str) or len(self.base_commit) not in (40, 64):
            raise ValueError('invalid approved Git commit')
        hash_id(self.base_commit, len(self.base_commit))
        hash_id(self.price_digest)
        bounded_int(self.max_output_tokens, 1, 4096)
        bounded_int(self.deadline, 1, 2**53 - 1)
        bounded_int(self.policy_rev, 1, 2**31 - 1)

    @property
    def approval_digest(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class Reply:
    result: dict
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class ChargeReceipt:
    charge_id: str
    state: str
    reserved_microunits: int
    charge_microunits: int | None
    response_digest: str | None


def _receipt(row):
    return ChargeReceipt(row['charge_id'], row['state'], row['reserve'], row['actual'], row['response_digest'])


def _structured(data):
    if not isinstance(data, dict) or set(data) != {'findings'} or not isinstance(data['findings'], list):
        raise ValueError('cloud payload requires a structured findings envelope')
    if len(data['findings']) > 32 or any(not isinstance(item, str) or len(item.encode()) > 2048
                                        for item in data['findings']):
        raise ValueError('cloud findings exceed envelope limits')
    return data


def _artifact(root, reference):
    """Open each component under the export root without following symlinks or hardlinks."""
    descriptor = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = Path(reference.path).parts
        for part in parts[:-1]:
            child = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        file = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
        with os.fdopen(file, 'rb') as source:
            meta = os.fstat(source.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > MAX_ARTIFACT:
                raise ValueError('cloud artifact must be a bounded regular file')
            data = source.read(MAX_ARTIFACT + 1)
    finally:
        os.close(descriptor)
    if len(data) > MAX_ARTIFACT or hashlib.sha256(data).hexdigest() != reference.sha256:
        raise ValueError('cloud artifact hash changed')
    return _structured(json.loads(data))


class Broker:
    def __init__(self, store, root, load_policy, load_price, provider=None, *, authorize_artifact, clock=time.time):
        self.store = store
        self.root = Path(root)
        self.load_policy = load_policy
        self.load_price = load_price
        self.provider = provider
        self.authorize_artifact = authorize_artifact
        self.clock = clock

    def _authorize(self, intent, now):
        policy = self.load_policy()
        grant = repo_policy.managed_grant(policy, repo=intent.repo, actor=intent.actor, provider=intent.provider,
             model=intent.model, grant_id=intent.grant_id, kind=intent.artifact.kind, base=intent.base_commit,
             consent=intent.approval_digest, now=now)
        price = self.load_price()
        if (grant['policy_rev'] != intent.policy_rev or not isinstance(price, Price) or
                (price.provider, price.model, price.fingerprint) != (intent.provider, intent.model, intent.price_digest)
                or min(intent.deadline, price.expires_at) <= now):
            raise ValueError('cloud approval or price is stale')
        return policy['limits'], grant, price

    def send(self, intent):
        if not isinstance(intent, ChargeIntent):
            raise ValueError('expected a typed charge intent')
        key = intent.approval_digest
        prior = self.store.cloud_charge(intent.charge_id, intent_digest=key)
        if prior is not None:
            return _receipt(prior)
        if not isinstance(self.provider, adapters.StructuredProvider):
            raise ValueError('structured cloud provider is disabled')
        limits, grant, price = self._authorize(intent, self.clock())
        if not self.authorize_artifact(intent):
            raise ValueError('artifact is not approved for this run')
        findings = _artifact(self.root, intent.artifact)
        body = {'model': intent.model, 'role': intent.role, 'max_output_tokens': intent.max_output_tokens,
                **findings}
        # The explicit adapter's framing budget is added to the conservative byte-based input bound.
        input_max = self.provider.input_ceiling(body)
        reserve = price.cost(input_max, intent.max_output_tokens)
        deadline = min(intent.deadline, price.expires_at, repo_policy.epoch(grant['expires_at']))
        row, dispatch = self.store.begin_cloud_charge(charge_id=intent.charge_id, intent_digest=key,
            run_id=intent.run_id, repo=intent.repo, actor=intent.actor, base=intent.base_commit,
            reserve=reserve, site_limit=limits['site_microunits'], run_limit=limits['run_microunits'],
            deadline=deadline, intent=asdict(intent))
        if not dispatch:
            return _receipt(row)
        try:
            # Recheck live authorization after the durable reservation and immediately before handing over bytes.
            current, fresh, _ = self._authorize(intent, self.clock())
            if (current != limits or repo_policy.fingerprint(fresh) != repo_policy.fingerprint(grant) or
                    not self.authorize_artifact(intent)):
                raise ValueError('authorization changed before dispatch')
            self.store.dispatch_cloud_charge(intent.charge_id, deadline=deadline)
        except (ValueError, OSError):
            return _receipt(self.store.deny_cloud_charge(intent.charge_id))
        try:
            remaining = min(30.0, deadline - self.clock())
            if remaining <= 0:
                raise TimeoutError
            reply = self._send_bounded(body, remaining)
            if not isinstance(reply, Reply):
                raise ValueError('provider returned no typed usage')
            bounded_int(reply.input_tokens, 1, input_max)
            bounded_int(reply.output_tokens, 0, intent.max_output_tokens)
            answer = _structured(reply.result)
            row = self.store.end_cloud_charge(intent.charge_id,
                actual=price.cost(reply.input_tokens, reply.output_tokens), response_digest=digest(answer))
        except (ValueError, OSError, TimeoutError):
            row = self.store.end_cloud_charge(intent.charge_id)
        return _receipt(row)

    def _send_bounded(self, body, remaining):
        results = Queue(maxsize=1)
        end = time.monotonic() + remaining

        def exchange():
            try:
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                results.put((True, self.provider.send(body, timeout=left)))
            except Exception:
                results.put((False, None))

        Thread(target=exchange, daemon=True).start()
        try:
            accepted, reply = results.get(timeout=remaining)
        except Empty:
            raise TimeoutError from None
        if not accepted:
            raise ValueError('provider exchange did not confirm usage')
        return reply
