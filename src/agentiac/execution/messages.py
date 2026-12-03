"""Metadata-only message and evidence envelopes."""
from dataclasses import dataclass
import hashlib

from .contracts import bounded_int, hash_id, request_key, text_id
from .graph import covered, path_id


MESSAGE_KINDS = frozenset(('question', 'answer', 'proposal', 'objection', 'evidence', 'review', 'handoff'))


PAIR_KINDS = frozenset(('question', 'answer', 'proposal', 'objection', 'review'))


def pair_peer(task):
    source, _, key = task.partition('-')
    if not key or source not in ('driver', 'navigator'):
        raise ValueError('Pair message requires a driver or navigator task')
    return ('navigator-' if source == 'driver' else 'driver-') + key


@dataclass(frozen=True)
class Message:
    message_id: str
    run_id: str
    graph_rev: int
    from_task: str
    from_attempt: int
    to_task: str
    kind: str
    artifact_ref: str
    reply_to: str | None = None
    summary_code: str | None = None
    v: int = 1

    def __post_init__(self):
        for key in (self.message_id, self.run_id):
            request_key(key)
        if self.kind not in MESSAGE_KINDS or type(self.v) is not int or self.v != 1:
            raise ValueError('invalid message kind or version')
        bounded_int(self.graph_rev, 1, 2**31 - 1)
        bounded_int(self.from_attempt, 1, 2**31 - 1)
        for identifier in (self.from_task, self.to_task, self.summary_code):
            if identifier is not None:
                text_id(identifier)
        if self.reply_to is not None:
            request_key(self.reply_to)
        hash_id(self.artifact_ref)


@dataclass(frozen=True)
class Evidence:
    claim_id: str
    kind: str
    repo_id: str
    base_commit: str
    path: str
    line_from: int | None
    line_to: int | None
    artifact_sha256: str
    verifier: str
    result: str

    def __post_init__(self):
        for identifier in (self.claim_id, self.repo_id, self.verifier):
            text_id(identifier)
        if self.kind != 'source' or self.result not in ('supports', 'refutes', 'inconclusive'):
            raise ValueError('unsupported evidence kind or outcome')
        if not isinstance(self.base_commit, str) or len(self.base_commit) not in (40, 64):
            raise ValueError('invalid evidence commit')
        hash_id(self.base_commit, len(self.base_commit))
        hash_id(self.artifact_sha256)
        path_id(self.path)
        if self.line_from is not None or self.line_to is not None:
            bounded_int(self.line_from, 1, 2**31 - 1)
            bounded_int(self.line_to, self.line_from, 2**31 - 1)


@dataclass(frozen=True)
class VerifiedEvidence:
    evidence: Evidence
    size: int


def verify_evidence(evidence, spec, scope, read_blob):
    """Bind a typed report to bytes from the allowed file at the pinned commit."""
    if (evidence.repo_id != spec.repo_id or evidence.base_commit != spec.base_commit or
            not covered(evidence.path, scope)):
        raise ValueError('evidence is outside the approved Git snapshot or scope')
    data = read_blob(evidence.path)
    if not isinstance(data, bytes) or len(data) > 8 * 1024 * 1024:
        raise ValueError('evidence blob is unavailable or exceeds limits')
    if hashlib.sha256(data).hexdigest() != evidence.artifact_sha256:
        raise ValueError('evidence blob hash does not match')
    if evidence.line_to is not None and (b'\0' in data or evidence.line_to > len(data.splitlines())):
        raise ValueError('evidence line range is outside the blob')
    return VerifiedEvidence(evidence, len(data))
