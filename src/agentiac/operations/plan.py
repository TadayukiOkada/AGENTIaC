"""Immutable declarations and the executor for local operation fixtures."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

SCHEMA = 1
SCOPE = 'filesystem-fixture'
KIND = 'create-marker'
NAME = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', re.ASCII)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def marker_name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError('marker names must be 1–64 ASCII letters, digits, underscores or hyphens')
    return value


@dataclass(frozen=True)
class FixtureStep:
    marker: str

    def __post_init__(self):
        marker_name(self.marker)

    def document(self):
        return {'kind': KIND, 'marker': self.marker, 'baseline': 'absent'}


STEP_TYPES = {KIND: FixtureStep}


@dataclass(frozen=True)
class Plan:
    steps: tuple[FixtureStep, ...]

    def __post_init__(self):
        if (type(self.steps) is not tuple or not 1 <= len(self.steps) <= 32
                or any(type(step) is not FixtureStep for step in self.steps)
                or len({step.marker for step in self.steps}) != len(self.steps)):
            raise ValueError('a fixture plan requires 1–32 distinct markers')

    def document(self):
        return {'schema_version': SCHEMA, 'scope': SCOPE, 'steps': [step.document() for step in self.steps]}

    @property
    def digest(self):
        return hashlib.sha256(canonical(self.document()).encode('ascii')).hexdigest()

    @classmethod
    def parse(cls, document):
        try:
            plan = cls(tuple(STEP_TYPES[step['kind']](step['marker']) for step in document['steps']))
            if canonical(plan.document()) == canonical(document):
                return plan
        except (KeyError, TypeError, ValueError):
            pass
        raise ValueError('invalid or unsupported operation plan')


def private_dir(path):
    """Use only actual directories within the fixture state tree."""
    path.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f'expected a real directory at {path}')
    return path


class EffectNotStarted(Exception):
    """An error occurred before the marker was published."""


class FixtureExecutor:
    def __init__(self, folder):
        self.folder = Path(folder)

    def observe(self, step, token=None):
        path = self.folder / step.marker
        try:
            if not stat.S_ISDIR(self.folder.lstat().st_mode):
                return 'foreign'
            if token is None:
                path.lstat()
                return 'foreign'
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return 'absent'
        except OSError:
            return 'foreign'
        with os.fdopen(fd, 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return 'foreign'
            expected = self._content(token)
            return 'owned' if stream.read(len(expected) + 1) == expected else 'foreign'

    @staticmethod
    def _content(token):
        return f'agentiac fixture marker v1\n{token}\n'.encode('ascii')

    def effect(self, step, token):
        """Publish a complete marker atomically, with no replacement."""
        staging = None
        try:
            private_dir(self.folder)
            with tempfile.NamedTemporaryFile(dir=self.folder, prefix='.stage-', delete=False) as stream:
                staging = Path(stream.name)
                stream.write(self._content(token))
                stream.flush()
                os.fsync(stream.fileno())
            os.link(staging, self.folder / step.marker)
        except OSError as error:
            raise EffectNotStarted(str(error)) from error
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)

    def sync(self):
        for path in (self.folder, self.folder.parent):
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


ROUTE_PHASES = ('drain', 'switch', 'verify', 'compensate')


@dataclass(frozen=True)
class RoutePlan:
    previous: str
    target: str
    old_render: str
    new_render: str
    deployed: str
    endpoint: str

    def __post_init__(self):
        if (any(not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value)
                for value in (self.previous, self.target, self.endpoint))
                or any(not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{64}', value)
                       for value in (self.old_render, self.new_render, self.deployed))):
            raise ValueError('invalid route plan precondition')

    @property
    def steps(self):
        return ROUTE_PHASES

    def document(self):
        return {'schema_version': SCHEMA, 'scope': 'route', 'previous': self.previous,
                'target': self.target, 'old_render': self.old_render, 'new_render': self.new_render,
                'deployed': self.deployed, 'endpoint': self.endpoint}

    @property
    def digest(self):
        return hashlib.sha256(canonical(self.document()).encode('ascii')).hexdigest()

    @classmethod
    def parse(cls, doc):
        try:
            plan = cls(*(doc[field] for field in ('previous', 'target', 'old_render', 'new_render',
                                                 'deployed', 'endpoint')))
            if canonical(doc) == canonical(plan.document()):
                return plan
        except (KeyError, TypeError, ValueError):
            pass
        raise ValueError('invalid route operation plan')


@dataclass(frozen=True)
class CalibrationPlan:
    endpoint: str
    profile_digest: str
    ttl_s: int
    max_concurrency: int
    memory_floor_bytes: int
    credential_digest: str

    def __post_init__(self):
        marker_name(self.endpoint)
        for value in (self.profile_digest, self.credential_digest):
            if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{64}', value):
                raise ValueError('calibration requires SHA-256 digests')
        if (type(self.ttl_s) is not int or not 1 <= self.ttl_s <= 900
                or type(self.max_concurrency) is not int or self.max_concurrency not in (2, 4)
                or type(self.memory_floor_bytes) is not int or self.memory_floor_bytes <= 0):
            raise ValueError('invalid TTL, concurrency or memory floor')

    @property
    def steps(self):
        return ('calibrate',)

    def document(self):
        return {'schema_version': SCHEMA, 'scope': 'calibrate', **self.__dict__}

    @property
    def digest(self):
        return hashlib.sha256(canonical(self.document()).encode()).hexdigest()

    @classmethod
    def parse(cls, document):
        try:
            instance = cls(**{key: val for key, val in document.items() if key not in ('schema_version', 'scope')})
            if canonical(instance.document()) == canonical(document):
                return instance
        except (AttributeError, TypeError, ValueError):
            pass
        raise ValueError('invalid calibration plan')


@dataclass(frozen=True)
class AdoptionPlan:
    permit_digest: str
    evidence_digest: str
    profile_digest: str
    owner_review_digest: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{64}', value)
               for value in self.__dict__.values()):
            raise ValueError('profile adoption requires SHA-256 digests')

    @property
    def steps(self):
        return ('adopt-profile',)

    def document(self):
        return {'schema_version': SCHEMA, 'scope': 'adopt-profile', **self.__dict__}

    @property
    def digest(self):
        return hashlib.sha256(canonical(self.document()).encode()).hexdigest()

    @classmethod
    def parse(cls, document):
        try:
            instance = cls(**{key: val for key, val in document.items() if key not in ('schema_version', 'scope')})
            if canonical(instance.document()) == canonical(document):
                return instance
        except (AttributeError, TypeError, ValueError):
            pass
        raise ValueError('invalid adoption plan')


@dataclass(frozen=True)
class LifecyclePlan:
    phase: str
    node: str
    target: str
    previous: str
    backend: str
    profile: str | None
    suite: str
    cohort: str
    candidate_alias: str
    previous_alias: str
    rollback_artifact: str
    draft_digest: str
    candidate_revision: str
    candidate_pin: str
    rollback_pin: str
    evidence_digest: str
    claim_floor_bytes: int
    disk_floor_bytes: int
    prepare_mode: str

    def __post_init__(self):
        from agentiac.discovery import artifact_path, identifier, pinned

        if self.phase not in ('evaluate', 'promote', 'rollback'):
            raise ValueError('invalid lifecycle proposal phase')
        for value in (self.node, self.target, self.previous, self.backend, self.suite, self.cohort,
                      self.candidate_alias, self.previous_alias):
            identifier(value)
        artifact_path(self.rollback_artifact)
        if self.profile is not None:
            identifier(self.profile)
        pinned(self.candidate_revision, revision=True)
        for value in (self.draft_digest, self.candidate_pin, self.rollback_pin, self.evidence_digest):
            pinned(value)
        for value in (self.claim_floor_bytes, self.disk_floor_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError('lifecycle proposals require positive floors')
        if self.target == self.previous or self.prepare_mode not in ('isolated', 'container'):
            raise ValueError('invalid lifecycle route or prepare mode')

    @property
    def steps(self):
        return {'evaluate': ('prepare', 'verify'), 'promote': ('prepare', 'verify', 'route'),
                'rollback': ('verify', 'route')}[self.phase]

    def document(self):
        prepare = ['ops', 'prepare', self.node, '--backend', self.backend]
        if self.prepare_mode == 'isolated':
            prepare.extend(('--download', '--isolated'))
        destination = self.previous if self.phase == 'rollback' else self.target
        conditions = {
            'prepare': {'requires': ['declared-candidate-pin', 'claim-floor', 'disk-floor', 'previous-route'],
                        'observes': ['prepared-artifact-pins', 'unchanged-route-baseline'], 'argv': prepare},
            'verify': {'requires': ['prepared-artifact-pins', 'rollback-artifact-pin'],
                       'observes': ['serving-cohort', 'suite-evidence', 'rollback-trial']},
            'route': {'requires': ['unchanged-route-baseline', 'verified-destination-pin', 'rollback-trial'],
                      'observes': ['destination-serving', 'route-health'], 'destination': destination,
                      'source': self.target if self.phase == 'rollback' else self.previous},
        }
        if self.phase == 'evaluate':
            conditions['verify']['suite_argv'] = [
                'eval', 'suite', 'run', '--alias', self.previous_alias, '--alias', self.candidate_alias,
                '--task', self.suite, '--promotion-cohort', self.cohort, '--rollback-artifact', self.rollback_artifact,
            ]
        if self.phase == 'promote':
            conditions['prepare'] = {'requires': ['declared-candidate-pin', 'previous-route'],
                                     'observes': ['prepared-artifact-pins', 'claim-floor', 'disk-floor']}
        if self.phase == 'rollback':
            conditions['verify'] = {'requires': ['rollback-artifact-pin', 'unchanged-route-baseline'],
                                    'observes': ['rollback-trial', 'rollback-claim-floor']}
        if self.profile and self.phase == 'evaluate':
            conditions['prepare']['download_argv'] = ['ops', 'download', self.node, '--model', self.profile]
        return {'schema_version': SCHEMA, 'scope': 'lifecycle-update', **self.__dict__,
                'conditions': {phase: conditions[phase] for phase in self.steps}}

    @property
    def digest(self):
        return hashlib.sha256(canonical(self.document()).encode('ascii')).hexdigest()

    @classmethod
    def parse(cls, document):
        try:
            plan = cls(**{key: value for key, value in document.items()
                          if key not in ('schema_version', 'scope', 'conditions')})
            if canonical(plan.document()) == canonical(document):
                return plan
        except (AttributeError, TypeError, ValueError):
            pass
        raise ValueError('invalid lifecycle update proposal')
