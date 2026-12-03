"""Read bounded metadata from approved origins and record immutable update drafts."""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from agentiac.identities import canonical_json

MAX_METADATA = 65536
MAX_BYTES = 4 * 1024**4
LICENSES = frozenset(('apache-2.0', 'mit'))
KINDS = frozenset(('model', 'component'))


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}', value):
        raise ValueError('invalid discovery identifier')
    return value


def pinned(value, *, revision=False):
    pattern = r'[0-9a-f]{40}|[0-9a-f]{64}' if revision else r'[0-9a-f]{64}'
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError('metadata must use an exact pinned digest')
    return value


def artifact_path(value):
    if not isinstance(value, str) or len(value) > 400 or not re.fullmatch(r'[A-Za-z0-9_./-]+', value):
        raise ValueError('invalid artifact path')
    path = PurePosixPath(value)
    if (path.is_absolute() or not path.parts or str(path) != value
            or any(part.startswith('.') for part in path.parts)):
        raise ValueError('artifact path must be a canonical relative path')
    return value


def _url(value):
    if not isinstance(value, str) or any(ord(char) <= 32 for char in value):
        raise ValueError('invalid approved HTTPS URL')
    split = urlsplit(value)
    if (split.scheme != 'https' or not split.hostname or split.netloc != split.hostname
            or split.query or split.fragment or not re.fullmatch(r'[a-z0-9.-]+', split.hostname)):
        raise ValueError('metadata requires a canonical HTTPS origin')
    return f'https://{split.hostname}', split.path


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('metadata redirects are not allowed')


def _fetch(url, timeout):
    opener = build_opener(ProxyHandler({}), _NoRedirect)
    return opener.open(Request(url, headers={'Accept': 'application/json'}), timeout=timeout)


@dataclass(frozen=True)
class ArtifactPin:
    path: str
    bytes: int
    sha256: str

    def __post_init__(self):
        artifact_path(self.path)
        pinned(self.sha256)
        if type(self.bytes) is not int or not 1 <= self.bytes <= MAX_BYTES:
            raise ValueError('invalid pinned artifact size')


@dataclass(frozen=True)
class Draft:
    id: str
    kind: str
    repository: str
    revision: str
    license: str
    license_sha256: str
    metadata_sha256: str
    origin: str
    files: tuple[ArtifactPin, ...]

    @property
    def bytes(self):
        return sum(record.bytes for record in self.files)

    @property
    def document(self):
        return {'version': 1, **asdict(self)}

    @property
    def digest(self):
        return hashlib.sha256(canonical_json(self.document).encode()).hexdigest()


def read_json(path):
    with Path(path).open('rb') as stream:
        data = stream.read(MAX_METADATA + 1)
    if len(data) > MAX_METADATA:
        raise ValueError('lifecycle input exceeds its size limit')
    return json.loads(data)


def discover(policy, candidate, *, fetch=_fetch):
    identifier(candidate)
    if (not isinstance(policy, dict) or set(policy) != {'origins', 'candidates'}
            or not isinstance(policy['origins'], list) or not 1 <= len(policy['origins']) <= 32
            or not isinstance(policy['candidates'], dict)):
        raise ValueError('expected approved origins and candidate metadata pins')
    allowed = set()
    for item in policy['origins']:
        origin, path = _url(item)
        if path:
            raise ValueError('approve origins without a path')
        allowed.add(origin)
    item = policy['candidates'].get(candidate)
    if (not isinstance(item, dict) or set(item) != {'kind', 'url', 'metadata_sha256', 'repository',
                                                  'revision', 'licenses', 'license_sha256', 'max_bytes'}):
        raise ValueError('candidate is not approved')
    origin, path = _url(item['url'])
    if origin not in allowed or not path.startswith('/') or not path[1:]:
        raise ValueError('metadata origin or path is not approved')
    artifact_path(path[1:])
    pinned(item['revision'], revision=True)
    pinned(item['metadata_sha256'])
    pinned(item['license_sha256'])
    if (not isinstance(item['kind'], str) or item['kind'] not in KINDS or not isinstance(item['repository'], str)
            or len(item['repository'].split('/')) != 2
            or not isinstance(item['licenses'], list) or not item['licenses']
            or any(not isinstance(license, str) or license not in LICENSES for license in item['licenses'])
            or type(item['max_bytes']) is not int or not 1 <= item['max_bytes'] <= MAX_BYTES):
        raise ValueError('candidate is missing a valid artifact and license policy')
    for component in item['repository'].split('/'):
        identifier(component)
    with fetch(item['url'], 10) as response:
        if response.geturl() != item['url']:
            raise ValueError('metadata redirect or changed origin')
        raw = response.read(MAX_METADATA + 1)
    if len(raw) > MAX_METADATA or hashlib.sha256(raw).hexdigest() != item['metadata_sha256']:
        raise ValueError('metadata size or pin changed')
    data = json.loads(raw)
    if (not isinstance(data, dict) or set(data) != {'repository', 'revision', 'license', 'license_sha256', 'files'}
            or any(data[key] != item[key] for key in ('repository', 'revision', 'license_sha256'))
            or data['license'] not in item['licenses'] or not isinstance(data['files'], list)
            or not 1 <= len(data['files']) <= 64):
        raise ValueError('metadata does not match the approved revision, repository or license')
    files = []
    for record in data['files']:
        if not isinstance(record, dict) or set(record) != {'path', 'bytes', 'sha256'}:
            raise ValueError('invalid artifact metadata')
        files.append(ArtifactPin(**record))
    if len({record.path for record in files}) != len(files) or sum(record.bytes for record in files) > item['max_bytes']:
        raise ValueError('artifact paths overlap or exceed aggregate size')
    names = {record.path for record in files}
    if any(parent.as_posix() in names for path in names for parent in PurePosixPath(path).parents):
        raise ValueError('artifact paths overlap')
    return Draft(candidate, item['kind'], item['repository'], item['revision'], data['license'],
                 item['license_sha256'], item['metadata_sha256'], origin,
                 tuple(sorted(files, key=lambda record: record.path)))


def save_draft(directory, draft):
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    if directory.resolve() != directory or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError('draft directory must be private')
    path = directory / f'{identifier(draft.id)}-{pinned(draft.revision, revision=True)}.json'
    body = canonical_json(draft.document).encode()
    with tempfile.NamedTemporaryFile(dir=directory) as stage:
        stage.write(body)
        stage.flush()
        os.fsync(stage.fileno())
        try:
            os.link(stage.name, path)
        except FileExistsError:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as existing:
                if not stat.S_ISREG(os.fstat(existing.fileno()).st_mode) or existing.read(len(body) + 1) != body:
                    raise ValueError('the same revision already has different metadata') from None
        else:
            folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)
    return path


def _verified(root, record):
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = PurePosixPath(record.path).parts
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        file = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
        with os.fdopen(file, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size != record.bytes:
                raise ValueError('artifact type or size changed')
            content = hashlib.sha256()
            remaining = record.bytes
            while remaining:
                block = stream.read(min(remaining, 8 * 1024 * 1024))
                if not block:
                    raise ValueError('artifact was truncated while verifying')
                remaining -= len(block)
                content.update(block)
            after = os.fstat(stream.fileno())
            if (stream.read(1) or content.hexdigest() != record.sha256 or
                    (before.st_mtime_ns, before.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns)):
                raise ValueError('artifact changed while verifying its pin')
    finally:
        os.close(descriptor)


def verify_files(root, files):
    for record in files:
        _verified(root, record)
    return files


def verify_artifacts(root, draft):
    return verify_files(root, draft.files)
