"""Optional site declaration of extra daily-pi resources (`agents/pi/daily.json`).

Each `agentiac code` launch creates its own private `PI_CODING_AGENT_DIR` under
`artifacts/agents/runs/<id>` so parallel sessions stay isolated from one another and from
personal configuration. A site that wants every daily session to inherit shared context rules,
skills, extensions, prompt templates, themes or MCP server definitions declares those paths
explicitly here; a site without this file keeps the default isolated behaviour.

Suite and managed runs (`src/agentiac/adapters.py`) never read this file.
"""
import json
from pathlib import Path

PATH = 'agents/pi/daily.json'
SCHEMA_VERSION = 1
RESOURCE_LIST_KEYS = ('skills', 'extensions', 'prompts', 'themes')
LIST_KEYS = ('context_files', *RESOURCE_LIST_KEYS, 'mcp_configs')
ALLOWED_KEYS = frozenset({'schema_version', *LIST_KEYS})


class DailyResourceError(ValueError):
    """`agents/pi/daily.json` could not be parsed or violated the declaration contract."""


def empty():
    return {key: [] for key in LIST_KEYS}


def read(root):
    """Return the parsed `agents/pi/daily.json` mapping, or None when the site declares none."""
    path = Path(root) / PATH
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as error:
        raise DailyResourceError(f'cannot read {PATH} ({error})') from error
    try:
        return json.loads(text)
    except ValueError as error:
        raise DailyResourceError(f'{PATH} is not valid JSON ({error})') from error


def _valid_path_spec(value):
    """Accept canonical `/...`, home-relative `~/...`, or site-relative paths with no `..`."""
    if not isinstance(value, str) or not value or any(bad in value for bad in ('\0', '\n', '\r')):
        return False
    if value.startswith('~'):
        if not value.startswith('~/'):
            return False
        tail = value[2:]
        if not tail or tail.startswith('/'):
            return False
        parts = Path(tail).parts
        return bool(parts) and '..' not in parts and str(Path(tail)) == tail and tail != '.'
    parts = Path(value).parts
    if not parts or '..' in parts or str(Path(value)) != value:
        return False
    return value != '.'


def problems(document):
    """Every contract violation in DOCUMENT as `where: what` strings; empty means valid."""
    if document is None:
        return []
    if not isinstance(document, dict):
        return [f'{PATH}: must contain a JSON object']
    found = []
    unknown = sorted(set(document) - ALLOWED_KEYS)
    if unknown:
        found.append(f'{PATH}: unknown field(s): {", ".join(unknown)}')
    version = document.get('schema_version')
    if type(version) is not int or version != SCHEMA_VERSION:
        found.append(f'{PATH}: schema_version must be {SCHEMA_VERSION}')
    for key in LIST_KEYS:
        if key not in document:
            continue
        entries = document[key]
        if not isinstance(entries, list):
            found.append(f'{PATH} {key}: must be a list of paths')
            continue
        seen = set()
        for entry in entries:
            if not _valid_path_spec(entry):
                found.append(
                    f'{PATH} {key}: {entry!r} must be a canonical absolute, ~/..., or site-relative path with no `..`'
                )
            elif entry in seen:
                found.append(f'{PATH} {key}: duplicate path {entry!r}')
            else:
                seen.add(entry)
    return found


def resolve_path(spec, root, *, home=None):
    """Resolve one validated path specification relative to HOME (`~/...`), `/` or ROOT."""
    if not _valid_path_spec(spec):
        raise DailyResourceError(f'{PATH}: invalid path {spec!r}')
    if spec.startswith('~/'):
        base = Path(home) if home is not None else Path.home()
        return base / spec[2:]
    if spec.startswith('/'):
        return Path(spec)
    root_resolved = Path(root).resolve()
    resolved = (root_resolved / spec).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise DailyResourceError(f'{PATH}: site-relative path {spec!r} resolves outside the site root')
    return resolved


def resolve(root, *, home=None):
    """Load, validate and resolve `agents/pi/daily.json` into `{key: [Path, ...]}`."""
    document = read(root)
    if document is None:
        return empty()
    found = problems(document)
    if found:
        raise DailyResourceError('; '.join(found))
    return {key: [resolve_path(entry, root, home=home) for entry in document.get(key, ())] for key in LIST_KEYS}
