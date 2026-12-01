"""Repository and legacy interactive cloud policy shared by the launcher and gateway."""
from dataclasses import dataclass
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import yaml

EXECUTION = 'agents/execution.yml'
PURPOSE = 'interactive'
PROVIDER = 'openai'
KIND = 'interactive_session'
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')


class PolicyError(ValueError):
    """The policy or repository identity cannot authorize the request."""


@dataclass(frozen=True)
class Checkout:
    top: Path
    common: Path
    top_inode: tuple[int, int]
    common_inode: tuple[int, int]

    @property
    def binding(self):
        data = [str(self.top), str(self.common), self.top_inode, self.common_inode]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def git(repo, *args):
    # Variables such as GIT_DIR and GIT_WORK_TREE can otherwise redirect all three checks.
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    try:
        return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True,
                              text=True, env=env, timeout=5).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise PolicyError('cannot verify the Git checkout') from error


def checkout(path):
    try:
        top, common = git(path, 'rev-parse', '--path-format=absolute',
                          '--show-toplevel', '--git-common-dir').splitlines()
        top, common = (Path(value).resolve(strict=True) for value in (top, common))
        a, b = top.stat(), common.stat()
        return Checkout(top, common, (a.st_dev, a.st_ino), (b.st_dev, b.st_ino))
    except (OSError, ValueError, RuntimeError) as error:
        raise PolicyError('cannot resolve the Git checkout') from error


def check_worktree(registered, candidate):
    if (candidate.common, candidate.common_inode) != (registered.common, registered.common_inode):
        raise PolicyError('worktree belongs to another repository')
    entries = git(registered.top, '-c', 'core.quotePath=false', 'worktree', 'list', '--porcelain').splitlines()
    if f'worktree {candidate.top}' not in entries:
        raise PolicyError('worktree is not in the repository registry')


def read(root):
    try:
        return yaml.safe_load((Path(root) / EXECUTION).read_text())
    except FileNotFoundError:
        return {'enabled': False, 'repos': []}
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise PolicyError(f'cannot read {EXECUTION}') from error


def epoch(value):
    try:
        stamp = value if isinstance(value, datetime.datetime) else datetime.datetime.fromisoformat(value)
        if stamp.tzinfo is not None and stamp.utcoffset() is not None:
            return int(stamp.timestamp())
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    raise PolicyError('expires_at must be a timestamp with a UTC offset')


def name(value):
    return isinstance(value, str) and NAME.fullmatch(value) is not None


def names(value):
    return isinstance(value, list) and all(name(item) for item in value) and len(set(value)) == len(value)


def repo_problems(entry):
    if not isinstance(entry, dict):
        return ['each repo must be a mapping']
    problems = []
    if set(entry) - {'id', 'checkout_root', 'allowed_principals', 'tool_profile', 'cloud_grants',
                     'sovereignty_required'}:
        problems.append('unknown repository field')
    path = entry.get('checkout_root')
    if (not isinstance(path, str) or not path.startswith('/') or '\0' in path or '\n' in path
            or str(Path(path)) != path or '..' in Path(path).parts):
        problems.append('checkout_root must be a canonical absolute path')
    if not name(entry.get('id')) or not names(entry.get('allowed_principals')):
        problems.append('repository ID and allowed_principals must be valid and unique')
    if entry.get('tool_profile') not in ('read_only', 'workspace_write'):
        problems.append('tool_profile must be read_only or workspace_write')
    if type(entry.get('sovereignty_required', False)) is not bool:
        problems.append('sovereignty_required must be boolean')
    return problems


def grant_problems(grant, principals, aliases):
    if not isinstance(grant, dict):
        return ['each cloud grant must be a mapping']
    problems = []
    if set(grant) - {'id', 'principal', 'provider', 'model_alias', 'purpose', 'allowed_kinds',
                     'approved_refs', 'policy_rev', 'expires_at'}:
        problems.append('unknown cloud grant field')
    if not all(name(grant.get(key)) for key in ('id', 'principal', 'provider', 'model_alias', 'purpose')):
        problems.append('grant ID, principal, provider, model_alias and purpose must be valid names')
    elif grant['principal'] not in principals or (aliases is not None and grant['model_alias'] not in aliases):
        problems.append('grant principal or subscription model is not declared')
    if type(grant.get('policy_rev')) is not int or grant['policy_rev'] < 1:
        problems.append('policy_rev must be a positive integer')
    refs = grant.get('approved_refs', [])
    if not names(grant.get('allowed_kinds', [])):
        problems.append('allowed_kinds must be a list of unique names')
    if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref or len(ref) > 512
                                        or '\0' in ref or '\n' in ref for ref in refs) or len(set(refs)) != len(refs):
        problems.append('approved_refs must be a list of unique refs')
    try:
        epoch(grant.get('expires_at'))
    except PolicyError as error:
        problems.append(str(error))
    return problems


def problems(document, aliases=None):
    if (not isinstance(document, dict) or set(document) - {'schema_version', 'enabled', 'repos'}
            or type(document.get('schema_version', 1)) is not int or document.get('schema_version', 1) != 1
            or type(document.get('enabled')) is not bool or not isinstance(document.get('repos'), list)):
        return [f'{EXECUTION}: expected a v1 mapping with enabled and repos']
    found, ids, roots = [], set(), set()
    for entry in document['repos']:
        issues = repo_problems(entry)
        if issues:
            found.extend(issues)
            continue
        identifier, root = entry['id'], entry['checkout_root']
        if identifier in ids or root in roots:
            found.append('duplicate repository ID or checkout_root')
        ids.add(identifier)
        roots.add(root)
        grants = entry.get('cloud_grants', [])
        if not isinstance(grants, list):
            found.append('cloud_grants must be a list')
            continue
        grant_ids = set()
        for grant in grants:
            issues = grant_problems(grant, entry['allowed_principals'], aliases)
            if issues:
                found.extend(issues)
                continue
            if grant['id'] in grant_ids:
                found.append('duplicate cloud grant ID')
            grant_ids.add(grant['id'])
    return [f'{EXECUTION}: {issue}' for issue in found]


def repositories(root):
    document = read(root)
    issues = problems(document)
    if issues:
        raise PolicyError(issues[0])
    return document['repos'] if document['enabled'] else []


def registered_checkout(entry):
    path = Path(entry['checkout_root'])
    registered = checkout(path)
    if registered.top != path:
        raise PolicyError('registered checkout moved or resolves through a symlink')
    return registered


def eligible(entry, actor, alias, now):
    if entry.get('sovereignty_required') or actor not in entry['allowed_principals']:
        return ()
    # Artifact-scoped grants are reserved for the broker. Interactive pi can send session context.
    return tuple(grant for grant in entry.get('cloud_grants', ())
                 if (grant['principal'], grant['provider'], grant['model_alias'], grant['purpose'])
                 == (actor, PROVIDER, alias, PURPOSE)
                 and KIND in grant.get('allowed_kinds', ()) and not grant.get('approved_refs')
                 and epoch(grant['expires_at']) > now)


def fingerprint(grant):
    material = {**grant, 'expires_at': epoch(grant['expires_at'])}
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def authorize(root, candidate, actor, alias, now):
    """Return a unique active grant and canonical registration for this checkout."""
    matches = []
    for entry in repositories(root):
        grants = eligible(entry, actor, alias, now)
        if not grants:
            continue
        try:
            registered = registered_checkout(entry)
            check_worktree(registered, candidate)
        except PolicyError:
            continue
        matches.extend((entry, registered, grant) for grant in grants)
    if len(matches) != 1:
        raise PolicyError('no unique current cloud grant for this checkout, actor and alias')
    return matches[0]


def subscription_aliases(config):
    return {row['model_name'] for row in config.get('model_list', ())
            if row['litellm_params']['model'].startswith('litellm_proxy/')}
