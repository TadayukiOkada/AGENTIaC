"""Short-lived bearer capability for an explicitly authorized interactive pi launch."""
import base64
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import sys
import time

# The gateway and its rehearsal put gateway/ on PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from agentiac import repo_policy

PREFIX = 'agentiac-cloud-v1.'
TTL_S = 15 * 60
CLAIMS_KEY = 'agentiac_cloud_claims'


def _mac(key, payload):
    # Use a distinct signing domain from the retired raw cloud credential.
    return hmac.digest(key.encode(), PREFIX.encode() + payload.encode(), 'sha256')


def issue(key, entry, registered, grant, session_id, now=None):
    now = int(time.time()) if now is None else now
    expires = min(now + TTL_S, repo_policy.epoch(grant['expires_at']))
    if not key or expires <= now or not repo_policy.name(session_id):
        raise repo_policy.PolicyError('cloud signing key, active grant and valid session ID are required')
    claims = {
        'repo_id': entry['id'], 'binding': registered.binding, 'session_id': session_id,
        'actor': grant['principal'], 'alias': grant['model_alias'], 'grant_id': grant['id'],
        'policy_rev': grant['policy_rev'], 'grant_hash': repo_policy.fingerprint(grant),
        'iat': now, 'exp': expires, 'nonce': secrets.token_hex(16),
    }
    payload = base64.urlsafe_b64encode(json.dumps(claims, separators=(',', ':')).encode()).decode().rstrip('=')
    return f'{PREFIX}{payload}.{_mac(key, payload).hex()}'


def decode(token, key):
    if not isinstance(token, str) or not token.startswith(PREFIX) or len(token) > 4096 or not key:
        raise repo_policy.PolicyError('invalid cloud capability')
    try:
        payload, signature = token.removeprefix(PREFIX).split('.')
        if not hmac.compare_digest(bytes.fromhex(signature), _mac(key, payload)):
            raise ValueError
        claims = json.loads(base64.b64decode(payload + '=' * (-len(payload) % 4), b'-_', validate=True))
        if not isinstance(claims, dict):
            raise ValueError
        return claims
    except ValueError as error:
        raise repo_policy.PolicyError('invalid cloud capability') from error


def verify(root, claims, now=None):
    """Check expiry and the current registration and grant, including revision and scope."""
    now = int(time.time()) if now is None else now
    try:
        iat, exp = claims['iat'], claims['exp']
        if type(iat) is not int or type(exp) is not int or not (iat <= now < exp <= iat + TTL_S):
            raise repo_policy.PolicyError('cloud capability expired')
        if not all(repo_policy.name(claims[field]) for field in ('repo_id', 'session_id', 'actor',
                                                                'alias', 'grant_id', 'nonce')):
            raise repo_policy.PolicyError('invalid cloud capability scope')
        entry = next((entry for entry in repo_policy.repositories(root) if entry['id'] == claims['repo_id']), None)
        if entry is None or repo_policy.registered_checkout(entry).binding != claims['binding']:
            raise repo_policy.PolicyError('cloud repository registration changed')
        grants = repo_policy.eligible(entry, claims['actor'], claims['alias'], now)
        if len(grants) == 1:
            grant = grants[0]
            if (grant['id'] == claims['grant_id'] and grant['policy_rev'] == claims['policy_rev']
                    and repo_policy.fingerprint(grant) == claims['grant_hash']
                    and exp <= repo_policy.epoch(grant['expires_at'])):
                return claims['alias']
    except (KeyError, TypeError) as error:
        raise repo_policy.PolicyError('invalid cloud capability scope') from error
    raise repo_policy.PolicyError('cloud grant is no longer authorized')
