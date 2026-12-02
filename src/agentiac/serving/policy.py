"""Canonical, immutable admission declarations."""
from dataclasses import dataclass
from types import MappingProxyType
import re


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}', value):
        raise ValueError('invalid or noncanonical identifier')
    return value


def positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError('expected a positive integer')
    return value


@dataclass(frozen=True)
class Pool:
    slots: int
    kv: int
    prefill: int


@dataclass(frozen=True)
class Endpoint:
    pool: str
    slots: int
    kv: int
    prefill: int


@dataclass(frozen=True)
class Profile:
    endpoint: str
    context: int


@dataclass(frozen=True)
class Policy:
    pools: MappingProxyType
    endpoints: MappingProxyType
    profiles: MappingProxyType
    aliases: MappingProxyType
    principal_slots: int
    run_slots: int
    session_slots: int
    queue_bytes: int
    queue_items: int
    quantum: int
    max_skips: int

    @classmethod
    def parse(cls, data):
        def mapping(value):
            if not isinstance(value, dict) or not value:
                raise ValueError('expected a nonempty mapping')
            return value

        def fields(value, names):
            if set(mapping(value)) != set(names.split()):
                raise ValueError(f'expected fields {names}')
            return value

        def capacity(value):
            return {key: positive(value[key]) for key in ('slots', 'kv', 'prefill')}

        config = fields(data, 'version pools endpoints profiles aliases limits')
        if type(config['version']) is not int or config['version'] != 1:
            raise ValueError('unsupported serving policy version')
        pools = {identifier(key): Pool(**capacity(fields(val, 'slots kv prefill')))
                 for key, val in mapping(config['pools']).items()}
        endpoints = {}
        for key, val in mapping(config['endpoints']).items():
            val = fields(val, 'pool slots kv prefill')
            endpoint = Endpoint(identifier(val['pool']), **capacity(val))
            pool = pools.get(endpoint.pool)
            if pool is None or any(getattr(endpoint, cap) > getattr(pool, cap)
                                   for cap in ('slots', 'kv', 'prefill')):
                raise ValueError('endpoint limits exceed or lack a physical pool')
            endpoints[identifier(key)] = endpoint
        profiles = {}
        for key, val in mapping(config['profiles']).items():
            val = fields(val, 'endpoint context')
            profile = Profile(identifier(val['endpoint']), positive(val['context']))
            if profile.endpoint not in endpoints or profile.context > endpoints[profile.endpoint].kv:
                raise ValueError('profile lacks an endpoint or exceeds its KV limit')
            profiles[identifier(key)] = profile
        aliases = {identifier(key): identifier(val) for key, val in mapping(config['aliases']).items()}
        if set(aliases.values()) - profiles.keys():
            raise ValueError('alias references an unknown runtime profile')
        limits = fields(config['limits'], 'principal_slots run_slots session_slots queue_bytes queue_items quantum max_skips')
        return cls(*(MappingProxyType(block) for block in (pools, endpoints, profiles, aliases)),
                   **{key: positive(val) for key, val in limits.items()})
