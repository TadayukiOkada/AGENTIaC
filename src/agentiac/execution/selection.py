"""Deterministic metadata-only model and harness selection."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import math

from agentiac import adapters, agent_sandbox, evidence, identities, route_aliases
from .contracts import bounded_int, digest, text_id


@dataclass(frozen=True)
class Constraints:
    role: str
    context: int = 1
    quality_ppm: int = 0
    latency_ms: int = 3_600_000

    def __post_init__(self):
        text_id(self.role)
        bounded_int(self.context, 1, 10_000_000)
        bounded_int(self.quality_ppm, 0, 1_000_000)
        bounded_int(self.latency_ms, 1, 86_400_000)


@dataclass(frozen=True)
class Candidate:
    id: str
    alias: str
    harness: str
    pin: str
    config_id: str
    replica_group: str | None
    context: int
    quality_ppm: int | None
    latency_ms: int | None
    evidence_refs: tuple[str, ...]
    locality: str = 'local'
    supported: bool = True
    equivalence: str | None = None
    endpoint: str | None = None
    harness_version: str | None = None

    def __post_init__(self):
        for value in (self.id, self.alias, self.harness, self.pin, self.config_id, *self.evidence_refs):
            text_id(value)
        for optional in (self.replica_group, self.equivalence, self.endpoint, self.harness_version):
            if optional is not None:
                text_id(optional)
        bounded_int(self.context, 0, 10_000_000)
        if self.quality_ppm is not None:
            bounded_int(self.quality_ppm, 0, 1_000_000)
        if self.latency_ms is not None:
            bounded_int(self.latency_ms, 1, 86_400_000)


@dataclass(frozen=True)
class RouteDecision:
    chosen: Candidate | None
    rejected: tuple[tuple[str, str], ...]
    constraints: Constraints
    evidence_refs: tuple[str, ...]


def select(candidates, constraints, *, previous=None, excluded=()):
    rows = tuple(sorted(candidates, key=lambda item: item.id))
    if len(rows) > 32 or len({item.id for item in rows}) != len(rows):
        raise ValueError('selection requires distinct bounded candidates')
    rejected, eligible = {}, []
    for entry in rows:
        if entry.locality != 'local':
            reason = 'cloud_disabled'
        elif not entry.supported:
            reason = 'unsupported_harness_or_route'
        elif entry.context < constraints.context:
            reason = 'context'
        elif entry.quality_ppm is None or entry.latency_ms is None or not entry.evidence_refs:
            reason = 'missing_evidence'
        elif entry.quality_ppm < constraints.quality_ppm or entry.latency_ms > constraints.latency_ms:
            reason = 'measurement_constraints'
        elif previous is not None and (previous.replica_group is None or
                (entry.replica_group, entry.equivalence or entry.config_id, entry.harness, entry.pin) !=
                (previous.replica_group, previous.equivalence or previous.config_id, previous.harness, previous.pin)
                or entry.endpoint is not None and entry.endpoint == previous.endpoint):
            reason = 'different_replica_group'
        elif entry.id in excluded or previous is not None and entry.id == previous.id:
            reason = 'already_attempted'
        else:
            eligible.append(entry)
            continue
        rejected[entry.id] = reason

    frontier = []
    for entry in eligible:
        if any(other.quality_ppm >= entry.quality_ppm and other.latency_ms <= entry.latency_ms and
               (other.quality_ppm, other.latency_ms) != (entry.quality_ppm, entry.latency_ms)
               for other in eligible):
            rejected[entry.id] = 'dominated'
        else:
            frontier.append(entry)
    frontier.sort(key=lambda entry: (-entry.quality_ppm, entry.latency_ms, entry.id))
    chosen = frontier[0] if frontier else None
    rejected.update((entry.id, 'stable_tiebreak') for entry in frontier[1:])
    refs = tuple(sorted({ref for entry in rows for ref in entry.evidence_refs}))
    return RouteDecision(chosen, tuple(sorted(rejected.items())), constraints, refs)


def _measure(rows, metric, *, quality=False):
    bound = 'ci_low' if quality else 'ci_high'
    values = []
    for row in rows:
        if row['metric'] != metric:
            continue
        value = row[bound] if row.get(bound) is not None else row['value']
        if type(value) not in (float, int) or not math.isfinite(value):
            continue
        if quality and 0 <= value <= 1:
            value = int((Decimal(str(value)) * 1_000_000).to_integral_value(rounding=ROUND_FLOOR))
        elif not quality and 0 < value <= 86400:
            value = int((Decimal(str(value)) * 1000).to_integral_value(rounding=ROUND_CEILING))
        else:
            continue
        values.append((value, row['id']))
    if not values:
        return None, ()
    # A slower or lower-confidence bound must not be hidden by another observed sample.
    selected = min(values) if quality else max(values)
    return selected[0], tuple(sorted({reference for _, reference in values}))


def catalog_candidates(site, graph, role, declaration, *, now=None):
    """Join stable aliases to target identity, exact harness probe and configured evidence cohort."""
    limits = Constraints(role, **declaration.get('constraints', {}))
    output = []
    for configured in declaration['candidates']:
        alias = configured['alias']
        pinned = alias != graph.route['alias']
        target = route_aliases.target_for_api(graph.route, alias, graph.route['default']) if pinned else None
        identity = identities.compute_target(graph, target) if target in graph.route['targets'] else None
        supported = (identity is not None and not identity.unknowns and
                     agent_sandbox._local_alias(graph, alias) and
                     adapters.managed_harness(configured['harness'], configured['version'], role, root=site, now=now))
        context = graph.route['targets'][target].get('context_window', 0) if identity else 0
        rows = []
        if supported:
            try:
                rows = evidence.query(site, agent=configured['harness'], target=target,
                                      config_id=identity.config_id, workload=configured['workload'], usable_only=True)
            except FileNotFoundError:
                pass
        rows = [row for row in rows if row['agent_version'] == configured['version']]
        quality, quality_refs = _measure(rows, declaration.get('quality_metric', 'pass_rate'), quality=True)
        latency, latency_refs = _measure(rows, declaration.get('latency_metric', 'wall_time_s'))
        equivalence = digest({key: value for key, value in identity.config_inputs.items() if key != 'node'}) if identity else None
        output.append(Candidate(configured['id'], alias, configured['harness'], configured['pin'],
                                identity.config_id if identity else 'unknown',
                                configured.get('replica_group'), context or 0, quality, latency,
                                tuple(sorted(set(quality_refs + latency_refs))), supported=bool(supported),
                                equivalence=equivalence, endpoint=identity.node if identity else None,
                                harness_version=configured['version']))
    return limits, tuple(output)
