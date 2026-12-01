#!/usr/bin/env python3
"""Start pi against a local gateway alias in a fresh git worktree of REPO.

The worktree gets its own branch (agent/<timestamp>-<suffix>) so the user's checkout and
uncommitted changes are never touched; review and merge the branch yourself.
Each launch gets its own pi agent directory under artifacts/agents/runs.
Saved sessions from the older pi-daily directory can still be resumed.
The local-any alias selects a worker once per launch, including on resume.
When resume picks a different worker, the old node's prefix cache is not reused.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from agentiac import paths  # noqa: E402
ROOT = paths.root()
sys.path.insert(0, str(CODE / 'scripts'))
from agentiac import route_aliases, sessions
from agentiac.secrets import read_key  # noqa: E402
from agentiac.adapters import EXTENSIONS, NODE, PI, PI_TREE, gateway  # noqa: E402  the pinned install is one fact (U4)
import route  # noqa: E402
from agentiac.errors import command as cli_name  # noqa: E402

STATE = ROOT / sessions.PI_STATE
WORKTREES = Path.home() / 'agent-worktrees'
# local-any: a launcher records its pick here until its pi session is visible in /proc, so a launch that is still
# creating its worktree counts too (T: two launches at once must not both see an idle pool).
PICKS = STATE / 'local-any'
PICK_TTL_S = 600

THINKING = ['off', 'minimal', 'low', 'medium', 'high']
COMPACTION_GUARD = EXTENSIONS / 'compaction-guard.ts'
SKILLS = ROOT / 'agents/skills'

# pi's own default is 300000 (undici's bodyTimeout/headersTimeout on the global dispatcher), which
# terminates long cold-prefill turns (the strata worker sends its first chunk immediately and then
# nothing until prefill completes, exceeding 300 s on large inputs). 600000 leaves headroom above
# long prefills while staying below the gateway's own `timeout: 900` (gateway/config.yaml), so a truly
# stuck request is still stopped by the gateway rather than never. pi reads this key from the agent
# dir's settings.json at startup (globalSettings.httpIdleTimeoutMs); the running session keeps the
# value it started with.
HTTP_IDLE_TIMEOUT_MS = 600000


def compaction(models):
    """pi's compaction block for the MODELS a session can run.

    pi gives a summary `min(floor(0.8 * reserveTokens), maxTokens)` answer tokens, and a summary
    that hits that cap is a failure (see agents/pi/extensions/compaction-guard.ts). So
    reserveTokens is twice maxTokens: 0.8 of it is more than maxTokens, which pi then clamps to
    maxTokens, so the summary gets the model's whole answer budget. It is capped at a quarter of
    the window, because reserveTokens is also what makes pi compact early (at contextWindow -
    reserveTokens) and a model must keep room to work.

    Every model is sized, thinking switch or not. A 16K
    window under Spark's 32K reserve has a trigger below zero and compacts at every check. With
    several models (the router runs a low and a high one) the tightest of each wins.
    """
    return {'enabled': True, 'reserveTokens': min(min(2 * m['maxTokens'], m['contextWindow'] // 4) for m in models),
            'keepRecentTokens': min(min(12000, m['contextWindow'] // 8) for m in models)}


def atomic_json(path, data):
    """Publish a complete private JSON file in one rename."""
    stream = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=2)
            stream.write('\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_settings(state, block, *, inherit=None):
    """Start from the saved preferences and apply pi settings for these models."""
    path = state / 'settings.json'
    source = (inherit or state) / 'settings.json'
    try:
        settings = json.loads(source.read_text())
    except FileNotFoundError:
        settings = {}
    except ValueError as error:
        raise SystemExit(f'{source} is not valid JSON ({error}); fix or remove it') from error
    if not isinstance(settings, dict):
        raise SystemExit(f'{source} must contain a JSON object; fix or remove it')
    settings['compaction'] = block
    settings['httpIdleTimeoutMs'] = HTTP_IDLE_TIMEOUT_MS
    atomic_json(path, settings)


def target(alias):
    """(target name, spec) in gateway/local-coder.json for a local-coder ALIAS, or None for other aliases."""
    routes = json.loads(route.ROUTES.read_text())
    selected = route_aliases.target_for_api(routes, alias, route.current())
    return (selected, routes['targets'][selected]) if selected is not None else None


def worker_node(alias, nodes):
    """The inventory node a fixed-node worker alias names (`<node>-worker` or `<node>-worker-<model>`), else None."""
    for node in sorted(nodes, key=len, reverse=True):     # the longest name first: `a-b-worker` is a-b's, not a's
        if alias == f'{node}-worker' or alias.startswith(f'{node}-worker-'):
            return node
    return None


def local_pool(tracked_models, nodes):
    """The ordered local-any pool.

    By default: the tracked `<node>-worker` model of every inventory node that is not `borrowed`, in models.json
    order. A request to a borrowed host makes its front load a model on someone else's machine, so a borrowed host is
    never picked unless AGENTIAC_LOCAL_POOL names it. The override is a comma-separated list of tracked fixed-node
    worker models (`<node>-worker[-<model>]`); a cloud or control-host model is not a worker and is refused.
    """
    override = os.environ.get('AGENTIAC_LOCAL_POOL')
    if override is None:
        dedicated = {f'{node}-worker' for node, facts in nodes.items() if not (facts or {}).get('borrowed')}
        pool = tuple(alias for alias in tracked_models if alias in dedicated)
        if not pool:
            raise SystemExit('local-any: no tracked local-infra model is the <node>-worker of a dedicated (not borrowed) '
                             'inventory node; declare one in agents/pi/models.json or set AGENTIAC_LOCAL_POOL')
        return pool
    pool = tuple(alias.strip() for alias in override.split(','))
    for alias in pool:
        if alias not in tracked_models:
            raise SystemExit(f'AGENTIAC_LOCAL_POOL: {alias!r} is not a tracked local-infra model id')
        if worker_node(alias, nodes) is None:
            raise SystemExit(f'AGENTIAC_LOCAL_POOL: {alias!r} is not a fixed-node worker model (<node>-worker[-<model>] '
                             'of an inventory node)')
    return pool


def session_env(pid, raw):
    """The launch environment of PID when PID is a pi session itself, else None.

    pi rewrites its process title, so its command line cannot be read; its environment can. Children
    of a session (pi's bash tool) inherit the markers but not the PID agent.py recorded before execve.
    Only the two markers and the agent dir are kept: the rest of another process's environment is not ours to hold.
    """
    env = dict(entry.split('=', 1) for entry in os.fsdecode(raw).split('\0') if '=' in entry)
    if env.get('AGENTIAC_PI_PID') != pid:
        return None
    return {key: env[key] for key in ('AGENTIAC_PI_MODEL', 'AGENTIAC_PI_PID', 'PI_CODING_AGENT_DIR') if key in env}


def process_start(pid):
    """Linux start ticks distinguish a live launcher from a reused PID."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def process_envs():
    """Yield the environments of running pi sessions (readable Linux processes), excluding this launcher."""
    if not Path('/proc').is_dir():
        print('local-any: no /proc on this host, so running sessions cannot be counted; every worker reads as idle',
              file=sys.stderr)
        return
    own_pid = str(os.getpid())
    for environ in Path('/proc').glob('[0-9]*/environ'):
        pid = environ.parent.name
        if pid == own_pid:
            continue
        before = process_start(pid)
        try:
            raw = environ.read_bytes()
        except OSError:
            continue
        env = session_env(pid, raw) if raw else None
        if env is not None:
            start = process_start(pid)
            if before != start:
                continue
            if start is not None:
                env['start'] = start
            yield env


def pending_picks(visible, now=None):
    """Count live picks until the same process is visible as a pi session."""
    now = now if now is not None else datetime.datetime.now(datetime.timezone.utc).timestamp()
    found = []
    for record in PICKS.glob('[0-9]*'):
        try:
            pick = json.loads(record.read_text())
            alias = pick['AGENTIAC_PI_MODEL']
            age = now - float(pick['time'])
            start = process_start(record.name)
            valid = (isinstance(alias, str) and bool(alias) and start is not None
                     and 0 <= age <= PICK_TTL_S and pick.get('start', start) == start)
        except (OSError, ValueError, TypeError, KeyError):
            valid = False
        if not valid:
            record.unlink(missing_ok=True)
            continue
        pid = record.name
        if (pid, start) not in visible:
            found.append({'AGENTIAC_PI_MODEL': alias, 'AGENTIAC_PI_PID': pid,
                          'PI_CODING_AGENT_DIR': str(STATE), 'start': start})
    return found


def session_node(alias, nodes, local_coder):
    """The node a session on ALIAS runs on: local-coder's routed node, the router's low model's node, a fixed-node
    worker's node, or a route target's node. None when it runs on no inventory node (cloud, unknown)."""
    if alias == 'local-coder':
        return (local_coder or {}).get('node') or worker_node((local_coder or {}).get('source_alias') or '', nodes)
    if alias == 'router':
        try:
            low = json.loads((ROOT / 'agents/pi/router.json').read_text())['low']
        except (OSError, ValueError, KeyError):
            return None
        return session_node(low, nodes, local_coder) if low != 'router' else None
    node = worker_node(alias, nodes)
    if node is not None:
        return node
    try:
        found = target(alias)
    except (OSError, ValueError, KeyError, TypeError):
        found = None
    return found[1].get('node') if found else None


def count_local_sessions(envs, pool, nodes, local_coder=None):
    """Count daily pi sessions per pool member by the node each session runs on, whatever alias it was started with."""
    counts = dict.fromkeys(pool, 0)
    members = {}
    for alias in pool:
        members.setdefault(worker_node(alias, nodes), []).append(alias)
    nodes_of = {}
    runs = runs_directory()
    for env in envs:
        alias = env.get('AGENTIAC_PI_MODEL')
        directory = env.get('PI_CODING_AGENT_DIR')
        if not directory or not alias:
            continue
        agent_dir = Path(directory)
        if agent_dir != STATE and agent_dir.parent != runs:
            continue
        if alias not in nodes_of:
            nodes_of[alias] = session_node(alias, nodes, local_coder)
        for member in members.get(nodes_of[alias], []) if nodes_of[alias] else []:
            counts[member] += 1
    return counts


def pick_local_alias(tracked_models, nodes):
    """The least busy pool member, ties to pool order; the pick is recorded before this launcher goes on."""
    pool = local_pool(tracked_models, nodes)
    try:
        resolved = target('local-coder')
    except (OSError, ValueError, KeyError, TypeError):
        resolved = None
    PICKS.mkdir(parents=True, exist_ok=True)
    with (STATE / 'local-any.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)      # one pick at a time, so the second launcher sees the first one's record
        envs = list(process_envs())
        envs += pending_picks({(env.get('AGENTIAC_PI_PID'), env.get('start')) for env in envs})
        counts = count_local_sessions(envs, pool, nodes, resolved[1] if resolved else None)
        alias = min(pool, key=counts.__getitem__)
        pid = str(os.getpid())
        atomic_json(PICKS / pid, {'AGENTIAC_PI_MODEL': alias, 'start': process_start(pid),
                                 'time': datetime.datetime.now(datetime.timezone.utc).timestamp()})
    sessions = ', '.join(f'{worker}={count}' for worker, count in counts.items())
    print(f'local-any: picked {alias} (sessions: {sessions})', file=sys.stderr)
    return alias


def model_entry(alias, thinking=False):
    """pi model metadata for ALIAS; local-coder follows the currently rendered target.

    local-coder runs without thinking. With THINKING, a target that names its verified
    switch in gateway/local-coder.json ('thinking': pi's compat.thinkingFormat) is
    described as a reasoning model, so pi can turn thinking on; other targets are unchanged.
    """
    found = target(alias)
    if found:
        name, spec = found
        entry = {'id': alias, 'name': f'local-coder ({name})', 'contextWindow': spec['context_window'],
                 'maxTokens': spec['max_tokens'], 'reasoning': False}
        if thinking and 'thinking' in spec:
            entry.update(reasoning=True, compat=spec.get('compat', {'thinkingFormat': spec['thinking']}))
        return entry
    tracked = json.loads((ROOT / 'agents/pi/models.json').read_text())['providers']['local-infra']['models']
    for model in tracked:
        if model['id'] == alias:
            return model
    raise SystemExit(f'unknown alias {alias!r}')


def single_model(alias, thinking):
    """(pi model entry, pi model arguments, banner) for one alias at the starting THINKING level (None: default)."""
    model = model_entry(alias, thinking=True)
    if thinking not in (None, 'off') and not model.get('reasoning'):
        raise SystemExit(f"{model['name']} has no thinking switch (local-coder targets: 'thinking' in "
                         'gateway/local-coder.json); omit --thinking or pick another model')
    # A local-coder target with a switch starts at its 'thinking_start' (default off); tracked models keep pi's default.
    start = thinking or (target(alias)[1].get('thinking_start', 'off') if 'compat' in model else None)
    model_args = ['--provider', 'local-infra', '--model', alias] + (['--thinking', start] if start else [])
    banner = f"{model['name']}, context {model['contextWindow']}, max {model['maxTokens']} tokens"
    if start and model.get('reasoning'):
        banner += f', thinking {start} (/thinking to change)'
    return model, model_args, banner


def toplevel(repo):
    top = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--show-toplevel'], capture_output=True, text=True)
    if top.returncode:
        raise SystemExit(f'{repo} is not a git repository')
    return Path(top.stdout.strip())


def router_config(repo_name, allow_cloud):
    """Configuration for the router extension (agents/pi/extensions/router.ts) in REPO_NAME."""
    tracked = json.loads((ROOT / 'agents/pi/router.json').read_text())
    low = model_entry(tracked['low'])
    return {'provider': 'local-infra', 'low': tracked['low'], 'high': tracked['high'], 'repo': repo_name,
            'cloudAllowed': repo_name in tracked['cloud_repos'], 'confirm': not allow_cloud,
            'threshold': tracked['threshold'], 'contextWindow': low['contextWindow'], 'maxTokens': low['maxTokens'],
            'log': str(STATE / 'router-log.jsonl')}


def worktree(top, name):
    if subprocess.run(['git', '-C', str(top), 'status', '--porcelain'], capture_output=True, text=True).stdout.strip():
        print(f'note: uncommitted changes in {top} are not part of the worktree', file=sys.stderr)
    path = WORKTREES / f'{top.name}-{name}'
    subprocess.run(['git', '-C', str(top), 'worktree', 'add', '-b', f'agent/{name}', str(path)], check=True)
    return path


def runs_directory(state=None):
    return (state or STATE).with_name(Path(sessions.RUNS).name)


def repo_identity(repo):
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f'{repo} is not a git repository')
    return Path(result.stdout.rstrip('\n')).resolve()


def latest_session(state, repo, identifier=None):
    """Find a session within this Git repository, including its linked worktrees."""
    candidates = []
    runs = runs_directory(state).resolve()
    eligible_runs = {}
    repositories = {}
    for path in sessions.transcript_paths(state, runs) or ():
        if path.is_relative_to(runs):
            run = runs / path.relative_to(runs).parts[0]
            if run not in eligible_runs:
                try:
                    metadata = json.loads((run / 'launch.json').read_text())
                    eligible_runs[run] = (metadata['schema_version'] == 1 and metadata['id'] == run.name
                                          and metadata['git_common_dir'] == str(repo))
                except (OSError, ValueError, KeyError, TypeError):
                    eligible_runs[run] = False
            if not eligible_runs[run]:
                continue
        header = sessions.session_header(path)
        session_id = sessions.session_id(path, header)
        if identifier is not None and identifier != session_id:
            continue
        value = header.get('cwd')
        if not isinstance(value, str):
            continue
        cwd = Path(value)
        if not cwd.is_absolute() or not cwd.is_dir():
            continue
        try:
            cwd = cwd.resolve(strict=True)
            order = sessions.session_order(path, session_id)
        except (OSError, RuntimeError):
            continue
        if cwd not in repositories:
            try:
                repositories[cwd] = repo_identity(cwd)
            except (OSError, SystemExit):
                repositories[cwd] = None
        if repositories[cwd] == repo:
            candidates.append((order, path, cwd))
    if not candidates:
        if identifier is not None:
            raise SystemExit(f'no saved pi session with ID {identifier!r} for this repository')
        raise SystemExit('no saved pi sessions for this repository with an available worktree')
    _, path, cwd = max(candidates)
    return path, cwd


def code_key_name(alias, cloud_allowed):
    """Which gateway key this session carries (gateway/task_policy.py): the cloud one only where cloud is reachable."""
    return 'LITELLM_CODE_CLOUD_KEY' if alias == 'cloud-gpt-sol' or (alias == 'router' and cloud_allowed) else 'LITELLM_CODE_KEY'


def launch_config(args, directory, config, top):
    """Write model, router and settings files for one invocation."""
    env = {name: value for name, value in os.environ.items()
           if name not in ('LITELLM_MASTER_KEY', 'LITELLM_TASK_KEY', 'LITELLM_CODE_CLOUD_KEY', 'LITELLM_CODE_KEY',
                           'AGENTIAC_ROUTER')}
    env.update(PI_CODING_AGENT_DIR=str(directory), PI_OFFLINE='1', AGENTIAC_PI_MODEL=args.alias,
               AGENTIAC_PI_PID=str(os.getpid()), PATH=str(NODE.parent) + os.pathsep + os.environ.get('PATH', '/usr/bin:/bin'))
    cloud_allowed = False
    if args.alias == 'router':
        if args.thinking:
            raise SystemExit('the router picks the thinking level itself (agents/pi/extensions/router.ts); omit --thinking')
        router = router_config(top.name, args.allow_cloud)
        cloud_allowed = router['cloudAllowed']
        config['providers']['local-infra']['models'] = [model_entry(router['low']), model_entry(router['high'])]
        atomic_json(directory / 'router.json', router)
        env['AGENTIAC_ROUTER'] = str(directory / 'router.json')
        model_args = ['-e', str(CODE / 'agents/pi/extensions/router.ts'), '--provider', 'router', '--model', 'auto']
        cloud = ('without asking' if args.allow_cloud else 'after confirmation') if router['cloudAllowed'] else 'not allowed here'
        banner = f"router: {router['low']}, hard tasks -> {router['high']} ({cloud})"
    else:
        model, model_args, banner = single_model(args.alias, args.thinking)
        config['providers']['local-infra']['models'] = [model]
    try:
        env['LITELLM_CODE_KEY'] = read_key(ROOT / 'secrets/gateway.env', code_key_name(args.alias, cloud_allowed))
    except ValueError:
        raise SystemExit(f'secrets/gateway.env has no code key yet; run {cli_name()} ops deploy once')
    config['providers']['local-infra']['apiKey'] = '${LITELLM_CODE_KEY}'  # literal: the copy pi reads, not the tracked file
    if args.loop_guard:
        env['AGENTIAC_LOOP_GUARD_LOG'] = str(STATE / 'loop-guard-log.jsonl')
        model_args = ['-e', str(CODE / 'agents/pi/extensions/loop-guard.ts')] + model_args
        banner += ', loop guard on'
    models = config['providers']['local-infra']['models']
    block = compaction(models)
    write_settings(directory, block, inherit=STATE)
    # Always loaded, not a flag: a session that never compacts loses its whole context.
    env['AGENTIAC_COMPACTION_GUARD_LOG'] = str(STATE / 'compaction-guard-log.jsonl')
    model_args = ['-e', str(COMPACTION_GUARD)] + model_args
    model_args = ['--skill', str(SKILLS)] + model_args
    banner += f", compacts over {min(model['contextWindow'] for model in models) - block['reserveTokens']} tokens"
    atomic_json(directory / 'models.json', config)
    return env, model_args, banner


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--alias', default='local-coder',
                        help='gateway alias (default local-coder), local-any for the least busy worker, '
                             'or router for rule-based escalation')
    parser.add_argument('--allow-cloud', action='store_true',
                        help='router: escalate to the cloud model without asking (repository must be in agents/pi/router.json)')
    parser.add_argument('--in-place', action='store_true', help='work in REPO directly instead of a new worktree')
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument('--resume', action='store_true', help='resume the most recent saved pi session for REPO')
    resume.add_argument('--resume-id', metavar='ID', help='resume this exact pi session ID for REPO')
    parser.add_argument('--loop-guard', action='store_true',
                        help='load agents/pi/extensions/loop-guard.ts (stops repeated near-identical bash commands)')
    parser.add_argument('--thinking', choices=THINKING,
                        help="pi's starting thinking level (local-coder: the target's thinking_start, else off); "
                             '/thinking changes it when the model has a switch')
    parser.add_argument('pi_args', nargs=argparse.REMAINDER, help='extra pi arguments after --')
    args = parser.parse_args()
    extra = args.pi_args[1:] if args.pi_args[:1] == ['--'] else args.pi_args
    resuming = args.resume or args.resume_id is not None
    session_flags = {'--session', '--session-id', '--session-dir', '--fork',
                     '--resume', '-r', '--continue', '-c', '--no-session'}
    if resuming and any(arg.partition('=')[0] in session_flags for arg in extra):
        parser.error('--resume and --resume-id cannot be combined with pi session selection flags')

    os.umask(0o077)
    top = toplevel(args.repo.resolve()).resolve()
    repo = repo_identity(top)
    resumed = latest_session(STATE, repo, args.resume_id) if resuming else None
    config = json.loads((ROOT / 'agents/pi/models.json').read_text())
    if args.alias == 'local-any':
        from agentiac import declared
        args.alias = pick_local_alias([model['id'] for model in config['providers']['local-infra']['models']],
                                      declared.hosts(ROOT))

    identifier = uuid.uuid4().hex
    directory = runs_directory() / identifier
    directory.mkdir(mode=0o700, parents=True)
    # Preserve the existing router policy input on resume: the saved worktree name.
    launch_top = toplevel(resumed[1]) if resumed and args.alias == 'router' else top
    env, model_args, banner = launch_config(args, directory, config, launch_top)
    timestamp = datetime.datetime.now(datetime.timezone.utc)
    name = f'{timestamp:%Y%m%d-%H%M%S}-{identifier}'
    cwd = resumed[1] if resumed else args.repo.resolve() if args.in_place else worktree(top, name)
    pin = hashlib.sha256((CODE / 'agents/pi/package-lock.json').read_bytes()).hexdigest()
    atomic_json(directory / 'launch.json', {'schema_version': 1, 'id': identifier, 'created_at': timestamp.isoformat(),
                                           'pi_lock_sha256': pin, 'alias': args.alias, 'git_common_dir': str(repo),
                                           'repo': str(top), 'cwd': str(cwd)})
    if resumed:
        model_args += ['--session', str(resumed[0])]
    print(f'pi -> {banner} via {gateway().removeprefix("http://")}; working in {cwd}', file=sys.stderr)
    os.chdir(cwd)
    os.execve(str(NODE), [str(NODE), str(PI)] + model_args + extra, env)


if __name__ == '__main__':
    main()
