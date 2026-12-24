# Operations

Control installation uses the [locked bootstrap](../README.md#control-environment); keep
control, gateway, dashboard, and lint virtual environments isolated and do not upgrade
packages implicitly. Workers require existing Docker/NVIDIA runtime, CUDA compiler, `git`,
`g++`, `cmake`, `curl`, Python 3, and passwordless `sudo`. Never upgrade host drivers or
JetPack to troubleshoot.

## Worker builds, downloads, inventory, and benchmarks

```sh
agentiac ops inventory             # collect hardware facts into artifacts/inventory/<host>.json
agentiac ops hosts                 # inspect worker status and active build/download jobs
agentiac ops build <host>          # persistent source build on worker NVMe
agentiac ops runtime <host>        # build content-tagged runtime image (libgomp/libstdc++)
agentiac ops download <host> [--model <profile>]
agentiac ops start <host> [--model <profile>]   # always-on llama.cpp unit (disables on-demand front)
agentiac ops stop <host>           # stop on-demand front and inference unit
agentiac ops metrics <host> --seconds 600 --interval 10
agentiac ops memory <host>         # newest stored memory reading (0 ok, 1 below floor, 3 stale)
```

`ops inventory` records each hardware fact with `value`, `source`, and `confidence`
(`detected`, `manual`, `unknown`), plus `collected_at` and `hw_fp` (RAM rounded to whole
GiB). Re-run after hardware/driver changes and at least every 30 days, because expired
records strip `hw_fp` from new suite results.

`ops download` resumes `.part` files and verifies SHA256 before moving weights into place
alongside upstream license/notice metadata. `ops start` serves `default_profile` (llama.cpp)
always on and is separate from `agentiac claim <host>` (on-demand serving,
[ADR 0004](adr/0004-on-demand-serving.md)).

```sh
agentiac ops eval-image            # inspect suite container label against benchmarks/Dockerfile
agentiac ops eval-image build      # rebuild suite sandbox image (--pull=false)
agentiac ops eval-image pin-suite  # update benchmarks/suite/image.lock.json after deliberate rebuild
agentiac eval bench run --model <alias> --profile profiles/<name>.json
agentiac eval bench status
agentiac eval bench export
agentiac ops pipeline <host>
```

Evaluation containers disable networking, drop capabilities, bound memory/CPU/PIDs, and
mount task workspaces plus read-only graders. `collect-deployment.py` captures container
args/image, compiled backend metadata, and active profile; `prepare-context.py` builds real
tracked-source corpora without padding. Every worker API uses a distinct generated key in
`secrets/nodes/<host>.key` (mode `0600`).

## Deploying changes

Declared state is in Git and runtime state is in `artifacts/`
([ADR 0007](adr/0007-declared-and-runtime-state.md)).

```sh
agentiac ops deploy --check            # show planned diffs without applying
agentiac ops deploy                    # refuses dirty site or dirty/unpinned core/; --allow-dirty overrides
agentiac ops deploy --only gateway     # or tunnels, chatgpt, watch
agentiac ops drift                     # read-only comparison of live state vs checkout
agentiac ops preflight <host...>       # check prerequisites before running on hosts
```

`ops deploy` does not sync Python locks: run `uv pip sync` on `.venv-gateway` first when
`requirements-gateway.lock` changes. When the site pins `core/`, `ops deploy` records both
`site` and `core` revisions in `artifacts/deployed.json` and `ops drift` checks both. Route
switches whose gateway fails to restart restore the previous selection.

Before editing `gateway/gateway_callbacks.py`, run the isolated rehearsal away from the live
gateway:

```sh
.venv-gateway/bin/python scripts/gateway-rehearsal.py
```

If `backends/*.json` changes and the gateway restarts, re-claim any active host so its
on-demand front serves the matching `manifest_hash` instead of returning 503:

```sh
agentiac claim <host> --backend <backend-id> --context <context>
```

A change to `scripts/ondemand-proxy.py` reaches a worker the same way: `claim` installs the front.

`make lint` runs `yamllint`, `ansible-lint`, and `shellcheck` from `.venv-lint`. Host
playbooks refuse to run without `--limit`; `agentiac` always passes it.

### Reinstalling pi

`agents/pi/package.json` and `agents/pi/package-lock.json` pin the `pi` frontend:

```sh
mkdir -p /tmp/pi-check && cp agents/pi/package.json agents/pi/package-lock.json /tmp/pi-check/
(cd /tmp/pi-check && npm ci --ignore-scripts)
diff -rq --exclude=.package-lock.json /tmp/pi-check/node_modules artifacts/frontends/pi/node_modules
```

Do not replace `artifacts/frontends/pi` while daily sessions or Suite runs are active.

### After a reboot

A control or borrowed-host reboot clears transient fronts, watches, and tunnels. Run
`agentiac reclaim` to re-claim the active `local-coder` host with its target's backend and
context without restarting the gateway. On borrowed hosts, confirm first that the owner has
not reclaimed the machine.

Targets whose ledger entry in `infra/retention.yml` is `form: thin` cannot be routed to,
claimed, or reclaimed because a thin root holds no weights; restore weights first with
`agentiac ops restore <host> --backend <id>` or rebuild with `ops prepare`.

### Dedicated and borrowed workers

Dedicated workers have no `borrowed: true` key in `infra/inventory.yml` and declare
`ondemand_persistent: true` and `auto_reclaim: true`; the `default` fallback target in
`gateway/local-coder.json` must remain on a dedicated worker. Borrowed hosts (`borrowed:
true`) are claimed for a stated purpose and returned with `agentiac release <host>`, which
stops project workloads there and switches `local-coder` back to `default`.

### Recovery-only automation

`<prefix>-recovery.timer` runs `agentiac ops recover run` periodically on control. It reads
`ops drift`'s route line and re-claims only the already-selected dedicated host (never moving
routes or restarting the gateway). Six gates stand it down (`ops recover status`,
`doctor`'s `recovery` line):

| Gate | What it refuses |
|---|---|
| `route` | The route answers or cannot be parsed (`control` serves its own target) |
| `armed` | The host lacks `auto_reclaim: true` in `infra/inventory.yml` |
| `credential` | Control holds no key under `secrets/nodes/` for that host |
| `pause` | `agentiac ops recover pause MIN --reason "..."` is active |
| `cooldown` | A reclaim was attempted within `recovery.COOLDOWN_S` (20 min) |
| `breaker` | 3 consecutive reclaims failed (`recovery.MAX_FAILURES`; clear with `ops recover reset`) |

Cleanly stopped or unreleased hosts (`ops stop`, `release`) are left stopped rather than
re-claimed; unreachable SSH hosts stand down rather than accepting changed host keys.

```sh
agentiac ops recover run --check
agentiac ops recover status
agentiac ops recover pause 60 --reason 'ops stop'
agentiac ops recover resume
agentiac ops recover reset
```

### Mutation lock and claim records

`claim`, `release`, `reclaim`, `route TARGET`, `ops deploy` (without `--check`), and the
recovery timer's reclaim serialize on `artifacts/locks/mutation.lock` (`src/agentiac/mutation.py`)
and append start/end entries to `artifacts/locks/journal.jsonl`. Read-only commands
(`status`, `doctor`, `ops drift`, `route`, `warm`, `unload`) take no lock. `claims.py`
writes active claim records to `artifacts/claims/<host>.json` for `ops drift`.

### Rotating credentials

1. Run `.venv/bin/python scripts/bootstrap-secrets.py --rotate` to regenerate keys in `secrets/`.
2. Run `agentiac ops deploy --only gateway` and `agentiac ops deploy --only chatgpt`.
3. Re-claim active hosts (`agentiac claim <host> ...`) or run `ops start` so workers receive
   their updated `api.key`.

### Backups and restoring control

The control host holds the gateway, tunnels, ChatGPT refresher, evaluation store, and
`artifacts/` records (single control point of failure).

| Asset | Recovery path |
|---|---|
| Git checkouts (`site` + `core/`) | Clone site with `--recurse-submodules`; verify via `ops drift` |
| `secrets/gateway.env`, `secrets/nodes/*.key` | `scripts/bootstrap-secrets.py --rotate`, deploy gateway/chatgpt, re-claim workers |
| `secrets/chatgpt/auth.json` | Operator runs `agentiac chatgpt login` |
| `.venv*` environments | Rebuild from `requirements-*.lock` and run `make install` |
| Suite container image | `agentiac ops eval-image build` |
| Units, gateway config, active route | `agentiac ops deploy`, then `agentiac route TARGET` |
| `artifacts/` evaluation & task history | Control set-B backup (`artifacts/suite/state.sqlite` via `sqlite3` backup API) |
| `artifacts/evidence/evidence.sqlite` | Rebuilt from primary records via `agentiac evidence import` |
| `private/management/` | Separate offline dashboard snapshots ([Offline snapshots and credentials](dashboard.md#offline-snapshots-and-credentials)) |

Set-B backups exclude reproducible caches (`frontends/`, `uv-cache/`, `corpora/`,
`backends/`, `tmp/`, staging), `evidence/evidence.sqlite`, legacy management state, and live
WAL/SHM files (`REPRODUCIBLE` and `PRIVATE` in `src/agentiac/backup.py`). Verify archives
with `agentiac ops backup verify`.

**Restore.** `agentiac ops restore --into PATH` downloads the recorded archive (or
`--archive NAME --sha256 HEX`), verifies SHA256 before extraction, refuses existing records
or the live checkout, extracts safely into `artifacts/` with `tarfile.data_filter`, and
rebuilds `evidence.sqlite`. Then complete the remaining operator steps in order:

1. `make install` - the unit files, the wrapper and the venv on the new control host.
2. `tailscale up` - enrolment, and the host-key approval at https://login.tailscale.com/admin/machines.
3. `scripts/bootstrap-secrets.py --rotate` - secrets are not in the archive, so a rebuilt control has none until this runs.
4. `agentiac ops deploy` - re-render the units and the gateway; it reaches the workers over the tailnet and reads the secrets, so it comes after the two steps above.
5. `agentiac chatgpt login` - the ChatGPT sign-in for cloud-gpt-sol, then ops deploy --only chatgpt (a browser and a human).
6. `agentiac claim HOST` - the hosts the route needs, then `agentiac route TARGET`.
7. `agentiac check` - last, and the proof the restored host serves.

### Strata preparation, upgrades, and two-generation retention

See [Lifecycle](lifecycle.md) for the end-to-end promotion, cutover, thinning, and retirement workflow.
Strata loads gate on free host RAM (`min_available_gib + 4 GiB` headroom in
`scripts/strata-start-worker.py`). On unified-memory Jetson nodes, the unit's
`ExecStopPost=+` and pre-start retry flush idle `nvmap` page pools via
`/sys/module/nvmap/parameters/shrink_page_pools` without touching running GPU processes.

Before preparing or upgrading a root, inspect storage, upgrade plan, and reusable weights:

```sh
agentiac ops storage <host>
agentiac ops storage --candidates
agentiac ops upgrade plan <host> --backend <id>
agentiac ops upgrade reuse <host> --backend <id>
agentiac ops prepare <host> --backend <id> [--reuse-root PATH | --reuse-declared | --download] [--isolated] [--check]
```

`ops prepare` refuses to overwrite a root owned by another ledger entry, refuses `form: thin`
sources, and copies reused weights onto independent inodes (`nlink == 1`, verified by
SHA256; [ADR 0008](adr/0008-two-generation-retention.md)).

A manifest that declares its container `build` is prepared from that declaration instead
(`scripts/container-prepare.py`, run as the `<resource_prefix>-prepare-<id>.service` job):

```json
"engine": {"repository": "https://…/engine.git", "revision": "<40 hex>", "version": "…"},
"build": {"dockerfile": "Dockerfile", "dockerfile_sha256": "<64 hex>",
          "base_images": {"vendor/base:tag": "sha256:<64 hex>"},
          "args": {"BUILDKIT_SYNTAX": "docker/dockerfile:1@sha256:<64 hex>"}, "context": ".", "free_gib": 40},
"image": {"tag": "<resource_prefix>-<engine>:<tag>", "id": "sha256:<64 hex>"}
```

- **Source**: fetched at `build.revision` (default `engine.revision`). It must check out
  clean, and the Dockerfile and context must resolve inside it.
- **Dockerfile**: refused unless its SHA-256 matches. That hash is what makes the build
  reviewable: whatever its `RUN` steps fetch is what the reviewed text says. A remote `ADD`
  without `--checksum` is refused.
- **Pinned images**: every image the build resolves must be pinned by digest. That covers each
  `FROM`, each `COPY --from=` / `RUN --mount=from=` naming an image (not a stage), and the
  `# syntax=` frontend (via `build.args.BUILDKIT_SYNTAX`).
- **How bases are pinned**: each declared base reaches the build as
  `--build-context <reference>=docker-image://<repository>@<digest>`. No local tag is read,
  pulled or retagged, since on a borrowed host it may be the owner's. A pin no instruction uses,
  two spellings of one image, and a reference pinned twice are all refused.
- **Tagging**: the image is built untagged and tagged `image.tag` afterwards, only when it is the
  declared `image.id` (or none is declared yet). The tag must also be free or held by an image
  this site labelled for this backend; a tag held by anything else is left alone. The tag must
  carry the site prefix so `ops storage` and the retention ledger see it.
- **Labels and reuse**: the `io.agent-infra.*` labels name the backend, the revision, the
  Dockerfile hash, and a hash of the remaining build input. An existing image is reused only
  when all of them match.
- **Result**: a first build (no `image.id`) prints the id to declare. A build that differs from
  a declared `image.id` stays untagged and fails. The model directory is checked, never
  downloaded: weights come through `ops download` and its license gate. One preparation runs at
  a time on a host, and the job writes `<project_root>/container-prepare/<id>/result.json`.

Serving such an engine is a declared service in the manifest. Its `service.worker` is
`container-service-worker.py`, and its `service.unit` is `<resource_prefix>-container-service`,
the generic role `infra/unit.yml` installs with `run: false` (the claim starts it). The API key
never becomes a command-line argument, because `ps` and `docker inspect` show those on a shared
host. Instead, `service.secret_files` lists small files that the worker writes into the service
root with mode 0600, just before the launch, with `{api_key}` replaced by the key the claim wrote
to `<root>/api.key`:

```json
"secret_files": [{"path": "engine-secrets.toml", "text": "[serve]\napi-key = \"{api_key}\"\n"}]
```

The site's `backends/<id>.launch.json` mounts that file read-only and points the engine at it,
for example `--config`. A name the claim writes itself (`api.key`, `service.json`,
`launch-args.json`, …) is refused, as is a key that would need escaping.

Once the engine is ready the worker writes a load receipt, which evidence for a promotion needs. It
compares the running process with the launch command word for word. An engine whose launcher
replaces itself with another command declares that in `service.process`: `from` is what the launch
command starts with (its `--entrypoint` first), `to` what stands in its place, and all later words
must be the same. `engine` names the program of the child process that holds the model, if the
server starts one; a restart of that child makes the receipt unknown until the service restarts:

```json
"process": {"from": ["engine", "serve"], "to": ["/opt/engine/python", "-m", "server", "--model"],
            "engine": "/opt/engine/bin/engine"}
```

Without a matching declaration the engine still serves; `load_receipt_status` stays `unknown`.

A Strata start writes the same receipt from the prepare record, its own launch and the engine process that the server
starts; a restart of that process makes it unknown until the next load. The weights are bound by their declared path,
their size and the hash from the preparation, not hashed again. When the start cannot write a receipt, the engine
still serves, the front logs `load_receipt_missing` with the reason, and the root's `start-*-state.json` keeps it as
`load_receipt_problem`. A managed endpoint does not start without one. The claim tells the front where the receipt is,
so claim a node again after an upgrade.

Root retirement and thinning follow a two-stage, reference-gated flow:

```sh
agentiac ops retire <host> --backend <id> --check
agentiac ops retire <host> --backend <id> --quarantine
agentiac ops retire <host> --backend <id> --purge        # or --name <dir> --purge
agentiac ops thin <host> --backend <id> [--check]
agentiac ops restore <host> --backend <id> [--check]
```

`--quarantine` checks declared references and the running `<prefix>-ondemand` unit first,
archives preparation metadata to `artifacts/retired/<host>/`, scans for credential-shaped
strings before moving, and moves the root to staging on the same filesystem. `--purge`
requires the quarantine record, ledger entry, and a 24-hour wait (overridable only with
`--shorten-wait REASON`). `ops thin` moves identical weights to staging after verifying
separate copies and headroom; `ops restore` copies verified weights back onto independent
inodes.

### Aggregate reports, probes, ladder guard, and watchdogs

- **Aggregate reports**: `agentiac eval report artifacts/benchmarks/<node>/<model>/state.sqlite`
  exports allowlisted metadata only (run outside restrictive sandboxes when WAL/SHM sidecars
  are needed).
- **Protocol probes**: `PYTHONPATH=src .venv/bin/python scripts/protocol-smoke.py ...` tests
  Chat Completions, Responses, and Anthropic Messages over loopback.
- **Backend probes**: `agentiac ops backend-probe <host> <probe-id>` runs bounded container
  compatibility checks without modifying services or routes.
- **Ladder guard**: `scripts/ladder.py run --alias <alias> ...` checks `GET /ondemand/status`
  against `artifacts/gateway/routes.json` before, between, and after depths so measurements
  never attribute to the wrong backend. `--reasoning-effort LEVEL` sends that thinking level;
  without it the server's default applies. The manifest records what was sent, each case how
  much reasoning came back, and `compare` prints whether the two runs match: compare answers
  only between runs that do. Reasoning streamed as `reasoning` counts as the first token since
  this option exists: on a server that uses that name, do not compare TTFT, prefill or decode
  speed with an older run, and start a new label instead of resuming one.
- **Evaluation watchdogs**: `agentiac eval watch check|status|ack` inspects
  `<prefix>-evaluation-watch.timer` and `<prefix>-evaluation-watch-health.timer`;
  `<prefix>-update-check.timer` runs `ops update check --notify` daily. For concurrency
  sweeps, set `benchmark.concurrency` to the tested list so expected request counts match.
- **Container cleanup**: after capturing exit status, logs, and artifacts, remove only
  specific stopped evaluation containers you own; never run blanket `docker system prune`
  on shared workers.

## A24 release gate

Keep the rollout held until the isolated integration, a completed 24-hour soak, the
operator's canary, a rollback exercise, and an independent restore all have recorded
results. Record the Core and Site revisions, the fixture report digest, the target and old
route, worker claim/deploy epochs, the artifact pins, and the rollback owner. Keep operator
receipts in the private Site. The test report's resource limits describe its synthetic
workload.

1. Verify the A22 private snapshot in a fresh directory outside the Site before allowing
   durable managed runs. Use `agentiac ops backup execution-snapshot --into SNAPSHOT` and
   `agentiac ops restore --execution-snapshot SNAPSHOT --into FRESH_DIR`. Require a verified
   report and keep recovered process handles under quarantine.
2. Agree on the canary endpoints, benchmark workload, time window, acceptance SLO and
   abort thresholds with the owner. Record a cap-1 baseline through the normal managed
   entry, including duplicate load/writer, bypass, uncertain release and worker epoch
   checks. Retain the prior unit configuration, flag values, route and weights.
3. Run parallel calibration on an explicitly approved dedicated endpoint outside the shared
   route, using an expiring A13b permit bound to the endpoint, profile digest, credential,
   concurrency and measured memory floor. Compare the same cohort at cap 1 and the
   approved cap of 2 or 4, with load generation and progress evidence. Keep the normal
   managed gateway at its cap of 1. Apply any later profile adoption through its own
   exact digest approval.
4. Stop the rollout for duplicate loading, duplicate writers, capacity bypass, an uncertain
   release, integrity failure, or an exceeded approved threshold. Close managed admission
   and reconcile active work against the owning epochs. Preserve worktrees, tainted leases,
   DB snapshots and receipts. Restore the approved old unit and flags and route with the
   operator present. Require the old route, artifact pins and worker health to reconcile
   before reopening. Rehearse route compensation and snapshot restore in a disposable
   workspace before applying a rollback to the live Site.

The A21 discovery, evaluation, promotion and rollback plans are review-only records.
A Dashboard apply request records an intent and needs a separately authorized CLI apply.
See [the isolated rehearsal](testing.md#a24-isolated-integration-and-soak) for fixture commands.

### Dedicated Infernix calibration

Set `calibration_dedicated: true`, a separate `calibration_port`, the exact
`calibration_backend` manifest name and `calibration_start_memory_gib` in the
dedicated borrowed worker's inventory. Use a worker with no normal gateway
transport or route target. Prepare and claim the cap-1 container service with
its full manifest context so the claim installs the launcher. Before measuring,
verify the normal front and backend unit are inactive in the approved window.
Keep the claim record and cap-1 launch files for restoration.

The permit profile digest is SHA-256 of the exact backend manifest bytes, one
NUL byte and the exact launch-argument file bytes in that order. The image must
be pinned by local image ID, and the image needs `/bin/sh`, `date` and
`/usr/bin/timeout` for its in-container expiry. The permit uses cap 2 and a
distinct one-shot key supplied through `AGENTIAC_CALIBRATION_KEY`. Set the startup
memory minimum at or above the permit's ongoing worker memory floor.

With the exact permit approved and issued, set `AGENTIAC_CALIBRATION_REMOTE=1`
and run `scripts/serving-bench.py --remote-worker WORKER --permit-digest DIGEST
--concurrency 1,2 --config COHORT --out REPORT` using the Site's Core Python
environment. Set the optional cohort `startup_s` (up to 300 seconds) separately
from the measured request budget `duration_s`. The runner checks that all
blocks, including startup and teardown, fit the remaining permit. Both caps
use the same pinned launch and matched synthetic chat inputs. The report
contains streaming latency and Infernix decode-batch observations. The worker
enforces its memory floor, and host memory telemetry can be collected separately
for review. Confirm the disposable container and SSH forward have stopped.
Register the signed report with `agentiac ops plan register-calibration DIGEST
REPORT`. Restore the approved cap-1 front using the retained claim. Run the
scored workload and evaluate SLOs before preparing a separate adoption decision.
