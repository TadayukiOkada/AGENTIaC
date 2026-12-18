#!/usr/bin/env python3
"""Rehearse a gateway change against a throwaway proxy before it goes near the live one.

The live gateway (loopback, the declared `gateway_port`) is the only place the real behaviour can be seen, and it is
also the thing a mistake would take down. This starts a fake worker and a second litellm proxy
that loads `gateway/gateway_callbacks.py` exactly as `agentiac-gateway.service` does - same
PYTHONPATH, same `AGENTIAC_ROUTES` mechanism, same callbacks wiring - and drives the cases
that matter through it: a normal call, a streamed call, and the three identity outcomes of T4.1
(matching, replaced, unreadable). Nothing here binds a live port or talks to a worker.

    .venv-gateway/bin/python scripts/gateway-rehearsal.py

Exits non-zero when a case is wrong, so it can gate a deploy. `make check` does not run it: it
starts a proxy and needs the gateway venv. The unit tests in tests/test_gateway_log.py and
tests/test_identity.py cover the same rules without a process; this covers the wiring around them.
"""
import argparse
import json
import re
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from agentiac import paths  # noqa: E402
ROOT = paths.root()
sys.path.insert(0, str(CODE / 'scripts'))
import route  # noqa: E402  # the node tables the deployed gateway loads (nodes.json, T3.3)
import yaml  # noqa: E402
SERVED = 'probe-served-model'
# a port NODE_KEY knows, so the callbacks find a key for it; 18106 is control-small, which is
# normally stopped, and the tunnels own every other one
DEFAULT_WORKER_PORT, DEFAULT_PROXY_PORT = 18106, 14199
STATE = {}
WORKER_KEY = 'rehearsal-managed-worker-key-fixture'


class Worker(BaseHTTPRequestHandler):
    """The three endpoints a front owes the gateway: models, status, completions."""

    def log_message(self, *a):
        pass

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/v1/models'):
            return self._json({'data': [{'id': SERVED}]})
        if self.path.startswith('/ondemand/status'):
            payload = {'state': 'loaded', 'idle_s': 3}
            if STATE['report_identity']:
                payload['identity'] = STATE['identity']
            if STATE.get('managed_fixture') and self.headers.get('Authorization') == 'Bearer ' + WORKER_KEY:
                payload['state'] = 'ready' if STATE['worker_ready'] else 'unloaded'
                payload['managed'] = {
                    'deploy_epoch': 'fixture-deploy', 'admission_epoch': STATE['worker_epoch'],
                    'closed': False, 'max_inflight': 1,
                    'requests': {'active': 0, 'uncertain': sum(r['state'] == 'uncertain'
                                                             for r in STATE['worker_receipts'].values())},
                    'receipt': STATE['worker_receipts'].get(self.path.partition('request_id=')[2]),
                }
                if STATE['worker_ready']:
                    payload.update(load_receipt_status='observed', load_receipt=STATE['load_receipt'])
            if (STATE.get('protocol_probe') and self.headers.get('Authorization') == 'Bearer rehearsal-worker-status'
                    and self.path.endswith('?request_id=' + STATE.get('request_id', ''))):
                payload['managed'] = {'admission_epoch': STATE['worker_epoch'],
                                      'receipt': STATE.get('worker_receipt')}
            return self._json(payload)
        self._json({'error': 'not found'}, 404)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get('content-length', 0)))
        if STATE.get('managed_fixture'):
            if not STATE['signed'](self.headers, self.path, raw):
                return self._json({'error': 'invalid worker ticket'}, 401)
            if self.path == '/ondemand/managed-warm':
                STATE['worker_ready'] = True
                return self._json({'state': 'ready'})
        request = json.loads(raw or b'{}')
        if STATE.get('protocol_probe'):
            return self.protocol(request)
        if request.get('stream'):
            self.send_response(200)
            self.send_header('content-type', 'text/event-stream')
            self.end_headers()
            # As OpenAI-compatible servers (llama.cpp and its forks) do: content chunks, then a final chunk
            # with an empty delta and finish_reason. LiteLLM 1.108+ treats a clean EOF without any
            # finish_reason as a truncated stream and returns an error instead of a short success.
            for delta, finish in (({'content': 'hel'}, None), ({'content': 'lo'}, None), ({}, 'stop')):
                chunk = {'id': '1', 'object': 'chat.completion.chunk', 'model': SERVED,
                         'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
                self.wfile.write((f'data: {json.dumps(chunk)}\n\n').encode())
                self.wfile.flush()
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
            return
        self._json({'id': '1', 'object': 'chat.completion', 'model': SERVED,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'hello there'},
                                 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 11, 'completion_tokens': 3, 'total_tokens': 14}})


    def protocol(self, request):
        STATE['worker_paths'].append(self.path)
        self.send_response(200)
        self.send_header('content-type', 'text/event-stream')
        self.end_headers()
        if self.path.endswith('/responses'):
            response = {'id': 'resp_test', 'object': 'response', 'model': SERVED, 'created_at': 1,
                        'status': 'completed', 'output': []}
            events = [{'type': 'response.created', 'response': dict(response, status='in_progress')},
                      {'type': 'response.completed', 'response': response}]
        elif self.path.endswith('/messages'):
            events = [{'type': 'message_start', 'message': {'id': 'msg_test', 'type': 'message', 'role': 'assistant',
                       'content': [], 'model': SERVED, 'usage': {'input_tokens': 1, 'output_tokens': 0}}},
                      {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
                       'usage': {'output_tokens': 1}},
                      {'type': 'message_stop'}]
        elif self.path.endswith('/chat/completions'):
            events = [{'id': '1', 'object': 'chat.completion.chunk', 'model': SERVED,
                       'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
                      for delta, finish in (({'content': 'probe'}, None), ({}, 'stop'))]
            events.append('[DONE]')
        else:
            events = [{'id': '1', 'object': 'text_completion', 'model': SERVED,
                       'choices': [{'index': 0, 'text': part, 'finish_reason': finish}]}
                      for part, finish in (('probe', None), ('', 'stop'))]
            events.append('[DONE]')
        if STATE.get('truncate'):
            events = events[:1]
        decoder = STATE['decoder'](self.path)
        for event in events:
            formatted = event if isinstance(event, str) else json.dumps(event)
            label = f"event: {event['type']}\n" if isinstance(event, dict) and 'type' in event else ''
            piece = (label + f'data: {formatted}\n\n').encode()
            self.wfile.write(piece)
            self.wfile.flush()
            decoder.feed(piece)
        terminal = decoder.complete()
        STATE['worker_terminal'].append(terminal)
        if STATE.get('managed_fixture'):
            request_id = self.headers['x-agentiac-request-id']
            STATE['worker_receipts'][request_id] = {
                'request_id': request_id, 'admission_epoch': STATE['worker_epoch'],
                'state': 'complete' if terminal else 'uncertain',
            }
        if self.headers.get('X-Rehearsal-Request') == STATE.get('request_id'):
            STATE['worker_receipt'] = {
                'request_id': STATE['request_id'], 'admission_epoch': STATE['worker_epoch'],
                'state': 'complete' if terminal else 'uncertain',
            }


CONFIG = """
model_list:
- model_name: {alias}
  litellm_params:
    model: openai/{served}
    api_base: {base}/v1
    api_key: os.environ/{key}
litellm_settings:
  telemetry: false
  set_verbose: false
  turn_off_message_logging: true
  callbacks: gateway_callbacks.metadata_logger
router_settings:
  num_retries: 0
  timeout: 60
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  custom_auth: gateway_callbacks.custom_auth
  custom_auth_run_common_checks: true
  disable_model_info_refresh: true
"""


def free(port):
    with socket.socket() as probe:
        return probe.connect_ex(('127.0.0.1', port)) != 0


def start_proxy(alias, base, key, declared, lines, port, workdir, managed=False):
    (workdir / 'config.yaml').write_text(CONFIG.format(alias=alias, served=SERVED, base=base, key=key))
    (workdir / 'routes.json').write_text(json.dumps({alias: [base, SERVED, declared]}))
    # the proxy checks with the generated node tables, as the deployed gateway does since M3
    nodes = route.node_tables(yaml.safe_load((ROOT / 'gateway/config.yaml').read_text()), route.inventory_hosts())
    (workdir / 'nodes.json').write_text(json.dumps(nodes, indent=2, sort_keys=True) + '\n')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(CODE / "gateway"), str(CODE / "src"))), AGENTIAC_ROUTES=str(workdir / 'routes.json'),
               AGENTIAC_NODES=str(workdir / 'nodes.json'),
               LITELLM_MASTER_KEY='rehearsal-master', LITELLM_TASK_KEY='rehearsal-task', DO_NOT_TRACK='1', LITELLM_TELEMETRY='False',
               LITELLM_CODE_KEY='rehearsal-code', LITELLM_CODE_CLOUD_KEY='rehearsal-code-cloud',
               LITELLM_LOCAL_MODEL_COST_MAP='True',
               **{name: 'rehearsal' for name in ('SPARK_API_KEY', 'CONTROL_API_KEY', 'ORIN1_API_KEY',
                                                  'ORIN2_API_KEY', 'STRATA_FRANK_API_KEY', 'STRATA_GENIE_API_KEY')})
    command = [str(CODE / '.venv-gateway/bin/litellm'), '--config', str(workdir / 'config.yaml'),
               '--host', '127.0.0.1', '--port', str(port), '--num_workers', '1']
    if managed:
        import shutil
        fixture = workdir / 'managed-fixture'
        (fixture / 'infra').mkdir(parents=True, exist_ok=True)
        (fixture / 'gateway').mkdir(exist_ok=True)
        shutil.copyfile(ROOT / 'gateway/local-coder.json', fixture / 'gateway/local-coder.json')
        policy = yaml.safe_load((CODE / 'examples/site/infra/serving.yml').read_text())
        policy['aliases'] = {alias: 'example-profile'}
        policy['profiles']['example-profile']['context'] = 4096
        # The rehearsal exposes only the explicit fixture alias, never any of the site's worker origins.
        (workdir / 'nodes.json').write_text(json.dumps({**nodes, 'routes': {}}))
        (fixture / 'infra/serving.yml').write_text(yaml.safe_dump(policy))
        (fixture / 'infra/serving-workers.yml').write_text(yaml.safe_dump({'example-endpoint': {
            'base': base, 'deploy_epoch': 'fixture-deploy', 'key_env': 'REHEARSAL_MANAGED_KEY'}}))
        (workdir / 'admission-epochs.json').unlink(missing_ok=True)
        env.update(AGENTIAC_ROOT=str(fixture), AGENTIAC_MANAGED_GATEWAY='1', REHEARSAL_MANAGED_KEY=WORKER_KEY)
        command = [str(CODE / '.venv-gateway/bin/python'), str(CODE / 'gateway/serving_ingress.py'),
                   '--config', str(workdir / 'config.yaml'), '--port', str(port)]
    proc = subprocess.Popen(command,
                            cwd=str(CODE / 'gateway'), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    threading.Thread(target=lambda: [lines.append(line.rstrip()) for line in proc.stdout], daemon=True).start()
    import httpx
    for _ in range(120):
        try:
            if httpx.get(f'http://127.0.0.1:{port}/health/liveliness', timeout=2).status_code == 200:
                return proc
        except Exception:
            time.sleep(1)
    raise RuntimeError('the throwaway proxy did not come up:\n' + '\n'.join(lines[-40:]))


def call(port, alias, key, stream):
    import httpx
    body = {'model': alias, 'messages': [{'role': 'user', 'content': 'the secret prompt text'}], 'stream': stream}
    response = httpx.post(f'http://127.0.0.1:{port}/v1/chat/completions', json=body,
                          headers={'Authorization': f'Bearer {key}'}, timeout=90)
    if stream and response.status_code == 200:
        text = ''.join(json.loads(line[6:])['choices'][0]['delta'].get('content', '')
                       for line in response.text.splitlines()
                       if line.startswith('data: ') and line != 'data: [DONE]')
        return response.status_code, text
    if response.status_code == 200:
        return response.status_code, response.json()['choices'][0]['message']['content']
    return response.status_code, response.text[:200]


def inference_lines(lines, since):
    return [json.loads(match.group(0)) for line in lines[since:]
            for match in [re.search(r'\{"event": "inference".*\}', line)] if match]


CASES = (
    ('a normal call is served and logged with host, alias and tokens',
     'match', False, 200, 'hello there'),
    ('a streamed call reports a time to first token',
     'match', True, 200, 'hello'),
    ('a front serving another manifest is refused',
     'replaced', False, 503, 'manifest_hash'),
    ('a front that reports no identity is compared nothing (a front older than T4.1)',
     'absent', False, 200, 'hello there'),
    ('a front that cannot read its manifest is refused, never passed',
     'unreadable', False, 503, 'manifest_hash'),
)


def probe_protocols(port, alias, key, worker_port, managed=False):
    """Capture paths and event types only. Keep prompts and responses out of the report."""
    import httpx
    sys.path.insert(0, str(CODE / 'gateway'))
    from serving_ingress import TerminalEvents, settle_reservation
    from agentiac.serving.capacity import Capacity, Request, Reservation
    from agentiac.serving.policy import Policy
    policy = Policy.parse(yaml.safe_load((CODE / 'examples/site/infra/serving.yml').read_text()))

    inputs = {
        'chat/completions': {'messages': [{'role': 'user', 'content': 'probe'}]},
        'messages': {'messages': [{'role': 'user', 'content': 'probe'}], 'max_tokens': 16},
        'responses': {'input': 'probe'},
        'completions': {'prompt': 'probe', 'max_tokens': 16},
    }
    STATE.update(protocol_probe=True, report_identity=True, decoder=TerminalEvents)
    complete = True
    try:
        if managed:
            direct = httpx.post(f'http://127.0.0.1:{port}/_agentiac/worker/{alias}/v1/chat/completions',
                                headers={'Authorization': f'Bearer {key}', 'X-AgentIaC-Bridge': 'fabricated'},
                                json={'model': alias}, timeout=5)
            complete = direct.status_code == 403 and not STATE['worker_ready']
            print(json.dumps({'check': 'direct bridge access', 'status': direct.status_code, 'ok': complete}))
        for protocol, fields in inputs.items():
            path = f'/v1/{protocol}'
            for fault in (False, True):
                request_id = 'rehearsal-' + protocol.replace('/', '-') + ('-truncated' if fault else '-normal')
                worker_epoch = STATE['worker_epoch'] if managed else 'rehearsal-worker-epoch'
                STATE.update(worker_paths=[], worker_terminal=[], truncate=fault, worker_receipt=None,
                             request_id=request_id, worker_epoch=worker_epoch)
                ledger = Capacity(policy)
                ledger.submit(Request(request_id, 'example', 'rehearsal', 'probe', 'probe',
                                      1, time.monotonic() + 60, 1, 1))
                reservation = ledger.reserve({'example-endpoint': worker_epoch})
                if not isinstance(reservation, Reservation):
                    raise RuntimeError('fixture reservation was not granted')
                body = {'model': alias, 'stream': True, **fields}
                if not managed:
                    body['extra_headers'] = {'X-Rehearsal-Request': request_id}
                response = httpx.post(f'http://127.0.0.1:{port}{path}',
                                      headers={'Authorization': f'Bearer {key}'}, timeout=25, json=body)
                events = TerminalEvents(path)
                events.feed(response.content)
                proven = (response.status_code == 200
                          and response.headers.get('content-type', '').startswith('text/event-stream')
                          and events.complete())
                worker = STATE['worker_terminal']
                if managed:
                    # The second request must fail while the actual dispatch holds the ambiguous slot.
                    if fault:
                        before = len(STATE['worker_paths'])
                        refused = httpx.post(f'http://127.0.0.1:{port}{path}', json=body,
                                             headers={'Authorization': f'Bearer {key}'}, timeout=10)
                        held = len(STATE['worker_paths']) == before and refused.status_code >= 400
                        for receipt in STATE['worker_receipts'].values():
                            if receipt['state'] == 'uncertain':
                                receipt['state'] = 'stopped'
                        STATE['worker_epoch'] = 'fixture-' + request_id
                        STATE['worker_ready'] = False
                    else:
                        held = False
                    settlement = 'uncertain' if held else 'complete'
                else:
                    status = httpx.get(f'http://127.0.0.1:{worker_port}/ondemand/status?request_id={request_id}',
                                       headers={'Authorization': 'Bearer rehearsal-worker-status'}, timeout=5)
                    status.raise_for_status()
                    settlement = settle_reservation(ledger, reservation, status.json()).state
                ok = (worker == [not fault] and settlement == ('uncertain' if fault else 'complete')
                      and (fault or proven))
                complete &= ok
                labels = [line[7:].strip() for line in response.text.splitlines()
                          if line.startswith('event: ') and re.fullmatch(r'[a-z_.]+', line[7:].strip())]
                data_events = []
                for line in response.text.splitlines():
                    if not line.startswith('data: '):
                        continue
                    if line == 'data: [DONE]':
                        data_events.append('done')
                        continue
                    try:
                        item = json.loads(line[6:])
                    except ValueError:
                        data_events.append('invalid-json')
                        continue
                    kind = item.get('type')
                    if isinstance(kind, str) and re.fullmatch(r'[a-z_.]+', kind):
                        data_events.append(kind)
                    elif item.get('error'):
                        data_events.append('error')
                    elif any(choice.get('finish_reason') is not None for choice in item.get('choices') or ()):
                        data_events.append('finish-reason')
                    else:
                        data_events.append('data')
                print(json.dumps({'events': labels, 'data_events': data_events, 'protocol': protocol, 'truncated': fault, 'status': response.status_code,
                                  'worker_paths': STATE['worker_paths'], 'worker_terminal': worker,
                                  'terminal': proven, 'reservation': settlement, 'ok': ok}))
    finally:
        STATE.update(protocol_probe=False, truncate=False)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--alias', default='rehearsal-control')
    parser.add_argument('--task-key', action='store_true', help='exercise the restricted task credential and denials')
    parser.add_argument('--code-key', action='store_true', help="exercise the daily agent's code credentials and denials")
    parser.add_argument('--managed', action='store_true', help='exercise the opt-in bridge against a signed dummy worker')
    parser.add_argument('--conformance', action='store_true', help='probe four streaming protocols and early EOF')
    parser.add_argument('--worker-port', type=int, default=DEFAULT_WORKER_PORT)
    parser.add_argument('--proxy-port', type=int, default=DEFAULT_PROXY_PORT)
    args = parser.parse_args()
    for port in (args.worker_port, args.proxy_port):
        if not free(port):
            print(f'FAIL  port {port} is already in use; refusing to sit on a live service')
            return 2

    alias, base, key = args.alias, f'http://127.0.0.1:{args.worker_port}', 'CONTROL_API_KEY'
    declared = {'backend_id': 'rehearsal-v1', 'manifest_hash': 'a' * 64, 'context': 131072}
    STATE.update(identity=dict(declared), report_identity=True)
    workdir = ROOT / 'artifacts/gateway-rehearsal'
    workdir.mkdir(parents=True, exist_ok=True)

    if args.managed:
        sys.path.insert(0, str(CODE / 'gateway'))
        from serving_ingress import _FRONT
        import hashlib
        import hmac
        from agentiac import load_receipt

        def signed(headers, path, raw):
            fields = {name: headers.get('x-agentiac-' + name, '').encode()
                      for name in ('request-id', 'expires', 'admission-epoch', 'deploy-epoch', 'body-sha256', 'signature')}
            digest = hashlib.sha256(raw).hexdigest().encode()
            want = _FRONT.managed_signature(WORKER_KEY.encode(), b'fixture-deploy',
                                            STATE['worker_epoch'].encode(), fields['request-id'],
                                            fields['expires'], path.encode(), digest)
            return (fields['admission-epoch'] == STATE['worker_epoch'].encode()
                    and fields['body-sha256'] == digest and hmac.compare_digest(want, fields['signature']))

        receipt = {name: 'a' * 64 for name in load_receipt.DIGEST_FIELDS}
        receipt.update(schema_version=1, backend_port=args.worker_port, pid=1, process_start_ticks=1,
                       context_per_request=131072, boot_id='fixture', endpoint_id='fixture',
                       claim_or_deploy_epoch='fixture-deploy', provenance=load_receipt.PROVENANCE,
                       readiness_at='2026-01-01T00:00:00+00:00')
        receipt['generation'] = load_receipt.generation(receipt)
        STATE.update(managed_fixture=True, worker_ready=False, worker_epoch='fixture-first',
                     worker_receipts={}, signed=signed, load_receipt=receipt)
    server = HTTPServer(('127.0.0.1', args.worker_port), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    lines, failures = [], []
    proc = start_proxy(alias, base, key, declared, lines, args.proxy_port, workdir, args.managed)
    try:
        if args.conformance or args.managed:
            key = 'rehearsal-task' if args.task_key else 'rehearsal-code' if args.code_key else 'rehearsal-master'
            return 0 if probe_protocols(args.proxy_port, alias, key, args.worker_port, args.managed) else 1
        for name, identity, stream, want_status, want_text in CASES:
            STATE['report_identity'] = identity != 'absent'
            STATE['identity'] = ({'error': 'manifest unreadable: Permission denied'} if identity == 'unreadable'
                                 else dict(declared, manifest_hash='b' * 64) if identity == 'replaced'
                                 else dict(declared))
            mark = len(lines)
            status, text = call(args.proxy_port, alias, 'rehearsal-task' if args.task_key else 'rehearsal-code' if args.code_key else 'rehearsal-master', stream)
            time.sleep(1.0)  # the log line is written by the proxy process, not by this one
            logged = inference_lines(lines, mark)
            ok = status == want_status and want_text in text
            if stream and ok:
                ok = bool(logged) and logged[0].get('ttft_s') is not None
            if identity == 'match' and ok:
                ok = bool(logged) and logged[0].get('node') == 'control' and logged[0].get('alias') == alias
            print(f'{"ok  " if ok else "FAIL"} {name}')
            print(f'       http {status} (want {want_status}), reply {text[:48]!r}')
            for record in logged:
                print(f'       log {json.dumps(record, sort_keys=True)}')
            if not ok:
                failures.append(name)
        if args.task_key:
            import httpx
            denied = httpx.get(f'http://127.0.0.1:{args.proxy_port}/v1/models',
                               headers={'Authorization': 'Bearer rehearsal-task'}, timeout=20)
            ok = denied.status_code == 403
            print(f'{"ok  " if ok else "FAIL"} task key refuses metadata/admin access ({denied.status_code})')
            if not ok:
                failures.append('task key metadata refusal')
            status, _ = call(args.proxy_port, 'cloud-gpt-sol', 'rehearsal-task', False)
            ok = status == 403
            print(f'{"ok  " if ok else "FAIL"} task key refuses cloud alias ({status})')
            if not ok:
                failures.append('task key cloud refusal')
        if args.code_key:
            import httpx
            denied = httpx.get(f'http://127.0.0.1:{args.proxy_port}/v1/models',
                               headers={'Authorization': 'Bearer rehearsal-code'}, timeout=20)
            ok = denied.status_code == 403
            print(f'{"ok  " if ok else "FAIL"} code key refuses metadata/admin access ({denied.status_code})')
            if not ok:
                failures.append('code key metadata refusal')
            status, _ = call(args.proxy_port, 'cloud-gpt-sol', 'rehearsal-code', False)
            ok = status == 403
            print(f'{"ok  " if ok else "FAIL"} code key refuses cloud alias ({status})')
            if not ok:
                failures.append('code key cloud refusal')
            # The shared cloud key is retired. Scoped grants are covered by the policy tests.
            status, _ = call(args.proxy_port, 'cloud-gpt-sol', 'rehearsal-code-cloud', False)
            ok = status == 403
            print(f'{"ok  " if ok else "FAIL"} retired shared cloud credential is denied ({status})')
            if not ok:
                failures.append('retired shared cloud credential denial')
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        server.shutdown()
        server.server_close()
    total = len(CASES) + (2 if args.task_key else 0) + (3 if args.code_key else 0)
    print(f'\n{total - len(failures)}/{total} cases passed'
          + (f'; failed: {", ".join(failures)}' if failures else ''))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
