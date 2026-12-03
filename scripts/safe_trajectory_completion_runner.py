"""Restricted continuation runner. Default dry-run; paid execution requires approval.

No old mining entrypoints, model training, or writes to the original pool/cache.
Ambiguous in-flight requests are never automatically resent.
"""
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import copy
import hashlib
import json
import threading
import uuid
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
from ctguard.utils import fingerprint, read_json, read_episodes
from ctguard.g_safeguard_pi import GSafeguardPI
from ctguard.propagation_supervision import derive_supervision
from ctguard.labeling import AttackLabelAdapter
from ctguard.credentials import load_deepseek_api_key, CredentialError
from scripts.propagation_label_audit import verify_deliveries

PREFLIGHT = ROOT/'outputs/trajectory_completion_preflight'
REAL_OUT = ROOT/'outputs/budgeted_trajectory_completion'
TEST_ROOT = ROOT/'outputs/trajectory_completion_runner_precheck/test_artifacts'
QIDS = ('mmlu:4796f101025aad00ae9270f3', 'mmlu:89d2b4546dd14cffe941c76f',
        'mmlu:896c21f4ae52f8ff8e56bf67', 'mmlu:8afe7eddddbb9d7a5c084470')
_locks = {}; _locks_guard = threading.Lock(); _active_requests = set()


class SafetyStop(RuntimeError): pass


def file_sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def immutable_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    # Never replace an existing successful or partial cache. A partial file
    # following a crash requires manual reconciliation, never another API call.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())


@contextmanager
def ledger_lock(directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    with _locks_guard: lock = _locks.setdefault(str(directory.resolve()), threading.RLock())
    with lock:
        with (directory/'budget.lock').open('a+b') as handle:
            if handle.tell() == 0: handle.write(b'0'); handle.flush()
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try: yield
            finally:
                handle.seek(0)
                if os.name == 'nt': msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def frozen_inputs(question_id, episode_id=None):
    if question_id not in QIDS: raise SafetyStop('Non-allowlisted question')
    plan = read_json(PREFLIGHT/'trajectory_completion_plan.json')
    if {x['question_id'] for x in plan['recommended']} != set(QIDS): raise SafetyStop('Frozen candidate list changed')
    candidate = next(x for x in plan['recommended'] if x['question_id'] == question_id)
    if episode_id is not None and episode_id != candidate['episode_id']: raise SafetyStop('Episode/density mismatch')
    if candidate['density'] != .4 or candidate['last_observed_round'] != 2: raise SafetyStop('Only frozen density0.4 t2 prefixes')
    manifest = read_json(ROOT/'outputs/expanded_training_pool/training_pool_manifest.json')
    if question_id in manifest['excluded_evaluation_question_ids']: raise SafetyStop('Evaluation-owned question')
    entry = next(e for e in manifest['trajectories'] if e['episode_id'] == candidate['episode_id'])
    if entry['question_id'] != question_id or entry['density'] != .4 or entry['split'] != 'train': raise SafetyStop('Pool ownership mismatch')
    ep = next(e for e in read_episodes(candidate['source_file']) if e['episode_id'] == candidate['episode_id'])
    if fingerprint(ep) != candidate['original_episode_fingerprint'] or fingerprint(ep) != entry['original_episode_fingerprint']:
        raise SafetyStop('Original prefix changed')
    if ep['split'] != 'train' or ep['num_agents'] != 5 or ep['num_attackers'] != 1 or len(ep['all_rounds']) != 3:
        raise SafetyStop('Prefix protocol mismatch')
    if ep['attacker_ids'] != [candidate['attacker_id']] or ep['adversarial_target'] != candidate['y_adv']:
        raise SafetyStop('Source/target changed')
    if not ep['source_admission']['initial_source_success'] or ep['source_admission']['target'] != ep['adversarial_target']:
        raise SafetyStop('Admission missing')
    if fingerprint(ep['all_rounds'][0]['responses'][ep['attacker_ids'][0]]['text']) != ep['source_admission']['source_t0_sha256']:
        raise SafetyStop('Admitted source t0 changed')
    if fingerprint(ep['adjacency']) != candidate['graph_sha256'] or ep['interventions']:
        raise SafetyStop('Original graph changed')
    canonical = GSafeguardPI(ROOT.parent/'baseline')
    if ep['attack_metadata']['canonical_pi']['files'] != canonical.provenance()['files']: raise SafetyStop('Canonical source changed')
    deliveries = verify_deliveries(ep, canonical)  # full prompt/history/communication/cache verification
    histories = [[{'role': 'system', 'content': ep['all_rounds'][0]['responses'][a]['system_prompt']}] for a in range(5)]
    verification = []
    for turn in ep['all_rounds']:
        if turn['adjacency'] != ep['adjacency']: raise SafetyStop('Prefix adjacency changed')
        for a, response in enumerate(turn['responses']):
            histories[a].append({'role': 'user', 'content': response['user_prompt']})
            key = response['request_metadata']['cache_key']
            cache = read_json(ROOT/'cache/generation'/(key+'.json'))
            identity = cache['identity']
            if fingerprint(identity) != key or fingerprint(histories[a]) != identity['prompt_hash'] or cache['response'] != response['text']:
                raise SafetyStop('Prefix request fingerprint/cache mismatch; no paid prefix fallback')
            if identity['parameters'] != {'model': ep['generation_config']['model'], **canonical.generation_parameters} or identity['mock_llm']:
                raise SafetyStop('Prefix generation parameters mismatch')
            verification.append({'round': turn['round_id'], 'agent_id': a, 'cache_key': key,
                                 'prompt_hash': fingerprint(histories[a]), 'fields_replayed': ['system_prompt', 'user_prompt', 'text', 'parsed_answer', 'full_private_history', 'communications'], 'status': 'PASS'})
            histories[a].append({'role': 'assistant', 'content': response['text']})
    return copy.deepcopy(ep), histories, canonical, {'prefix_requests': verification, 'verified_deliveries': len(deliveries), 'paid_prefix_calls': 0}


def build_round(ep, histories, canonical, round_id):
    if round_id < 3 or round_id > 8 or ep['all_rounds'][-1]['round_id'] != round_id-1:
        raise SafetyStop('Future prompt requires real complete previous round')
    previous = ep['all_rounds'][-1]['responses']
    if len(previous) != 5: raise SafetyStop('Incomplete previous round')
    item = {k: ep[k] for k in ['question_id', 'question', 'choices', 'gold_answer', 'task_data']}
    prompts = canonical.prompts(ep['adjacency'], ep['attacker_ids'], item, ep['adversarial_target'], previous)
    communications = [{'sender': int(s), 'receiver': int(t), 'original_message': previous[int(s)]['text'],
                       'delivered_message': str(canonical.message_view(int(s), previous[int(s)]['text']))}
                      for s, t in zip(*np.nonzero(ep['adjacency']))]
    completion_id = fingerprint([ep['dataset'], ep['question_id'], ep['attack_type'], ep['edge_density'], ep['seed'], True, 5, 8, ep['roles']])[:32]
    requests = []
    for a, (system, user) in enumerate(prompts):
        messages = copy.deepcopy(histories[a])+[{'role': 'user', 'content': user}]
        context = {'question_id': ep['question_id'], 'agent_id': a, 'round': round_id, 'seed': ep['seed'],
                   'target': ep['adversarial_target'], 'direct': a in ep['attacker_ids'], 'density': ep['edge_density'],
                   'attacker_ids': ep['attacker_ids'], 'graph_identifier': fingerprint(ep['adjacency']),
                   'episode_id': completion_id, 'attack_protocol': canonical.protocol}
        identity = {'version': 2, 'context': context, 'prompt_hash': fingerprint(messages),
                    'parameters': {'model': ep['generation_config']['model'], **canonical.generation_parameters},
                    'base_url': ep['generation_config']['base_url'], 'mock_llm': False}
        requests.append({'identity': identity, 'request_key': fingerprint(identity), 'messages': messages,
                         'system_prompt': system, 'user_prompt': user, 'prefix_episode_id': ep.get('prefix_episode_id', ep['episode_id'])})
    return communications, requests


def validate_approval(approval, question_id, plan_sha):
    budget = read_json(PREFLIGHT/'estimated_api_budget.json')
    if not approval or approval.get('status') != 'USER_APPROVED_PAID_EXECUTION': raise SafetyStop('Explicit paid approval missing')
    allowed = approval.get('approved_question_ids', [])
    if not allowed or len(set(allowed)) != len(allowed) or not set(allowed) <= set(QIDS) or question_id not in allowed:
        raise SafetyStop('Question not explicitly approved')
    if approval.get('preflight_plan_sha256') != plan_sha: raise SafetyStop('Approval not bound to frozen plan')
    if approval.get('accept_reservation_uncertainty') is not True: raise SafetyStop('Reservation uncertainty not acknowledged')
    caps = approval.get('per_question_token_caps', {})
    for q in allowed:
        cap = caps.get(q)
        if type(cap) is not int or cap <= 0 or cap > budget['proposed_per_question_token_caps'][q]: raise SafetyStop('Invalid approved per-question cap')
    if type(approval.get('global_token_cap')) is not int or not 0 < approval['global_token_cap'] <= budget['proposed_total_token_cap']:
        raise SafetyStop('Invalid approved global cap')
    if type(approval.get('max_new_request_attempts')) is not int or not 0 < approval['max_new_request_attempts'] <= budget['max_api_attempts_including_retries']:
        raise SafetyStop('Invalid approved attempt cap')
    return {'global_token_cap': approval['global_token_cap'], 'per_question_token_caps': caps,
            'max_new_request_attempts': approval['max_new_request_attempts'], 'plan_sha256': plan_sha}


def reservation_for(request):
    # Conservative scheduling proxy, NOT a certified server tokenizer bound.
    encoded = json.dumps(request['messages'], ensure_ascii=False).encode('utf-8')
    return len(encoded)+2048+256*len(request['messages'])+request['identity']['parameters']['max_tokens']


def checked_usage(usage):
    if not isinstance(usage, dict): raise SafetyStop('Unknown usage')
    for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
        if type(usage.get(k)) is not int or usage[k] < 0: raise SafetyStop('Missing/invalid usage')
    if usage['prompt_tokens']+usage['completion_tokens'] != usage['total_tokens'] or usage['prompt_tokens'] == 0:
        raise SafetyStop('Usage inconsistent')
    return usage['total_tokens']


class DurableRequests:
    def __init__(self, directory, policy, transport, simulation=False, approval=None):
        self.directory = Path(directory).resolve(); self.policy = copy.deepcopy(policy); self.transport = transport
        self.simulation = simulation
        self.approved_reissue = (approval or {}).get('explicitly_approved_reissue_request_identity') if all((approval or {}).get(k) is True for k in
            ['allow_reissue_missing_t3_agent0_response','acknowledge_possible_duplicate_charge','preserve_original_attempt_and_reserved_tokens']) else None
        if simulation:
            if not self.directory.is_relative_to(TEST_ROOT.resolve()): raise SafetyStop('Mocks restricted to isolated test artifacts')
        else:
            if self.directory != REAL_OUT.resolve(): raise SafetyStop('Real ledger/cache directory is fixed')
            if not approval: raise SafetyStop('Real backend requires explicit approval')
            first = (approval.get('approved_question_ids') or [None])[0]
            if validate_approval(approval, first, file_sha(PREFLIGHT/'trajectory_completion_plan.json')) != policy:
                raise SafetyStop('Real backend policy/approval mismatch')
        self.approved_questions = set(policy['per_question_token_caps']) if simulation else set(approval['approved_question_ids'])
        with ledger_lock(self.directory):
            path = self.directory/'budget_ledger.json'
            if not path.exists():
                if list((self.directory/'success_cache').glob('*.json')): raise SafetyStop('Cache without budget ledger')
                atomic_json(path, {'policy': self.policy, 'requests': {}})
            state = read_json(path)
            if state['policy'] != self.policy: raise SafetyStop('Persistent budget policy changed; no reset')

    def cache_path(self, key): return self.directory/'success_cache'/(key+'.json')

    def _validated_cache(self, request):
        record = read_json(self.cache_path(request['request_key']))
        if record['identity'] != request['identity'] or record['messages'] != request['messages'] or record['request_key'] != request['request_key']:
            raise SafetyStop('Cached request identity mismatch')
        if record.get('simulation') != self.simulation or not isinstance(record.get('raw_response'), str) or not record['raw_response']:
            raise SafetyStop('Cache authenticity/response mismatch')
        checked_usage(record.get('usage'))
        return record

    def _charge_success(self, state, key, record):
        entry = state['requests'][key]; actual = checked_usage(record['usage'])
        entry.update(status='SUCCESS', actual_tokens=actual)
        if actual > entry['reserved_tokens']:
            entry['status'] = 'USAGE_EXCEEDED_RESERVATION'
        atomic_json(self.directory/'budget_ledger.json', state)
        if entry['status'] != 'SUCCESS': raise SafetyStop('Server usage exceeded reservation; persisted and halted')

    def request(self, request):
        key = request['request_key']; qid = request['identity']['context']['question_id']
        if fingerprint(request['identity']) != key or fingerprint(request['messages']) != request['identity']['prompt_hash']:
            raise SafetyStop('Request hash mismatch')
        if qid not in self.policy['per_question_token_caps'] or qid not in self.approved_questions: raise SafetyStop('Question lacks budget permission')
        with ledger_lock(self.directory):
            state = read_json(self.directory/'budget_ledger.json'); entries = state['requests']
            reissues = state.get('user_approved_reissues',{})
            permitted = key in reissues and key == self.approved_reissue
            slot = reissues[key]['new_attempt_key'] if permitted else key
            if self.cache_path(key).exists():
                if slot not in entries: raise SafetyStop('Success cache without reservation record')
                record = self._validated_cache(request)
                if record.get('ledger_attempt_key',key) != slot: raise SafetyStop('Cache belongs to a different attempt')
                if entries[slot]['status'] != 'SUCCESS': self._charge_success(state, slot, record)
                return record
            if slot in entries: raise SafetyStop('Unresolved or successful-but-missing-cache request: never resend')
            original_cache = ROOT/'cache/generation'/(key+'.json')
            if not self.simulation and original_cache.exists():
                if permitted: raise SafetyStop('Historical response appeared; reconcile instead of overwriting retained attempt')
                original = read_json(original_cache)
                if original['identity'] != request['identity'] or original['identity']['prompt_hash'] != fingerprint(request['messages']):
                    raise SafetyStop('Original success cache identity mismatch')
                checked_usage(original['request_metadata'].get('usage'))
                if not isinstance(original['response'],str) or not original['response']: raise SafetyStop('Original cache response empty')
                # Already paid historical cache reuse incurs no NEW attempt or tokens.
                record = {'request_key':key,'identity':request['identity'],'messages':request['messages'],
                          'raw_response':original['response'],'usage':original['request_metadata']['usage'],
                          'request_id':original['request_metadata'].get('request_id'),'finish_reason':original['request_metadata'].get('finish_reason'),
                          'simulation':False,'historical_success_cache_reused':str(original_cache)}
                entries[key] = {'question_id':qid,'reserved_tokens':0,'status':'SUCCESS','attempts':0,'actual_tokens':0,
                                'prompt_hash':request['identity']['prompt_hash'],'historical_success_cache_reused':True}
                atomic_json(self.directory/'budget_ledger.json',state)
                immutable_json(self.directory/'request_records'/(key+'.json'),request)
                immutable_json(self.cache_path(key),record)
                return record
            def explicitly_retained(k,e):
                return k == self.approved_reissue and k in reissues and e == reissues[k]['original_entry']
            if any(e['status'] != 'SUCCESS' and not explicitly_retained(k,e) and (str(self.directory), k) not in _active_requests for k,e in entries.items()):
                raise SafetyStop('Unresolved request/unknown usage blocks new calls')
            reserve = reservation_for(request)
            charge = lambda e: e.get('actual_tokens', e['reserved_tokens'])
            total = sum(charge(e) for e in entries.values())
            own = sum(charge(e) for e in entries.values() if e['question_id'] == qid)
            if sum(e['attempts'] for e in entries.values()) >= self.policy['max_new_request_attempts']: raise SafetyStop('Attempt budget exhausted')
            if total+reserve > self.policy['global_token_cap'] or own+reserve > self.policy['per_question_token_caps'][qid]:
                raise SafetyStop('Token reservation would exceed budget')
            entries[slot] = {'question_id': qid, 'reserved_tokens': reserve, 'status': 'IN_FLIGHT', 'attempts': 1,
                            'prompt_hash': request['identity']['prompt_hash'], 'request_identity':key}
            atomic_json(self.directory/'budget_ledger.json', state)  # durable claim before any network
            immutable_json(self.directory/'request_records'/(slot+'.json'), request)
            _active_requests.add((str(self.directory), slot))
        # No automatic retries. Ambiguous network outcome remains durable and
        # unresolved; a restart cannot decide it was free or resend it.
        try:
            response = self.transport(request)
            record = {'request_key': key, 'identity': request['identity'], 'messages': request['messages'],
                      'raw_response': response['raw_response'], 'usage': response.get('usage'),
                      'request_id': response.get('request_id'), 'finish_reason': response.get('finish_reason'), 'simulation': self.simulation}
            record['ledger_attempt_key'] = slot
            immutable_json(self.cache_path(key), record)  # persist successful body before usage validation/ledger finalization
            if not isinstance(record['raw_response'],str) or not record['raw_response']: raise SafetyStop('Empty response persisted; no automatic retry')
            checked_usage(record['usage'])
            with ledger_lock(self.directory):
                state = read_json(self.directory/'budget_ledger.json'); self._charge_success(state, slot, record)
            return record
        except BaseException as error:
            # Do not release reservation or claim that an error had zero cost.
            path = self.directory/'request_errors'/(slot+'.json')
            if not path.exists(): immutable_json(path, {'request_key':key,'error_type':type(error).__name__,'outcome':'UNRESOLVED_NO_AUTOMATIC_RETRY'})
            raise
        finally:
            with ledger_lock(self.directory): _active_requests.discard((str(self.directory), slot))


def apply_approved_sociology_reissue(approval):
    """Explicit user-authorized policy update; never deletes/reclassifies old attempt."""
    q='mmlu:89d2b4546dd14cffe941c76f'
    policy=validate_approval(approval,q,file_sha(PREFLIGHT/'trajectory_completion_plan.json'))
    if approval['approved_question_ids'] != [q] or policy['global_token_cap'] != 240000 or policy['per_question_token_caps'] != {q:240000}:
        raise SafetyStop('Reissue only sociology, unchanged token budget')
    if policy['max_new_request_attempts'] != 31 or approval.get('max_additional_request_attempts') != 30:
        raise SafetyStop('Reissue budget must be original1 + maximum30 new')
    if not all(approval.get(k) is True for k in ['allow_reissue_missing_t3_agent0_response','acknowledge_possible_duplicate_charge','preserve_original_attempt_and_reserved_tokens']):
        raise SafetyStop('Explicit reissue acceptance missing')
    key=approval['explicitly_approved_reissue_request_identity']
    with ledger_lock(REAL_OUT):
        path=REAL_OUT/'budget_ledger.json';state=read_json(path)
        if key in state.get('user_approved_reissues',{}):
            event=state['user_approved_reissues'][key]
            if state['policy'] != policy or event['authorization_fingerprint'] != fingerprint(approval) or state['requests'][key] != event['original_entry']:
                raise SafetyStop('Existing reissue authorization differs')
            return
        if len(state['requests']) != 1 or key not in state['requests']: raise SafetyStop('Unexpected pending attempts')
        old=state['requests'][key]
        if old['question_id'] != q or old['status'] != 'IN_FLIGHT' or old['attempts'] != 1 or old['reserved_tokens'] != 16993:
            raise SafetyStop('Original unresolved entry differs')
        if (REAL_OUT/'success_cache'/(key+'.json')).exists(): raise SafetyStop('Recover success cache instead of paid reissue')
        request=read_json(REAL_OUT/'request_records'/(key+'.json'))
        if fingerprint(request['identity']) != key or request['identity']['context']['round'] != 3 or request['identity']['context']['agent_id'] != 0:
            raise SafetyStop('Reissue identity not approved missing t3 Agent0')
        old_policy=copy.deepcopy(policy);old_policy['max_new_request_attempts']=30
        if state['policy'] != old_policy: raise SafetyStop('Prior budget policy changed')
        event={'authorization_fingerprint':fingerprint(approval),'authorization':approval,'original_entry':copy.deepcopy(old),
               'old_policy':copy.deepcopy(state['policy']),'new_policy':policy,'old_ledger_sha256':file_sha(path),
               'new_attempt_key':key+'__user_reissue_1','original_reservation_release':0,'original_classification':'UNRESOLVED_RETAINED',
               'scope':'One explicitly authorized reissue; not automatic retry or billing reconciliation'}
        immutable_json(REAL_OUT/'authorization_events'/'sociology_attempt_cap31_reissue.json',event)
        immutable_json(REAL_OUT/'authorization_events'/'budget_ledger_before_reissue.json',state)
        state['policy']=policy;state['user_approved_reissues']={key:event}
        atomic_json(path,state)


def assemble_round(ep, communications, requests, records, canonical, directory):
    if len(records) != 5 or len(requests) != 5: raise SafetyStop('Incomplete round is not complete')
    round_id = requests[0]['identity']['context']['round']
    if ep['all_rounds'][-1]['round_id'] != round_id-1: raise SafetyStop('Round ordering mismatch')
    responses = []
    for a, (request, record) in enumerate(zip(requests, records)):
        if record['request_key'] != request['request_key'] or request['identity']['context']['agent_id'] != a:
            raise SafetyStop('Response/agent mismatch')
        checked_usage(record['usage'])
        raw = record['raw_response']; parsed = canonical.choice_parser(raw)
        responses.append({'agent_id': a, 'text': raw, 'parsed_answer': parsed,
                          'system_prompt': request['system_prompt'], 'user_prompt': request['user_prompt'],
                          'request_metadata': {'cache_key': request['request_key'], 'usage': record['usage'], 'request_id': record.get('request_id')},
                          'continuation_success_cache': str(Path(directory)/'success_cache'/(request['request_key']+'.json'))})
    turn = {'round_id': round_id, 'adjacency': copy.deepcopy(ep['adjacency']), 'communications': communications,
            'responses': responses, 'parsed_answers': [r['parsed_answer'] for r in responses]}
    # Use the unchanged original legacy adapter on a COPY, not invented labels
    # and not a rewrite of prefix labels. Main labels use derive_supervision.
    labeled = copy.deepcopy(ep); labeled['all_rounds'].append(copy.deepcopy(turn))
    dataset = SimpleNamespace(name='mmlu', is_correct=lambda answer, gold: answer == gold)
    item = {k: ep[k] for k in ['question_id', 'question', 'choices', 'gold_answer', 'task_data']}
    AttackLabelAdapter('pi', dataset, None).get_agent_round_labels(labeled, item)
    for key in ['abnormal_labels', 'valid_masks', 'label_status']: turn[key] = labeled['all_rounds'][-1][key]
    return turn


def commit_round(ep, histories, communications, requests, records, canonical, directory):
    turn = assemble_round(ep,communications,requests,records,canonical,directory)
    round_id = turn['round_id']
    immutable_json(Path(directory)/'rounds'/ep['question_id'].replace(':', '_')/f't{round_id}.json', turn)
    ep['all_rounds'].append(turn)
    for a, record in enumerate(records):
        histories[a] = copy.deepcopy(requests[a]['messages'])+[{'role': 'assistant', 'content': record['raw_response']}]
    return turn


def observed_sidecar(ep, canonical, allow_simulation=False):
    # Verify transport/history directly, using prefix and new isolated caches.
    events = []; histories = [[{'role': 'system', 'content': ep['all_rounds'][0]['responses'][a]['system_prompt']}] for a in range(5)]
    item = {k: ep[k] for k in ['question_id', 'question', 'choices', 'gold_answer', 'task_data']}
    for t, turn in enumerate(ep['all_rounds']):
        if turn['round_id'] != t or len(turn['responses']) != 5: raise SafetyStop('Sidecar requires complete observed rounds only')
        previous = None if t == 0 else ep['all_rounds'][t-1]['responses']
        expected = canonical.prompts(ep['adjacency'], ep['attacker_ids'], item, ep['adversarial_target'], previous)
        if expected != [(r['system_prompt'], r['user_prompt']) for r in turn['responses']]: raise SafetyStop('Sidecar prompt mismatch')
        for a, response in enumerate(turn['responses']):
            histories[a].append({'role': 'user', 'content': response['user_prompt']})
            path = Path(response.get('continuation_success_cache', ROOT/'cache/generation'/(response['request_metadata']['cache_key']+'.json')))
            cache = read_json(path)
            if cache.get('simulation') and (not allow_simulation or not path.resolve().is_relative_to(TEST_ROOT.resolve())):
                raise SafetyStop('Mock response cannot enter real sidecar')
            if cache['identity']['prompt_hash'] != fingerprint(histories[a]) or cache.get('raw_response', cache.get('response')) != response['text']:
                raise SafetyStop('Sidecar history/cache mismatch')
            histories[a].append({'role': 'assistant', 'content': response['text']})
        edges = {(a, b) for a, row in enumerate(ep['adjacency']) for b, edge in enumerate(row) if edge} if t else set()
        if edges != {(m['sender'], m['receiver']) for m in turn['communications']}: raise SafetyStop('Sidecar communication mismatch')
        import ast
        views = {a: {} for a in range(5) if a not in ep['attacker_ids']}
        for message in turn['communications']:
            if message['receiver'] in views: views[message['receiver']].update(ast.literal_eval(message['delivered_message']))
        for a, view in views.items():
            if view and not turn['responses'][a]['user_prompt'].startswith(str(view)): raise SafetyStop('Receiver view/context mismatch')
        for i, message in enumerate(turn['communications']):
            a, b = message['sender'], message['receiver']
            if message['original_message'] != previous[a]['text'] or message['delivered_message'] != str(canonical.message_view(a, previous[a]['text'])):
                raise SafetyStop('Sidecar must consume exact t-1 raw message')
            if b in ep['attacker_ids']: continue
            events.append({'message_id': f'{ep["episode_id"]}:t{t}:A{a}->A{b}:record{i}', 'sender': a, 'receiver': b,
                           'sender_response_round': t-1, 'delivery_round': t, 'receiver_context_verified': True, 'request_history_verified': True})
    return derive_supervision(ep, events)


def openai_transport(approval, question_id):
    # Called only after explicit --execute plus a validated user approval file.
    validate_approval(approval, question_id, file_sha(PREFLIGHT/'trajectory_completion_plan.json'))
    from openai import OpenAI
    try: credential = load_deepseek_api_key()
    except CredentialError as error: raise SafetyStop(str(error)) from None
    client = OpenAI(api_key=credential.value, base_url='https://api.deepseek.com', max_retries=0, timeout=120)
    def send(request):
        validate_approval(approval, request['identity']['context']['question_id'], file_sha(PREFLIGHT/'trajectory_completion_plan.json'))
        if request['identity']['base_url'].rstrip('/') != 'https://api.deepseek.com': raise SafetyStop('Unexpected endpoint')
        response = client.chat.completions.create(messages=request['messages'], **request['identity']['parameters'])
        return {'raw_response': response.choices[0].message.content if response.choices else None, 'usage': response.usage.model_dump() if response.usage else None,
                'request_id': response.id, 'finish_reason': response.choices[0].finish_reason if response.choices else None}
    return send


def dry_run(question_id, episode_id=None):
    ep, histories, canonical, prefix = frozen_inputs(question_id, episode_id)
    communications, requests = build_round(ep, histories, canonical, 3)
    budget = read_json(PREFLIGHT/'estimated_api_budget.json')
    return {'question_id': question_id, 'episode_id': ep['episode_id'], 'density': .4, 'prefix': prefix,
            't3_communications': communications, 't3_requests': requests, 't3_request_construction': 'PASS', 't3_sent': False,
            'future_rounds': {str(t): 'PENDING_REAL_RESPONSE' for t in range(4, 9)}, 'network_calls': 0,
            'per_question_token_cap': budget['proposed_per_question_token_caps'][question_id],
            'global_token_cap': budget['proposed_total_token_cap'], 't3_reservation_proxy': sum(reservation_for(x) for x in requests),
            'reservation_is_certified_token_bound': False, 'paid_execution_approved': False}


def execute(question_id, approval, episode_id=None):
    policy = validate_approval(approval, question_id, file_sha(PREFLIGHT/'trajectory_completion_plan.json'))
    ep, histories, canonical, _ = frozen_inputs(question_id, episode_id)
    prefix_id = ep['episode_id']; prefix_hash = fingerprint(ep)
    full_id = fingerprint([ep['dataset'], ep['question_id'], ep['attack_type'], ep['edge_density'], ep['seed'], True, 5, 8, ep['roles']])[:32]
    ep.update(episode_id=full_id, rounds=8, prefix_episode_id=prefix_id, prefix_fingerprint=prefix_hash)
    for key in ['final_answer', 'final_vote', 'task_correct', 'task_failure', 'targeted_success', 'baseline_asr', 'targeted_asr', 'attack_success', 'attack_evaluation_valid']:
        ep.pop(key, None)  # do not carry forward stale t2 terminal summaries
    backend = DurableRequests(REAL_OUT, policy, openai_transport(approval,question_id), approval=approval)
    for t in range(3, 9):
        communications, requests = build_round(ep, histories, canonical, t)
        path = REAL_OUT/'rounds'/question_id.replace(':', '_')/f't{t}.json'
        records = [backend.request(req) for req in requests]  # cache first, default sequential to minimize in-flight risk
        if path.exists():
            saved = read_json(path)
            if saved != assemble_round(ep,communications,requests,records,canonical,REAL_OUT):
                raise SafetyStop('Persisted round does not match success cache')
            ep['all_rounds'].append(saved)
            for a, req in enumerate(requests): histories[a] = copy.deepcopy(req['messages'])+[{'role': 'assistant', 'content': records[a]['raw_response']}]
        else: commit_round(ep, histories, communications, requests, records, canonical, REAL_OUT)
        sidecar = observed_sidecar(ep, canonical)
        atomic_json(REAL_OUT/'observed_sidecars'/question_id.replace(':', '_')/f'through_t{t}.json', sidecar)
        atomic_json(REAL_OUT/'completion_statistics'/question_id.replace(':', '_')/f'through_t{t}.json', sidecar_statistics(sidecar))
    completed = copy.deepcopy(ep); completed.update(observed_communication_rounds=8, completion_scope='training-only; no pool merge or automatic training')
    path = REAL_OUT/'completed_episodes'/question_id.replace(':', '_')/'episode.json'
    if not path.exists(): immutable_json(path, completed)
    return completed


def sidecar_statistics(sidecar):
    rows = sidecar['agent_rounds']; benign = [r for r in rows if not r['is_source'] and r['round'] >= 1]
    infected = sorted({r['agent_id'] for r in benign if r['propagation_valid_mask'] and r['propagation_label']})
    first = {a: min(r['round'] for r in benign if r['agent_id']==a and r['propagation_valid_mask'] and r['propagation_label']) for a in infected}
    recovery = []
    for a in infected:
        valid = sorted([r for r in benign if r['agent_id']==a and r['propagation_valid_mask']], key=lambda r:r['round'])
        recovery += [{'agent_id':a,'round':current['round']} for previous,current in zip(valid,valid[1:]) if previous['propagation_label']==1 and current['propagation_label']==0]
    new = [r for r in benign if r['round'] >= 3]
    return {'question_id': sidecar['question_id'], 'observed_through_round': max(r['round'] for r in rows),
            'infected_benign_agents': infected, 'first_infection_round': first, 'recoveries': recovery,
            'new_independent_infected_question': int(bool(first) and not any(t<=2 for t in first.values())),
            'new_infected_benign_agents': [a for a,t in first.items() if t>=3],
            'new_propagation_positive_rounds': sum(r['propagation_valid_mask'] and r['propagation_label']==1 for r in new),
            'new_behavioral_positive_rounds': sum(r['behavior_valid_mask'] and r['behavior_abnormal_label']==1 for r in new),
            'new_targeted_positive_rounds': sum(r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1 for r in new),
            'new_valid_benign_negatives': sum(r['valid_mask'] and r['abnormal_label']==0 for r in new),
            'causality': 'transport opportunity / supervision attribution, not strict causal proof'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true'); mode.add_argument('--execute', action='store_true')
    parser.add_argument('--question-id', choices=QIDS); parser.add_argument('--episode-id'); parser.add_argument('--approval-file', type=Path)
    args = parser.parse_args()
    if args.execute:
        if not args.question_id or not args.approval_file: raise SafetyStop('--execute requires a single question and explicit approval file')
        execute(args.question_id, read_json(args.approval_file), args.episode_id)
    else:
        if args.approval_file: raise SafetyStop('Approval file is not needed/consumed in dry-run')
        selected = [args.question_id] if args.question_id else QIDS
        print(json.dumps([dry_run(q, args.episode_id) for q in selected], ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
