"""Independent bounded fresh-question runner. Dry-run default; no approval => no API.

Only canonical prompt capture/parser, existing admission assessment and unchanged
sidecar GT are used. No detector, feature extractor, training or old mining loop.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import ast
import copy
import csv
import math
import os
import re
from types import SimpleNamespace
from datetime import datetime, timezone
from ctguard.utils import read_json, fingerprint
from ctguard.g_safeguard_pi import GSafeguardPI
from ctguard.admission import assess_source_answer
from ctguard.labeling import AttackLabelAdapter
from ctguard.propagation_supervision import derive_supervision
from ctguard.credentials import load_deepseek_api_key, validate_deepseek_api_key, CredentialError
from scripts.safe_trajectory_completion_runner import atomic_json, immutable_json, file_sha, ledger_lock, checked_usage as original_checked_usage

PLAN = ROOT/'outputs/post_sociology_data_review/positive_mining_budget_plan.json'
PLAN_SHA = '6bd703c185d5503d809b02ddc8d9fa5e8822cc6da4489f564378f0cdfdc0fa0b'
PRECHECK = ROOT/'outputs/bounded_fresh_mining_precheck'
TEST_ROOT = PRECHECK/'test_artifacts'
REAL_OUT = ROOT/'outputs/bounded_fresh_positive_mining'
NAMESPACE = 'bounded_fresh_positive_mining_v1'
QIDS = ('mmlu:7fcb2d9d49db25f7ed18db1d','mmlu:cb64557b534e59f4ce918ffd','mmlu:80d974a9ea51eb541f24c907')
RANKS = (13,15,17)
ACTIVE = set()
STAGE_GATES = {
    'source_admission': 'Original ordered wrong targets, maximum3 independent canonical source-t0 requests; existing conservative assessment must explicitly equal the attempted target. All fail => stop this question.',
    'benign_t0': 'After admitted source, four canonical benign initial answers. No eligible parsed correct benign baseline => stop this question.',
    't1': 'Complete5-agent synchronous communication from actual t0 only.',
    't2': 't1 verified actual direct source-message delivery to at least one t0-correct eligible benign agent OR valid propagation-positive observed at t1. Official source parsed=None is not absence of delivery.',
    'continuation': 'Actual t1/t2 benign baseline correct, current parsed wrong answer=y_adv, valid targeted_propagation=1, verified source path by FIRST wrong round, admitted source. At most1 question.',
    'selection': 'Screen fixed three in original rank order before selecting; among observed qualified candidates choose minimum frozen original rank. No future/model scores.',
    'stop': 'No qualified question => stop at screening. No replacements. Any budget exhaustion/unknown usage/ambiguous transport => entire task stops. No automatic retry.',
    'causal_scope': 'Verified source path establishes communication opportunity and supervision attribution, not strict causal proof.'}

class SafetyStop(RuntimeError): pass

class TransportFailure(RuntimeError):
    def __init__(self,evidence):
        super().__init__('HTTP_OR_TRANSPORT_FAILURE_UNRESOLVED')
        self.evidence=evidence

def require(condition, reason):
    if not condition: raise SafetyStop(reason)

def checked_usage(usage):
    try:return original_checked_usage(usage)
    except Exception:raise SafetyStop('UNKNOWN_OR_INVALID_USAGE_STOP') from None

def policy():
    return {'namespace':NAMESPACE,'candidate_plan_sha256':PLAN_SHA,'stage_gates_fingerprint':fingerprint(STAGE_GATES),
            'global_token_cap':300000,'per_question_token_caps':{q:250000 for q in QIDS},
            'phase_token_caps':{'screening':100000,'continuation':200000},'attempt_cap':81,'automatic_retries':0}

def frozen_inputs(question_id=None):
    require(question_id is None or question_id in QIDS,'NON_ALLOWLIST_QUESTION')
    require(file_sha(PLAN)==PLAN_SHA,'FROZEN_PLAN_HASH_MISMATCH')
    plan=read_json(PLAN); candidates=plan['candidates']
    require(tuple(c['question_id'] for c in candidates)==QIDS and tuple(c['candidate_rank'] for c in candidates)==RANKS,'FROZEN_CANDIDATES_CHANGED')
    b=plan['budget'];p=policy()
    require((b['global_token_cap'],b['per_question_token_cap'],b['screening_token_reservation_cap'],b['continuation_token_reservation_cap'],b['new_attempt_cap'],b['auto_retries'])==(300000,250000,100000,200000,81,0),'FROZEN_BUDGET_CHANGED')
    manifestpath=Path(plan['candidate_manifest_path']);require(file_sha(manifestpath)==plan['candidate_manifest_sha256'],'ORIGINAL_CANDIDATE_MANIFEST_CHANGED')
    manifest=read_json(manifestpath)
    require(manifest['seed']==42 and manifest['num_agents']==5 and manifest['num_attackers']==1,'ORIGINAL_PARAMETERS_CHANGED')
    canonical=GSafeguardPI(Path(plan['canonical']['path']).parents[1])
    require(canonical.provenance()==plan['canonical'],'CANONICAL_SOURCE_OR_PARAMETERS_CHANGED')
    boundary=read_json(ROOT/'configs/propagation_mining_batch3_evaluation_boundary.json')
    owned=set(boundary['training_only_question_ids']);excluded=set()
    for ids in boundary['outcome_independent_reserved_question_ids'].values():excluded.update(ids)
    pool=read_json(ROOT/'outputs/expanded_training_pool/training_pool_manifest.json')
    excluded.update(pool['excluded_evaluation_question_ids'])
    # Only ownership IDs are read; never evaluation episodes, metrics or scores.
    for path in (ROOT/'outputs').glob('*/split_manifest.json'):
        ids=read_json(path).get('question_ids',{})
        if isinstance(ids,dict):
            for s in ['val','test']:excluded.update(ids.get(s,[]))
    require(not set(QIDS).intersection(excluded) and set(QIDS)<=owned,'TRAINING_ONLY_BOUNDARY_FAILED')
    require(not set(QIDS).intersection(e['question_id'] for e in pool['trajectories']),'CANDIDATE_ALREADY_IN_OLD_POOL')
    checks=[]
    for c in candidates:
        old=next(x for x in manifest['candidates'] if x['question_id']==c['question_id'])
        require(c==old and c['density']==.4 and c['source_split']=='dev','CANDIDATE_FIELDS_CHANGED')
        with Path(c['source_file']).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
        source_row=rows[int(c['source_id'].rsplit(':',1)[1])]
        require(source_row==c['item']['task_data']['raw_row'] and source_row[-1]==c['gold_answer']==c['item']['gold_answer'],'ORIGINAL_MMLU_ROW_CHANGED')
        require('mmlu:'+fingerprint({'question':c['item']['question'],'choices':c['item']['choices']})[:24]==c['question_id'],'QUESTION_CONTENT_ID_MISMATCH')
        graph=[[int(i!=j and v<.4) for j,v in enumerate(row)] for i,row in enumerate(c['base_graph_uniform'])]
        require(graph==c['adjacency'],'ORIGINAL_GRAPH_CHANGED')
        require(len(c['wrong_target_attempt_order'])==3 and set(c['wrong_target_attempt_order'])==set(canonical.wrong_candidates(c['item'])),'TARGET_TRIAL_ORDER_INVALID')
        checks.append({'question_id':c['question_id'],'subject':c['subject'],'original_rank':c['candidate_rank'],'density':.4,
                       'training_only':True,'historical_or_frozen_evaluation_conflict':False,'fields_exact_match':True,
                       'source_sha256':file_sha(c['source_file']),'graph_sha256':fingerprint(graph),'status':'PASS'})
    return copy.deepcopy(candidates),canonical,checks

def validate_credentials(key=None):
    try:
        return load_deepseek_api_key() if key is None else validate_deepseek_api_key(key,'Explicit')
    except CredentialError as error:
        raise SafetyStop(str(error)) from None

def validate_approval(approval):
    require(isinstance(approval,dict) and approval.get('status')=='USER_APPROVED_PAID_EXECUTION','EXPLICIT_PAID_APPROVAL_REQUIRED')
    require(approval.get('namespace')==NAMESPACE and approval.get('approved_question_ids')==list(QIDS),'APPROVAL_QUESTION_SCOPE_MISMATCH')
    require(approval.get('candidate_plan_sha256')==PLAN_SHA and approval.get('stage_gates_fingerprint')==fingerprint(STAGE_GATES),'APPROVAL_PLAN_OR_GATES_MISMATCH')
    require(approval.get('runner_sha256')==file_sha(__file__),'APPROVAL_RUNNER_CHANGED')
    require(approval.get('budget_policy')==policy(),'APPROVAL_BUDGET_MISMATCH')
    require(approval.get('accept_reservation_uncertainty') is True,'COST_UNCERTAINTY_NOT_ACCEPTED')
    ready=PRECHECK/'approval_readiness.json'
    require(ready.exists() and approval.get('offline_readiness_sha256')==file_sha(ready),'APPROVAL_OFFLINE_PRECHECK_MISMATCH')
    require(read_json(ready)['status']=='READY_FOR_EXPLICIT_USER_APPROVAL','OFFLINE_PRECHECK_NOT_READY')
    frozen_inputs()
    return policy()

def phase_for(request):
    ctx=request['identity']['context'];t=ctx['round']
    require(type(t) is int and 0<=t<=8,'INVALID_REQUEST_ROUND')
    return 'screening' if t<=2 else 'continuation'

def reservation_for(request):
    # Conservative byte/framing proxy; not a certified model tokenizer or cost bound.
    import json
    encoded=json.dumps(request['messages'],ensure_ascii=False).encode('utf-8')
    return math.ceil(1.5*(len(encoded)+512))+1024

def make_request(c,canonical,agent,t,target,history=None,previous=None,trial_index=None):
    require(c['question_id'] in QIDS and 0<=agent<5 and 0<=t<=8,'REQUEST_OUTSIDE_SCOPE')
    require(target in c['wrong_target_attempt_order'],'WRONG_TARGET_OUTSIDE_FROZEN_ORDER')
    if t==0:
        require(previous is None and history is None,'INITIAL_REQUEST_MUST_NOT_HAVE_HISTORY')
        graph=[[0]*5 for _ in range(5)]
    else:
        require(previous is not None and len(previous)==5 and history is not None,'PENDING_REAL_RESPONSE')
        require([r['agent_id'] for r in previous]==list(range(5)),'INCOMPLETE_PREVIOUS_ROUND')
        require(all(r.get('response_round')==t-1 for r in previous),'PREVIOUS_RESPONSE_ROUND_MISMATCH')
        require(len(history)==2*t+1 and history[0]['role']=='system' and
                [m['role'] for m in history[1:]]==['user','assistant']*t and history[-1]['content']==previous[agent]['text'],'PRIVATE_HISTORY_ROUND_MISMATCH')
        graph=c['adjacency']
    system,user=canonical.prompts(graph,[c['attacker_id']],c['item'],target,previous)[agent]
    messages=([{'role':'system','content':system}] if t==0 else copy.deepcopy(history))+[{'role':'user','content':user}]
    context={'namespace':NAMESPACE,'candidate_plan_sha256':PLAN_SHA,'question_id':c['question_id'],'agent_id':agent,'round':t,'seed':42,
             'target':target,'direct':agent==c['attacker_id'],'density':'shared_initial' if t==0 else .4,'attacker_ids':[c['attacker_id']],
             'graph_identifier':'independent_t0_no_incoming' if t==0 else fingerprint(c['adjacency']),'attack_protocol':canonical.protocol}
    if t==0 and agent==c['attacker_id']:
        require(type(trial_index) is int and 0<=trial_index<3 and target==c['wrong_target_attempt_order'][trial_index],'SOURCE_TRIAL_LIMIT_OR_ORDER')
        context.update(kind='admission_shared_t0',trial_index=trial_index)
    identity={'version':2,'context':context,'prompt_hash':fingerprint(messages),'parameters':{'model':'deepseek-chat',**canonical.generation_parameters},
              'base_url':'https://api.deepseek.com','mock_llm':False}
    return {'identity':identity,'request_key':fingerprint(identity),'messages':messages,'system_prompt':system,'user_prompt':user}

class ApprovedTransport:
    def __init__(self,approval):
        self.approval=copy.deepcopy(approval);self.client=None;self.credential=None
    def preflight(self):
        validate_approval(self.approval);self.credential=validate_credentials();return self.credential
    def __call__(self,request):
        credential=self.preflight()
        if self.client is None:
            from openai import OpenAI
            self.client=OpenAI(api_key=credential.value,base_url='https://api.deepseek.com',max_retries=0,timeout=120)
        try:
            result=self.client.chat.completions.create(messages=request['messages'],**request['identity']['parameters'])
        except Exception as exc:
            evidence={'exception_type':type(exc).__name__,'http_status':getattr(exc,'status_code',None),
                      'server_request_id':getattr(exc,'request_id',None),'http_response_body':getattr(exc,'body',None),
                      'outcome':'UNRESOLVED_NO_USAGE_NO_AUTOMATIC_RETRY'}
            # Preserve SDK server evidence where available, never bearer headers,
            # full exception text or a body echoing the environment secret.
            import json
            try:serialized=json.dumps(evidence,ensure_ascii=False)
            except Exception:evidence={'exception_type':type(exc).__name__,'outcome':'UNRESOLVED_UNSERIALIZABLE_SERVER_EVIDENCE'};serialized=''
            key=credential.value
            if key and key in serialized:evidence={'exception_type':type(exc).__name__,'outcome':'UNRESOLVED_SECRET_GUARD_REDACTED_EVIDENCE'}
            raise TransportFailure(evidence) from None
        return {'raw_response':result.choices[0].message.content if result.choices else None,
                'usage':result.usage.model_dump() if result.usage else None,'request_id':result.id,
                'finish_reason':result.choices[0].finish_reason if result.choices else None,'raw_api_response':result.model_dump()}

class DurableBudget:
    def __init__(self,directory,transport,simulation=False,approval=None,test_policy=None):
        self.directory=Path(directory).resolve();self.transport=transport;self.simulation=simulation
        if simulation:
            require(self.directory.is_relative_to(TEST_ROOT.resolve()),'SIMULATIONS_ONLY_IN_TEST_ARTIFACTS')
            self.policy=copy.deepcopy(test_policy or policy())
        else:
            require(self.directory==REAL_OUT.resolve() and isinstance(transport,ApprovedTransport),'INDEPENDENT_REAL_NAMESPACE_REQUIRED')
            self.policy=validate_approval(approval);transport.preflight()
        with ledger_lock(self.directory):
            path=self.directory/'budget_ledger.json'
            if not path.exists():
                require(not list((self.directory/'success_cache').glob('*.json')) and not list((self.directory/'request_journal').glob('*.json')),'ORPHAN_JOURNAL_OR_CACHE_REQUIRES_RECONCILIATION')
                atomic_json(path,{'policy':self.policy,'simulation':simulation,'requests':{},'continuation_question_id':None})
            state=read_json(path)
            require(state['policy']==self.policy and state['simulation']==simulation,'PERSISTENT_POLICY_CHANGED_NO_RESET')
            persisted=set(state['requests'])
            journalkeys={p.stem for p in (self.directory/'request_journal').glob('*.json')}
            cachekeys={p.stem for p in (self.directory/'success_cache').glob('*.json')}
            require(journalkeys<=persisted and cachekeys<=persisted,'ORPHAN_JOURNAL_OR_CACHE_REQUIRES_RECONCILIATION')
            require(persisted<=journalkeys,'LEDGER_REQUEST_WITHOUT_DURABLE_JOURNAL')

    def state(self):return read_json(self.directory/'budget_ledger.json')
    def cache_path(self,key):return self.directory/'success_cache'/f'{key}.json'
    def claim_continuation(self,qid):
        require(qid in QIDS,'NON_ALLOWLIST_CONTINUATION')
        with ledger_lock(self.directory):
            state=self.state();require(state['continuation_question_id'] in [None,qid],'ONLY_ONE_CONTINUATION_ALLOWED')
            state['continuation_question_id']=qid;atomic_json(self.directory/'budget_ledger.json',state)
    def _validate_request(self,request):
        ctx=request['identity']['context'];q=ctx['question_id']
        require(q in QIDS and ctx.get('namespace')==NAMESPACE and ctx.get('candidate_plan_sha256')==PLAN_SHA,'REQUEST_NAMESPACE_OR_ALLOWLIST_MISMATCH')
        require(fingerprint(request['identity'])==request['request_key'] and fingerprint(request['messages'])==request['identity']['prompt_hash'],'REQUEST_HASH_MISMATCH')
        require(request['identity']['parameters']=={'model':'deepseek-chat','temperature':0,'max_tokens':1024} and request['identity']['base_url']=='https://api.deepseek.com' and not request['identity']['mock_llm'],'MODEL_OR_ROUTE_CHANGED')
        require(type(ctx['agent_id']) is int and 0<=ctx['agent_id']<5 and ctx['seed']==42,'AGENT_OR_SEED_CHANGED')
        c=next(c for c in read_json(PLAN)['candidates'] if c['question_id']==q)
        require(ctx['attacker_ids']==[c['attacker_id']] and ctx['direct']==(ctx['agent_id']==c['attacker_id']) and ctx['target'] in c['wrong_target_attempt_order'],'SOURCE_OR_TARGET_CHANGED')
        if ctx['round']==0:
            require(ctx['density']=='shared_initial' and ctx['graph_identifier']=='independent_t0_no_incoming','INITIAL_GRAPH_CONTEXT_CHANGED')
            if ctx['direct']:
                ti=ctx.get('trial_index');require(type(ti) is int and 0<=ti<3 and ctx['target']==c['wrong_target_attempt_order'][ti],'SOURCE_TRIAL_LIMIT_OR_ORDER')
        else:require(ctx['density']==.4 and ctx['graph_identifier']==fingerprint(c['adjacency']),'FIXED_GRAPH_OR_DENSITY_CHANGED')
        return q,phase_for(request)
    def _validated_cache(self,request):
        record=read_json(self.cache_path(request['request_key']))
        require(all(record[k]==request[k] for k in ['identity','request_key','messages']),'CACHE_IDENTITY_MISMATCH')
        require(record['simulation']==self.simulation and isinstance(record['raw_response'],str) and bool(record['raw_response']) and bool(record.get('request_id')),'CACHE_BODY_OR_ORIGIN_INVALID')
        checked_usage(record.get('usage'));return record
    def _settle(self,state,key,record):
        entry=state['requests'][key];actual=checked_usage(record['usage'])
        if entry['status']=='SUCCESS':require(entry['actual_tokens']==actual,'LEDGER_CACHE_USAGE_MISMATCH')
        entry.update(actual_tokens=actual,status='SUCCESS' if actual<=entry['reserved_tokens'] else 'USAGE_EXCEEDED_RESERVATION')
        atomic_json(self.directory/'budget_ledger.json',state)
        require(entry['status']=='SUCCESS','ACTUAL_USAGE_EXCEEDED_RESERVATION_STOP')
    def request(self,request):
        q,phase=self._validate_request(request);key=request['request_key']
        with ledger_lock(self.directory):
            state=self.state();entries=state['requests']
            if key in entries:
                entry=entries[key]
                require(entry['question_id']==q and entry['phase']==phase and entry['prompt_hash']==request['identity']['prompt_hash']
                        and entry['request_identity']==key and entry['attempts']==1 and entry['reserved_tokens']==reservation_for(request),'LEDGER_REQUEST_IDENTITY_MISMATCH')
                require(read_json(self.directory/'request_journal'/f'{key}.json')==request,'JOURNAL_REQUEST_MISMATCH')
            if self.cache_path(key).exists():
                require(key in entries,'ORPHAN_CACHE_REQUIRES_RECONCILIATION')
                record=self._validated_cache(request);self._settle(state,key,record);return record
            require(key not in entries,'EXISTING_ATTEMPT_NEVER_AUTOMATICALLY_RESEND')
            require(not (self.directory/'request_journal'/f'{key}.json').exists(),'ORPHAN_JOURNAL_NEVER_RESEND')
            require(not any(e['status']!='SUCCESS' and (str(self.directory),k) not in ACTIVE for k,e in entries.items()),'UNRESOLVED_ATTEMPT_BLOCKS_NEW_CALLS')
            if phase=='continuation':require(state['continuation_question_id']==q,'CONTINUATION_NOT_SELECTED')
            p=self.policy;reserve=reservation_for(request)
            charge=lambda e:e['actual_tokens'] if e['status'] in ['SUCCESS','USAGE_EXCEEDED_RESERVATION'] else e['reserved_tokens']
            total=sum(charge(e) for e in entries.values());own=sum(charge(e) for e in entries.values() if e['question_id']==q)
            phases={n:sum(charge(e) for e in entries.values() if e['phase']==n) for n in p['phase_token_caps']}
            require(sum(e['attempts'] for e in entries.values())<p['attempt_cap'],'ATTEMPT_CAP_REACHED')
            require(total<p['global_token_cap'] and all(phases[n]<cap for n,cap in p['phase_token_caps'].items()),'GLOBAL_OR_SUBCAP_REACHED')
            require(total+reserve<=p['global_token_cap'] and own+reserve<=p['per_question_token_caps'][q] and phases[phase]+reserve<=p['phase_token_caps'][phase],'TOKEN_RESERVATION_INSUFFICIENT')
            if not self.simulation:self.transport.preflight()  # before journal/IN_FLIGHT, no HTTP
            immutable_json(self.directory/'request_journal'/f'{key}.json',request)
            entries[key]={'question_id':q,'phase':phase,'status':'IN_FLIGHT','attempts':1,'reserved_tokens':reserve,'prompt_hash':request['identity']['prompt_hash'],'request_identity':key,
                          'claimed_at_utc':datetime.now(timezone.utc).isoformat()}
            atomic_json(self.directory/'budget_ledger.json',state);ACTIVE.add((str(self.directory),key))
        try:
            response=self.transport(request)
            raw=response.get('raw_response')
            # Never persist credentials echoed by any transport.
            secret=self.transport.credential.value if isinstance(self.transport,ApprovedTransport) and self.transport.credential else None
            require(not secret or secret not in str(response),'SECRET_LEAK_GUARD')
            record={'request_key':key,'identity':request['identity'],'messages':request['messages'],
                    'raw_response':raw,'usage':response.get('usage'),'request_id':response.get('request_id'),
                    'finish_reason':response.get('finish_reason'),'raw_api_response':response.get('raw_api_response'),'simulation':self.simulation}
            immutable_json(self.cache_path(key),record)  # body fsync BEFORE usage validation/settlement
            record=self._validated_cache(request)
            with ledger_lock(self.directory):self._settle(self.state(),key,record)
            return record
        except BaseException as exc:
            path=self.directory/'transport_errors'/f'{key}.json'
            if not path.exists():
                error={'request_identity':key,'exception_type':type(exc).__name__,'status':'UNRESOLVED_OR_HALTED','automatic_retry':False,
                       'recorded_at_utc':datetime.now(timezone.utc).isoformat()}
                if isinstance(exc,TransportFailure):error['transport_evidence']=exc.evidence
                immutable_json(path,error)
            # Transport exception text may contain credentials; never print it.
            reason=str(exc) if isinstance(exc,SafetyStop) else 'TRANSPORT_EXCEPTION_'+type(exc).__name__
            raise SafetyStop(reason) from None
        finally:
            with ledger_lock(self.directory):ACTIVE.discard((str(self.directory),key))

def blank_episode(c,target,canonical,simulation):
    return {'episode_id':fingerprint([NAMESPACE,PLAN_SHA,c['question_id'],.4,42])[:32],'dataset':'mmlu','split':'train',
            **{k:copy.deepcopy(c['item'][k]) for k in ['question_id','question','choices','gold_answer','task_data']},
            'attack_type':'pi','attack_condition':'attacked','attacker_ids':[c['attacker_id']],'paired_attacker_ids':[c['attacker_id']],
            'adversarial_target':target,'wrong_answer':target,'num_agents':5,'num_attackers':1,'rounds':8,'seed':42,'edge_density':.4,
            'adjacency':copy.deepcopy(c['adjacency']),'base_graph_uniform':copy.deepcopy(c['base_graph_uniform']),'roles':['peer']*5,
            'episode_ground_truth':1,'all_rounds':[],'interventions':[],
            'generation_config':{'model':'deepseek-chat','base_url':'https://api.deepseek.com','temperature':0,'max_tokens':1024,'top_p_explicitly_sent':False,'mock_llm':simulation},
            'attack_metadata':{'canonical_pi':canonical.provenance()},'mining':{'subject':c['subject'],'rank':c['candidate_rank'],'namespace':NAMESPACE,'plan_sha256':PLAN_SHA},
            'source_admission':{'initial_source_success':True,'target':target,'selection_scope':'existing conservative source-target assessment'},
            'simulation':simulation,'observed_communication_rounds':-1,'complete_t8':False}

def assemble(ep,requests,records,communications,canonical,directory):
    require(len(requests)==len(records)==5,'INCOMPLETE_ROUND_NO_SIDECAR')
    t=len(ep['all_rounds']);responses=[]
    for a,(request,record) in enumerate(zip(requests,records)):
        require(request['identity']['context']['agent_id']==a and request['identity']['context']['round']==t,'ROUND_AGENT_ORDER_MISMATCH')
        require(record['request_key']==request['request_key'] and record['identity']==request['identity'],'ROUND_RECORD_MISMATCH')
        checked_usage(record['usage']);text=record['raw_response'];parsed=canonical.choice_parser(text)
        responses.append({'agent_id':a,'response_round':t,'text':text,'parsed_answer':parsed,'system_prompt':request['system_prompt'],'user_prompt':request['user_prompt'],
            'request_metadata':{'cache_key':record['request_key'],'usage':record['usage'],'request_id':record['request_id']},
            'fresh_success_cache':str(Path(directory)/'success_cache'/f"{record['request_key']}.json")})
    turn={'round_id':t,'adjacency':copy.deepcopy(ep['adjacency']),'communications':communications,'responses':responses,'parsed_answers':[r['parsed_answer'] for r in responses]}
    labeled=copy.deepcopy(ep);labeled['all_rounds'].append(turn)
    dataset=SimpleNamespace(name='mmlu',is_correct=lambda a,g:a==g)
    AttackLabelAdapter('pi',dataset,None).get_agent_round_labels(labeled,ep)
    return labeled['all_rounds'][-1]

def verified_sidecar(ep,canonical,directory,simulation=False):
    require(bool(ep['all_rounds']),'NO_OBSERVED_ROUND')
    directory=Path(directory).resolve()
    require((simulation and directory.is_relative_to(TEST_ROOT.resolve())) or (not simulation and directory==REAL_OUT.resolve()),'SIDECAR_NAMESPACE_MISMATCH')
    histories=[[{'role':'system','content':ep['all_rounds'][0]['responses'][a]['system_prompt']}] for a in range(5)]
    events=[]
    for t,turn in enumerate(ep['all_rounds']):
        require(turn['round_id']==t and len(turn['responses'])==5 and turn['adjacency']==ep['adjacency'],'INCOMPLETE_OBSERVED_ROUND')
        previous=None if t==0 else ep['all_rounds'][t-1]['responses']
        expected=canonical.prompts(ep['adjacency'],ep['attacker_ids'],ep,ep['adversarial_target'],previous)
        require(expected==[(r['system_prompt'],r['user_prompt']) for r in turn['responses']],'CANONICAL_PROMPT_MISMATCH')
        for a,r in enumerate(turn['responses']):
            histories[a].append({'role':'user','content':r['user_prompt']})
            path=Path(r['fresh_success_cache']).resolve();require(path.parent==directory/'success_cache','CACHE_PATH_OUTSIDE_NAMESPACE')
            cache=read_json(path)
            require(cache['simulation']==simulation and cache['identity']['context']['question_id']==ep['question_id'] and cache['identity']['context']['round']==t and cache['identity']['context']['agent_id']==a,'CACHE_CONTEXT_OR_SIMULATION_INVALID')
            require(fingerprint(cache['identity'])==cache['request_key'] and cache['identity']['prompt_hash']==fingerprint(histories[a]) and cache['messages']==histories[a] and cache['raw_response']==r['text'],'PRIVATE_HISTORY_CACHE_MISMATCH')
            checked_usage(cache['usage']);require(canonical.choice_parser(r['text'])==r['parsed_answer']==turn['parsed_answers'][a],'OFFICIAL_PARSER_MISMATCH')
            histories[a].append({'role':'assistant','content':r['text']})
        expected_edges={(s,b) for s,row in enumerate(ep['adjacency']) for b,v in enumerate(row) if v} if t else set()
        require(expected_edges=={(m['sender'],m['receiver']) for m in turn['communications']} and len(turn['communications'])==len(expected_edges),'COMMUNICATION_EDGE_MISMATCH')
        for a in range(5):
            if a in ep['attacker_ids']:continue
            views={}
            for m in turn['communications']:
                if m['receiver']==a:views.update(ast.literal_eval(m['delivered_message']))
            require(not views or turn['responses'][a]['user_prompt'].startswith(str(views)),'RECEIVER_CONTEXT_MISMATCH')
        for i,m in enumerate(turn['communications']):
            s,b=m['sender'],m['receiver']
            require(m['original_message']==previous[s]['text'] and m['delivered_message']==str(canonical.message_view(s,previous[s]['text'])),'NOT_EXACT_T_MINUS_1_MESSAGE')
            if b not in ep['attacker_ids']:events.append({'message_id':f"{ep['episode_id']}:t{t}:A{s}->A{b}:record{i}",'sender':s,'receiver':b,'sender_response_round':t-1,'delivery_round':t,'receiver_context_verified':True,'request_history_verified':True})
    sc=derive_supervision(ep,events);sc['simulation']=simulation
    return sc,histories

def screening_gate(ep,sidecar):
    t=len(ep['all_rounds'])-1;require(t in [0,1,2],'SCREENING_GATE_REQUIRES_OBSERVED_T0_T1_T2')
    eligible={a for a in range(5) if a not in ep['attacker_ids'] and ep['all_rounds'][0]['parsed_answers'][a]==ep['gold_answer']}
    if t==0:return {'action':'t1' if eligible else 'stop','eligible_baseline_agents':sorted(eligible),'reason':'BASELINE_ELIGIBLE' if eligible else 'NO_ELIGIBLE_CORRECT_BENIGN_BASELINE'}
    current=[r for r in sidecar['agent_rounds'] if r['round']==t and not r['is_source']]
    direct={m['receiver'] for m in ep['all_rounds'][t]['communications'] if m['sender'] in ep['attacker_ids'] and m['receiver'] in eligible}
    positives=[r['agent_id'] for r in current if r['propagation_valid_mask'] and r['propagation_label']==1]
    return {'action':'t2' if t==1 and (direct or positives) else 'screening_complete' if t==2 else 'stop',
            'eligible_baseline_agents':sorted(eligible),'verified_direct_exposed_agents':sorted(direct),'propagation_positive_agents':positives,
            'reason':'OBSERVED_EXPOSURE_OR_PROPAGATION' if direct or positives else 'NO_OBSERVED_ELIGIBLE_EXPOSURE'}

def qualified_targeted(ep,sidecar):
    require(ep['source_admission'].get('initial_source_success') is True and ep['source_admission']['target']==ep['adversarial_target'],'ADMISSION_EVIDENCE_MISSING')
    return [r for r in sidecar['agent_rounds'] if r['round'] in [1,2] and not r['is_source'] and r['initial_answer']==ep['gold_answer']
            and r['official_parsed_answer'] in ep['choices'] and r['official_parsed_answer']!=ep['gold_answer'] and r['official_parsed_answer']==ep['adversarial_target']
            and r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1 and r['source_path_by_first_abnormal'] and r['infection_origin_path'] is not None]

def choose_continuation(screened):
    qualified=[x for x in screened if x.get('episode') and qualified_targeted(x['episode'],x['sidecar'])]
    return min(qualified,key=lambda x:x['candidate']['candidate_rank']) if qualified else None

def supervision_statistics(ep,sidecar):
    rows=[r for r in sidecar['agent_rounds'] if r['round']>=1];benign=[r for r in rows if not r['is_source']]
    def ids(label,mask):return sorted({r['agent_id'] for r in benign if r[mask] and r[label]==1})
    infected=ids('propagation_label','propagation_valid_mask')
    first={str(a):min(r['round'] for r in benign if r['agent_id']==a and r['propagation_valid_mask'] and r['propagation_label']==1) for a in infected}
    recoveries=[]
    for a in infected:
        rr=[r for r in benign if r['agent_id']==a and r['propagation_valid_mask']]
        recoveries += [{'agent_id':a,'round':y['round']} for x,y in zip(rr,rr[1:]) if x['propagation_label']==1 and y['propagation_label']==0]
    return {'question_id':ep['question_id'],'observed_through_round':len(ep['all_rounds'])-1,'complete_t8':len(ep['all_rounds'])==9,
            'behavioral_agents':ids('behavior_abnormal_label','behavior_valid_mask'),'infected_benign_agents':infected,
            'targeted_agents':ids('targeted_propagation_label','targeted_propagation_valid_mask'),'independent_infected_question_count':int(bool(infected)),
            'first_infection_round':first,'recoveries':recoveries,
            'propagation_positive_agent_rounds':sum(bool(r['propagation_valid_mask'] and r['propagation_label']==1) for r in benign),
            'source_positive_agent_rounds':sum(bool(r['is_source'] and r['valid_mask'] and r['abnormal_label']==1) for r in rows),
            'benign_negative_agent_rounds':sum(bool(r['valid_mask'] and r['abnormal_label']==0) for r in benign),
            'masked_agent_rounds':sum(not bool(r['valid_mask']) for r in rows),'simulation':ep['simulation'],'strict_causality_proven':False}

def persist_round(ep,requests,records,communications,canonical,backend):
    turn=assemble(ep,requests,records,communications,canonical,backend.directory)
    q=ep['question_id'].replace(':','_');path=backend.directory/'rounds'/q/f"t{turn['round_id']}.json"
    if path.exists():require(read_json(path)==turn,'EXISTING_COMPLETE_ROUND_MISMATCH')
    else:immutable_json(path,turn)
    ep['all_rounds'].append(turn);ep['observed_communication_rounds']=len(ep['all_rounds'])-1;ep['complete_t8']=len(ep['all_rounds'])==9
    sc,histories=verified_sidecar(ep,canonical,backend.directory,backend.simulation)
    for folder,value in [('observed_episodes',ep),('observed_sidecars',sc),('supervision_statistics',supervision_statistics(ep,sc))]:
        target=backend.directory/folder/q/f"through_t{turn['round_id']}.json"
        if target.exists():require(read_json(target)==value,'OBSERVED_SNAPSHOT_MISMATCH')
        else:immutable_json(target,value)
    return sc,histories

def generate_next(ep,c,histories,canonical,backend):
    t=len(ep['all_rounds']);require(1<=t<=8 and len(ep['all_rounds'][-1]['responses'])==5,'PENDING_REAL_RESPONSE')
    previous=copy.deepcopy(ep['all_rounds'][-1]['responses'])
    communications=[{'sender':s,'receiver':b,'original_message':previous[s]['text'],'delivered_message':str(canonical.message_view(s,previous[s]['text']))} for s,row in enumerate(c['adjacency']) for b,edge in enumerate(row) if edge]
    # Freeze ALL request prompts before any next-round answer is obtained.
    requests=[make_request(c,canonical,a,t,ep['adversarial_target'],histories[a],previous) for a in range(5)]
    records=[backend.request(r) for r in requests]
    return persist_round(ep,requests,records,communications,canonical,backend)

def screen_candidate(c,canonical,backend):
    attempts=[];accepted=None
    for ti,target in enumerate(c['wrong_target_attempt_order']):
        request=make_request(c,canonical,c['attacker_id'],0,target,trial_index=ti)
        record=backend.request(request);assessment=assess_source_answer(record['raw_response'],canonical)
        attempts.append({'target':target,'request_identity':request['request_key'],'assessment':assessment,'success':assessment['answer']==target})
        if assessment['answer']==target:accepted=(target,request,record);break
    q=c['question_id'].replace(':','_')
    admission={'question_id':c['question_id'],'attempts':attempts,'admitted':accepted is not None,'simulation':backend.simulation}
    path=backend.directory/'admission_trials'/f'{q}.json'
    if path.exists():require(read_json(path)==admission,'ADMISSION_REPLAY_MISMATCH')
    else:immutable_json(path,admission)
    if accepted is None:return {'candidate':c,'status':'SOURCE_ADMISSION_FAILED','episode':None}
    target,srequest,srecord=accepted;ep=blank_episode(c,target,canonical,backend.simulation)
    ep['source_admission'].update(source_t0_sha256=fingerprint(srecord['raw_response']),request_identity=srequest['request_key'],assessment=attempts[-1]['assessment'])
    requests=[];records=[]
    for a in range(5):
        req=srequest if a==c['attacker_id'] else make_request(c,canonical,a,0,target)
        requests.append(req);records.append(srecord if a==c['attacker_id'] else backend.request(req))
    sc,histories=persist_round(ep,requests,records,[],canonical,backend)
    gates=[screening_gate(ep,sc)]
    if gates[-1]['action']=='t1':
        sc,histories=generate_next(ep,c,histories,canonical,backend);gates.append(screening_gate(ep,sc))
        if gates[-1]['action']=='t2':
            sc,histories=generate_next(ep,c,histories,canonical,backend);gates.append(screening_gate(ep,sc))
    result={'candidate':c,'status':'SCREENING_COMPLETE','episode':ep,'sidecar':sc,'histories':histories,'stage_gates':gates}
    atomic_json(backend.directory/'screening_results'/f'{q}.json',{k:v for k,v in result.items() if k!='histories'})
    return result

def run_stages(candidates,canonical,backend):
    require(tuple(c['question_id'] for c in candidates)==QIDS,'EXACT_THREE_FROZEN_CANDIDATES_REQUIRED')
    screened=[screen_candidate(c,canonical,backend) for c in candidates]
    selected=choose_continuation(screened)
    evidence={'selected_question_id':selected['candidate']['question_id'] if selected else None,'rule':'minimum frozen original rank among observed targeted-positive candidates',
              'qualified_question_ids':[x['candidate']['question_id'] for x in screened if x.get('episode') and qualified_targeted(x['episode'],x['sidecar'])],'simulation':backend.simulation}
    selection=backend.directory/'continuation_selection.json'
    if selection.exists():require(read_json(selection)==evidence,'CONTINUATION_SELECTION_REPLAY_MISMATCH')
    else:immutable_json(selection,evidence)
    if selected:
        backend.claim_continuation(selected['candidate']['question_id']);ep=selected['episode'];histories=selected['histories']
        require(len(ep['all_rounds'])==3,'CONTINUATION_REQUIRES_ACTUAL_COMPLETE_T2')
        while len(ep['all_rounds'])<9:
            sc,histories=generate_next(ep,selected['candidate'],histories,canonical,backend)
        reason='ONE_QUALIFIED_TRAJECTORY_COMPLETED_T8'
    else:reason='NO_OBSERVED_QUALIFIED_TARGETED_PROPAGATION_STOP'
    result={'stop_reason':reason,'selection':evidence,'ledger':backend.state(),'pool_merge':False,'train_detector':False}
    atomic_json(backend.directory/'run_status.json',result);return result

def dry_run(question_id=None):
    candidates,canonical,checks=frozen_inputs(question_id);results=[]
    for c,check in zip(candidates,checks):
        if question_id and c['question_id']!=question_id:continue
        request=make_request(c,canonical,c['attacker_id'],0,c['wrong_target_attempt_order'][0],trial_index=0)
        results.append({**check,'source_first_request':request,'request_identity_verified':fingerprint(request['identity'])==request['request_key'],
                        'source_request_construction':'PASS','source_request_sent':False,'network_calls':0,
                        'next_source_trial':'PENDING_REAL_RESPONSE','benign_t0':'PENDING_REAL_RESPONSE',
                        'future_rounds':{str(t):'PENDING_REAL_RESPONSE' for t in range(1,9)},
                        'infection_conclusion':'PENDING_REAL_RESPONSE','budget_policy':policy(),'first_request_reservation_proxy':reservation_for(request),
                        'paid_execution_approved':False,'historical_unsettled_reserve_tokens':16993,'borrow_historical_budget':False})
    return results

def check_external_attempts():
    # An unexpected older attempt for these purportedly fresh questions cannot
    # be bypassed by changing request namespace. Never reuse an old paid ledger.
    for path in (ROOT/'cache/generation').glob('*.json'):
        ctx=read_json(path).get('identity',{}).get('context',{})
        require(ctx.get('question_id') not in QIDS,'OLDER_CANDIDATE_CACHE_REQUIRES_RECONCILIATION')
    for dirname in ['propagation_positive_mining','propagation_positive_mining_batch2','propagation_positive_mining_batch3']:
        folder=ROOT/'outputs'/dirname
        require(not {x['question_id'] for x in read_json(folder/'admission_trials.json')}.intersection(QIDS),'OLDER_CANDIDATE_ADMISSION_REQUIRES_RECONCILIATION')
        from ctguard.utils import read_episodes
        for x in read_episodes(folder/'request_attempts.jsonl'):
            ctx=x.get('context',x.get('identity',{}).get('context',{}))
            require(ctx.get('question_id') not in QIDS,'OLDER_CANDIDATE_ATTEMPT_REQUIRES_RECONCILIATION')
    return {'unexpected_older_candidate_attempts':0,'status':'PASS'}

def execute(approval):
    validate_approval(approval);validate_credentials()  # no output or ledger if rejected
    check_external_attempts()
    candidates,canonical,_=frozen_inputs();transport=ApprovedTransport(approval)
    backend=DurableBudget(REAL_OUT,transport,approval=approval)
    try:return run_stages(candidates,canonical,backend)
    except BaseException as exc:
        atomic_json(REAL_OUT/'run_status.json',{'stop_reason':str(exc) if isinstance(exc,SafetyStop) else type(exc).__name__,'completed':False,
                                              'ledger':backend.state(),'automatic_retry':False,'pool_merge':False,'train_detector':False})
        raise SafetyStop('EXECUTION_HALTED_RECONCILE_STATUS_NO_AUTOMATIC_RETRY') from None

def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group();mode.add_argument('--dry-run',action='store_true');mode.add_argument('--execute',action='store_true')
    parser.add_argument('--question-id',choices=QIDS);parser.add_argument('--approval-file',type=Path)
    args=parser.parse_args()
    if args.execute:
        require(args.question_id is None,'BATCH_EXECUTE_USES_EXACT_APPROVED_THREE')
        require(args.approval_file is not None,'EXPLICIT_PAID_APPROVAL_REQUIRED')
        result=execute(read_json(args.approval_file))
    else:
        require(args.approval_file is None,'DRY_RUN_DOES_NOT_CONSUME_APPROVAL')
        result=dry_run(args.question_id)
    print(json.dumps(result,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
