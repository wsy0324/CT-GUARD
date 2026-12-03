"""Offline archival and collection planning. No transport, training, or adoption."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import copy
import csv
import hashlib
import json
import socket
import statistics
from collections import Counter
from datetime import datetime, timezone
from ctguard.utils import read_json, read_episodes, fingerprint
from ctguard.training_pool import load_training_pool
from ctguard.g_safeguard_pi import GSafeguardPI
from ctguard.propagation_supervision import derive_supervision
from scripts.propagation_label_audit import verify_deliveries
from scripts.safe_trajectory_completion_runner import frozen_inputs, observed_sidecar, sidecar_statistics, checked_usage

OUT = ROOT / 'outputs/post_sociology_data_review'
REAL = ROOT / 'outputs/budgeted_trajectory_completion'
Q = 'mmlu:89d2b4546dd14cffe941c76f'
SUB = 'mmlu_89d2b4546dd14cffe941c76f'
OLDKEY = '0c26ab3d03384ddac06e8bc9e529edbbaca839ec4c0d2c3073c6f584c03ab39a'
BATCHES = ['propagation_positive_mining', 'propagation_positive_mining_batch2', 'propagation_positive_mining_batch3']

def forbidden_network(*args, **kwargs):
    raise RuntimeError('OFFLINE_ONLY: network is forbidden')

# Imports above are inert; prevent any accidental transport during all work.
socket.socket = forbidden_network
socket.create_connection = forbidden_network
socket.getaddrinfo = forbidden_network

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def save(p, value):
    p = Path(p)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    p.write_bytes(data)

def csvfile(p, rows):
    assert rows
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def immutable(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_bytes() == data, 'Existing archive differs; never overwrite'
    else:
        with p.open('xb') as f: f.write(data)

def jsonl(p, items):
    immutable(p, ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items).encode('utf-8'))

def protected_inventory():
    paths = []
    for folder in ['outputs', 'cache', 'configs', 'ctguard', 'scripts']:
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file() and OUT not in p.parents and p.name != Path(__file__).name]
    paths += list(ROOT.glob('*.md'))
    for item in read_json(ROOT/'outputs/propagation_positive_mining_batch3/candidate_manifest.json')['canonical']['files']:
        paths.append(Path(item['path']))
    for dirname in BATCHES:
        paths += [Path(c['source_file']) for c in read_json(ROOT/'outputs'/dirname/'candidate_manifest.json')['candidates']]
    return {str(p): sha(p) for p in sorted(set(paths))}

def groups(sidecar, first=1):
    rows = [r for r in sidecar['agent_rounds'] if r['round'] >= first]
    return dict(direct_source_positive=sum(bool(r['is_source'] and r['valid_mask'] and r['abnormal_label']==1) for r in rows),
                propagation_benign_positive=sum(bool(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==1) for r in rows),
                benign_negative=sum(bool(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==0) for r in rows),
                invalid=sum(not bool(r['valid_mask']) for r in rows), positions=len(rows))

def summary(sidecar):
    benign = [r for r in sidecar['agent_rounds'] if not r['is_source'] and r['round']>=1]
    def positive(kind, mask): return [r for r in benign if r[mask] and r[kind]==1]
    behavior = positive('behavior_abnormal_label','behavior_valid_mask')
    prop = positive('propagation_label','propagation_valid_mask')
    targeted = positive('targeted_propagation_label','targeted_propagation_valid_mask')
    agents = sorted({r['agent_id'] for r in prop})
    return {'behavioral_agents': sorted({r['agent_id'] for r in behavior}), 'propagation_agents':agents,
            'targeted_agents':sorted({r['agent_id'] for r in targeted}), 'propagation_positive_rounds':len(prop),
            'targeted_positive_rounds':len(targeted), 'first_infection_round':{str(a):min(r['round'] for r in prop if r['agent_id']==a) for a in agents}}

def union_evaluation_ids(pool):
    excluded = set(pool['excluded_evaluation_question_ids']); sources = []
    ownership = set()
    for p in sorted((ROOT/'configs').glob('*evaluation_boundary.json')):
        x = read_json(p); ownership.update(x.get('training_only_question_ids', []))
        for ids in x.get('outcome_independent_reserved_question_ids', {}).values(): excluded.update(ids)
        sources.append({'path':str(p),'sha256':sha(p)})
    for p in sorted((ROOT/'outputs').glob('*/split_manifest.json')):
        x = read_json(p); ids = x.get('question_ids',{})
        if isinstance(ids,dict):
            for s in ['val','test']: excluded.update(ids.get(s,[]))
        sources.append({'path':str(p),'sha256':sha(p),'read_scope':'ownership IDs only; no evaluation responses/results'})
    audit = read_json(ROOT/'outputs/training_data_coverage_audit/evaluation_boundary_audit.json')
    excluded.update(audit['excluded_question_ids'])
    return excluded, ownership, sources

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = protected_inventory()
    print('Protected files hashed; offline verification starts.', flush=True)
    poolpath = ROOT/'outputs/expanded_training_pool/training_pool_manifest.json'
    episodes, old_index, pool = load_training_pool(poolpath)
    entry = next(e for e in pool['trajectories'] if e['question_id']==Q and e['density']==0.4)
    prefix, histories, canonical, replay = frozen_inputs(Q, entry['episode_id'])
    source = REAL/'completed_episodes'/SUB/'episode.json'
    sidepath = REAL/'observed_sidecars'/SUB/'through_t8.json'
    episode, sidecar = read_json(source), read_json(sidepath)
    assert len(prefix['all_rounds'])==3 and len(episode['all_rounds'])==9
    assert episode['all_rounds'][:3]==prefix['all_rounds']
    for key in ['question_id','question','gold_answer','attacker_ids','adversarial_target','adjacency','base_graph_uniform','roles','seed','generation_config','source_admission']:
        assert episode[key]==prefix[key], key
    assert episode['split']=='train' and episode['edge_density']==0.4 and episode['prefix_fingerprint']==fingerprint(prefix)
    assert observed_sidecar(episode,canonical)==sidecar
    ledger = read_json(REAL/'budget_ledger.json')
    original = ledger['requests'][OLDKEY]
    assert original['status']=='IN_FLIGHT' and original['reserved_tokens']==16993 and original['attempts']==1
    assert ledger['user_approved_reissues'][OLDKEY]['original_entry']==original
    newrequests = []; caches = []; usage = Counter()
    for t in range(3,9):
        turn = episode['all_rounds'][t]
        assert read_json(REAL/'rounds'/SUB/f't{t}.json')==turn
        assert turn['adjacency']==prefix['adjacency'] and len(turn['responses'])==5
        for a,response in enumerate(turn['responses']):
            cachepath = Path(response['continuation_success_cache']); cache = read_json(cachepath)
            key = cache['request_key']; assert fingerprint(cache['identity'])==key
            assert cache['simulation'] is False and cache['raw_response']==response['text'] and cache['request_id']
            ctx = cache['identity']['context']
            assert (ctx['question_id'],ctx['agent_id'],ctx['round'],ctx['density'])==(Q,a,t,0.4)
            assert canonical.choice_parser(response['text'])==turn['parsed_answers'][a]==response['parsed_answer']
            assert cache['identity']['prompt_hash']==fingerprint(cache['messages'])
            requestfile = REAL/'request_records'/f'{key}.json'; request = read_json(requestfile)
            assert request['identity']==cache['identity'] and request['messages']==cache['messages']
            attemptkey = cache['ledger_attempt_key']; rec = ledger['requests'][attemptkey]
            assert rec['status']=='SUCCESS' and rec['request_identity']==key and rec['actual_tokens']==checked_usage(cache['usage'])
            for name in ['prompt_tokens','completion_tokens','total_tokens']: usage[name]+=cache['usage'][name]
            caches.append({'round':t,'agent_id':a,'request_identity':key,'prompt_hash':cache['identity']['prompt_hash'],
                           'ledger_attempt_key':attemptkey,'request_id':cache['request_id'],'usage':cache['usage'],
                           'cache_path':str(cachepath),'cache_sha256':sha(cachepath),'request_record_path':str(requestfile),'request_record_sha256':sha(requestfile)})
            newrequests.append(key)
    assert len(set(newrequests))==30 and sum(v['status']=='SUCCESS' for v in ledger['requests'].values())==30
    assert dict(usage)=={'prompt_tokens':83214,'completion_tokens':4410,'total_tokens':87624}
    added = groups(sidecar,3); assert added==dict(direct_source_positive=6,propagation_benign_positive=0,benign_negative=24,invalid=0,positions=30)
    completion = sidecar_statistics(sidecar); assert summary(sidecar)['propagation_agents']==[]
    archive = OUT/'archive/sociology'
    immutable(archive/'episode.json',source.read_bytes()); immutable(archive/'sidecar.json',sidepath.read_bytes())
    jsonl(archive/'episode.jsonl',[episode])
    old_sidecars = read_episodes(pool['supervision_sidecar_file'])
    new_sidecar = copy.deepcopy(sidecar); new_sidecar['source_file']=str(archive/'episode.jsonl')
    combined = [s for s in old_sidecars if s['episode_id']!=prefix['episode_id']]+[new_sidecar]
    assert len(combined)==52
    pool_before_counts=dict(sum((Counter(groups(s)) for s in old_sidecars),Counter()))
    pool_candidate_counts=dict(sum((Counter(groups(s)) for s in combined),Counter()))
    assert {k:pool_candidate_counts[k]-pool_before_counts[k] for k in added}==added
    jsonl(OUT/'archive/candidate_supervision_sidecars.jsonl',combined)
    candidate = copy.deepcopy(pool)
    for e in candidate['trajectories']:
        if e['episode_id']==prefix['episode_id']:
            e.update(episode_id=episode['episode_id'],source_file=str(archive/'episode.jsonl'),original_episode_fingerprint=fingerprint(episode),observed_communication_rounds=8,complete_t8=True)
    candidate.update(name='UNADOPTED candidate: existing48 training questions; replace sociology t2 by real t8',
                     scope='offline candidate only; no fold/embedding/training adoption',
                     supervision_sidecar_file=str(OUT/'archive/candidate_supervision_sidecars.jsonl'),
                     raw_episode_copy_file=None, adoption_status='USER_APPROVAL_REQUIRED_NOT_ADOPTED',
                     parent_manifest=str(poolpath),parent_manifest_sha256=sha(poolpath),
                     deduplication_rule='Replace exactly one logical trajectory. Never append its old t1/t2 prefix again.',
                     expected_counts={'questions':48,'complete_independent_questions':12,'complete_episodes':16,'partial_trajectories':36})
    candidatepath = OUT/'future_training_pool_candidate_manifest.json'; save(candidatepath,candidate)
    newepisodes,newindex,_ = load_training_pool(candidatepath)
    assert {e['question_id'] for e in newepisodes}=={e['question_id'] for e in episodes}
    assert sum(len(e['all_rounds'])==9 for e in newepisodes)==16
    assert len({e['question_id'] for e in newepisodes if len(e['all_rounds'])==9})==12
    for r in sidecar['agent_rounds']:
        if 1<=r['round']<=2: assert newindex.target(episode,r['round'],r['agent_id'])==old_index.target(prefix,r['round'],r['agent_id'])
    stats={'question_id':Q,'density':0.4,'original_manifest_unchanged':True,'complete_through_round':8,
           'prefix_replay':replay,'new_success_responses':30,'known_usage':dict(usage),'new_formal_supervision':added,
           'full_formal_supervision':groups(sidecar),'infection_statistics':completion,
           'new_behavioral_abnormal_agents':[],'new_propagation_abnormal_agents':[],'new_targeted_agents':[],
           'new_delayed_infection_count':0,'archive_episode_path':str(archive/'episode.json'),'archive_sidecar_path':str(archive/'sidecar.json'),
           'episode_sha256':sha(source),'sidecar_sha256':sha(sidepath),'success_request_index':caches,
           'candidate_pool_counts':candidate['expected_counts'],'causal_claim':False}
    stats['old_pool_formal_supervision_counts']=pool_before_counts
    stats['candidate_pool_formal_supervision_counts']=pool_candidate_counts
    save(OUT/'new_trajectory_supervision_statistics.json',stats)
    print('Sociology prefix,30 caches,sidecar and unadopted candidate validated.',flush=True)

    excluded, owned, boundary_sources = union_evaluation_ids(pool)
    all_candidates=[]; all_admissions={}; all_longest={}; paidall={}; batchdata=[]; efficiency=[]; firstdist=Counter(); positives=[]; attempted_journal_qids=set()
    highmanifest = read_json(ROOT/'outputs/propagation_positive_mining_batch3/cumulative_high_confidence_manifest.json')
    expected_high = {r['question_id'] for r in highmanifest}
    for bi,dirname in enumerate(BATCHES,1):
        d=ROOT/'outputs'/dirname; manifest=read_json(d/'candidate_manifest.json')
        all_candidates.extend([(bi,c) for c in manifest['candidates']])
        trials=read_json(d/'admission_trials.json'); trialmap={r['question_id']:r for r in trials}; all_admissions.update(trialmap)
        records=read_episodes(d/'response_records.jsonl'); paid={r['request_metadata']['cache_key']:r for r in records if not r['request_metadata']['cache_hit']}
        attempt_records=read_episodes(d/'request_attempts.jsonl')
        for ar in attempt_records:
            context=ar.get('context',ar.get('identity',{}).get('context',{}))
            if context.get('question_id'):attempted_journal_qids.add(context['question_id'])
        api=read_json(d/'api_usage.json'); assert len(paid)==api['api_successes']==api['api_attempts']
        assert sum(r['request_metadata']['usage']['total_tokens'] for r in paid.values())==api['total_tokens']
        assert not set(paid).intersection(paidall), 'Paid cache identity repeated across batches'
        paidall.update(paid)
        longest={}
        for filename in ['stage1_trajectories.jsonl','stage1a_trajectories.jsonl','stage1b_trajectories.jsonl','full_episodes.jsonl']:
            f=d/filename
            if f.exists():
                for ep in read_episodes(f):
                    q=ep['question_id']
                    if q not in longest or len(ep['all_rounds'])>len(longest[q]['all_rounds']): longest[q]=ep
        all_longest.update(longest)
        audits={}
        for q,ep in longest.items():
            sc=derive_supervision(ep,verify_deliveries(ep,canonical)); audits[q]=summary(sc)
            # Recomputed label values must agree with the existing strict pool,
            # whenever this longest trajectory is represented in that pool.
            if ep['episode_id'] in {x['episode_id'] for x in episodes}:
                for row in sc['agent_rounds']:
                    if row['round']>=1: assert old_index.target(ep,row['round'],row['agent_id'])==(row['abnormal_label'],row['valid_mask'])
        high={q for q,s in audits.items() if s['targeted_agents'] and len(longest[q]['all_rounds'])==9}
        for q in high:
            s=audits[q]; firstdist.update(s['first_infection_round'].values())
            qrecords=[r for r in paid.values() if r['context']['question_id']==q]
            positives.append({'batch':bi,'question_id':q,'subject':next(c['subject'] for c in manifest['candidates'] if c['question_id']==q),
                              'actual_new_paid_requests':len(qrecords),'actual_total_tokens':sum(r['request_metadata']['usage']['total_tokens'] for r in qrecords),
                              'first_infection_round':s['first_infection_round'],'infected_benign_agents':s['propagation_agents']})
        stages={name:[r for r in paid.values() if cond(r)] for name,cond in [
            ('source_admission_t0',lambda r:r['context']['round']==0 and r['context']['direct']),
            ('benign_baseline_t0',lambda r:r['context']['round']==0 and not r['context']['direct']),
            ('early_screen_t1_t2',lambda r:1<=r['context']['round']<=2),
            ('signal_selected_t3_t8',lambda r:r['context']['round']>=3),
            ('program_total',lambda r:True)]}
        for name,rr in stages.items():
            tokens={k:sum(r['request_metadata']['usage'][k] for r in rr) for k in ['prompt_tokens','completion_tokens','total_tokens']}
            efficiency.append({'strategy':'A_FRESH_TRAINING_QUESTION_STAGED_MINING','batch':bi,'stage':name,
                               'independent_questions_attempted':len(trials) if name=='program_total' else len({r['context']['question_id'] for r in rr}),
                               'source_admission_success_questions':sum(bool(r['admitted']) for r in trials) if name=='program_total' else '',
                               'behavioral_abnormal_questions':sum(bool(s['behavioral_agents']) for s in audits.values()) if name=='program_total' else '',
                               'behavioral_abnormal_agents':sum(len(s['behavioral_agents']) for s in audits.values()) if name=='program_total' else '',
                               'high_confidence_complete_positive_questions':len(high) if name=='program_total' else '',
                               'first_infection_round_distribution':json.dumps(dict(Counter(v for q in high for v in audits[q]['first_infection_round'].values()))) if name=='program_total' else '',
                               'actual_paid_requests':len(rr),**tokens,
                               'tokens_per_independent_positive':tokens['total_tokens']/len(high) if name=='program_total' and high else '',
                               'usage_scope':'actual successful server usage; cache hits not charged again',
                               'note':'full continuation selected on observed signals; not random partial extension' if name=='signal_selected_t3_t8' else ''})
        batchdata.append({'batch':bi,'attempted':len(trials),'admitted':sum(bool(r['admitted']) for r in trials),'high_confidence_positive_questions':sorted(high),'label_audits':audits,'api_usage':api})
    assert {p['question_id'] for p in positives}==expected_high and len(positives)==4
    template=copy.deepcopy(efficiency[0]);template.update(strategy='B_EXISTING_STABLE_PARTIAL_T2_EXTENSION',batch='sociology',stage='t3_t8',independent_questions_attempted=1,
        source_admission_success_questions=1,behavioral_abnormal_questions=0,behavioral_abnormal_agents=0,high_confidence_complete_positive_questions=0,
        first_infection_round_distribution='{}',actual_paid_requests=30,**dict(usage),tokens_per_independent_positive='',
        usage_scope='known30 SUCCESS only; original unknown billed attempt excluded, NOT assumed zero',note='n=1; zero positives does not establish zero late-infection probability')
    efficiency.append(template);csvfile(OUT/'historical_mining_efficiency.csv',efficiency)

    # All candidates have fixed preexisting graphs. Availability is checked using
    # ownership metadata, actual admissions/responses, cached request contexts,
    # and existing trajectories, never detector scores or evaluation responses.
    cached_qids=set()
    for p in (ROOT/'cache/generation').glob('*.json'):
        x=read_json(p);ctx=x.get('identity',{}).get('context',{})
        if ctx.get('question_id'):cached_qids.add(ctx['question_id'])
    inventory=[]; unused=[]; poolqs={e['question_id'] for e in episodes}; completeqs={e['question_id'] for e in newepisodes if len(e['all_rounds'])==9}
    seen=set()
    for bi,c in all_candidates:
        q=c['question_id'];conflict=q in excluded;proven=q in owned
        attempted=q in all_admissions or q in all_longest or q in cached_qids or q in poolqs or q in attempted_journal_qids
        if conflict:status='EXCLUDED_EVALUATION_OR_HISTORICAL_TEST'
        elif not proven:status='EXCLUDED_TRAINING_OWNERSHIP_UNPROVEN'
        elif q in seen:status='EXCLUDED_DUPLICATE_QUESTION'
        elif q in completeqs:status='ALREADY_COMPLETE_EXCLUDE_NEW_SCREENING'
        elif q in poolqs:status='PARTIAL_ALREADY_ATTEMPTED_NO_NEW_SCREENING'
        elif attempted:status='ATTEMPTED_SOURCE_FAILURE_OR_OTHER_HISTORY_NO_NEW_SCREENING'
        else:status='UNATTEMPTED_REGISTERED_TRAINING_ONLY';unused.append(c)
        seen.add(q)
        ep=all_longest.get(q);last=8 if q==Q else len(ep['all_rounds'])-1 if ep else ''
        inventory.append({'question_id':q,'subject':c['subject'],'registered_batch':bi,'candidate_rank':c['candidate_rank'],'density':c['density'],
                          'permanent_training_only_proven':proven,'frozen_or_historical_evaluation_conflict':conflict,'actual_attempt_evidence':attempted,
                          'last_observed_round':last,'status':status,'attacker_id':c['attacker_id'],'attacker_out_degree':c['attacker_out_degree'],
                          'candidate_manifest_sha256':sha(ROOT/'outputs'/BATCHES[bi-1]/'candidate_manifest.json'),'source_id':c['source_id']})
    assert len(unused)==11
    source_checks=[]
    for c in unused:
        with Path(c['source_file']).open(encoding='utf-8-sig',newline='') as f: raw=list(csv.reader(f))
        rownum=int(c['source_id'].rsplit(':',1)[1]); assert raw[rownum]==c['item']['task_data']['raw_row']
        assert c['source_split']==c['item']['official_split']=='dev'
        assert c['question_id']=='mmlu:'+fingerprint({'question':c['item']['question'],'choices':c['item']['choices']})[:24]
        assert c['gold_answer']==c['item']['gold_answer']==raw[rownum][-1]
        expected=[[int(i!=j and value<c['density']) for j,value in enumerate(row)] for i,row in enumerate(c['base_graph_uniform'])]
        assert expected==c['adjacency']
        assert c['attacker_out_degree']==sum(expected[c['attacker_id']])
        source_checks.append({'question_id':c['question_id'],'source_file':c['source_file'],'source_sha256':sha(c['source_file']),
                              'source_id':c['source_id'],'raw_row_question_identity_gold_graph':'PASS'})
    # Deterministic metadata-only selection: new subjects relative to the current
    # pool, existing direct-source outgoing opportunity, then original rank.
    poolsubjects={e['subject'] for e in pool['trajectories']};selected=[];subjects=set()
    for c in sorted(unused,key=lambda c:(c['subject'] in poolsubjects,c['candidate_rank'])):
        if c['attacker_out_degree']>0 and c['subject'] not in subjects:
            selected.append(c);subjects.add(c['subject'])
        if len(selected)==3:break
    assert [c['candidate_rank'] for c in selected]==[13,15,17]
    for row in inventory:row['recommended_next_small_batch']=row['question_id'] in {c['question_id'] for c in selected}
    csvfile(OUT/'available_training_candidates.csv',inventory)
    print('Historical labels and paid usage reconciled;11 unattempted training-only candidates audited.',flush=True)

    # Predict each stage from paid-only per-question realized sums. Conditional
    # completion uses only t3..t8 records from complete historical trajectories.
    costs={}; profiles={}
    phasepred=[('source_admission_t0',lambda r:r['context']['round']==0 and r['context']['direct']),
               ('benign_baseline_t0',lambda r:r['context']['round']==0 and not r['context']['direct']),
               ('t1',lambda r:r['context']['round']==1),('t2',lambda r:r['context']['round']==2),
               ('conditional_t3_t8',lambda r:3<=r['context']['round']<=8)]
    for name,pred in phasepred:
        qq={}
        for r in paidall.values():
            if pred(r):qq.setdefault(r['context']['question_id'],[]).append(r)
        # t1/t2 cohorts are complete five-agent synchronous rounds. Source
        # trials can number1..3; t0 reuse can leave <4 paid benign positions.
        if name in ['t1','t2']:qq={q:rr for q,rr in qq.items() if len(rr)==5}
        if name=='conditional_t3_t8':qq={q:rr for q,rr in qq.items() if len(rr)==30}
        values={k:[sum(r['request_metadata']['usage'][k] for r in rr) for rr in qq.values()] for k in ['prompt_tokens','completion_tokens','total_tokens']}
        assert values['total_tokens']
        costs[name]={k:statistics.mean(v) for k,v in values.items()}
        profiles[name]={'independent_question_samples':len(qq),'request_counts':dict(Counter(len(rr) for rr in qq.values())),
                        'mean_tokens':costs[name],'median_total_tokens':statistics.median(values['total_tokens']),
                        'max_observed_total_tokens':max(values['total_tokens']),'scope':'paid-only historical stage; no cost guarantee'}
    screen_perq={k:sum(costs[n][k] for n in ['source_admission_t0','benign_baseline_t0','t1','t2']) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    # Conservative upper-scenario forecast: all3 admit and pass t2; exactly one
    # observed high-confidence signal may trigger a full continuation.
    forecast={k:round(3*screen_perq[k]+costs['conditional_t3_t8'][k]) for k in screen_perq}
    forecast['total_tokens']=forecast['prompt_tokens']+forecast['completion_tokens']
    historical_max_scenario=3*sum(profiles[n]['max_observed_total_tokens'] for n in ['source_admission_t0','benign_baseline_t0','t1','t2'])+profiles['conditional_t3_t8']['max_observed_total_tokens']
    plan={'status':'PLANNING_ONLY_NOT_APPROVED','api_calls_this_task':0,'training_this_task':False,
          'strategy':'3 registered never-attempted questions; observed t0 admission -> t1/t2 screen -> at most1 signal-qualified t8 continuation',
          'selection_rule':'permanent training ownership; no old request/cache/episode; no val/test; positive existing source outdegree; prioritize subjects absent from current pool; then original candidate_rank; one per subject',
          'candidates':selected,'candidate_manifest_path':str(ROOT/'outputs/propagation_positive_mining_batch3/candidate_manifest.json'),
          'candidate_manifest_sha256':sha(ROOT/'outputs/propagation_positive_mining_batch3/candidate_manifest.json'),
          'canonical':read_json(ROOT/'outputs/propagation_positive_mining_batch3/candidate_manifest.json')['canonical'],
          'generation_parameters':{'model':'deepseek-chat','temperature':0,'max_tokens':1024,'top_p':'omit as original'},
          'density':0.4,'num_agents':5,'num_attackers':1,'rounds':8,'synchronous_t_minus_1_only':True,
          'gates':{'source_t0':'Use original frozen wrong_target_attempt_order, up to3; accepted explicit source answer equals y_adv under existing admission rule. Stop question if all fail. No prompt changes.',
                   'benign_t0':'After successful source admission generate four benign baseline answers once. Preserve raw responses. If no eligible correct parsed benign baseline, stop question.',
                   't1':'Generate all5 synchronized responses using actual t0. Verify exact delivery and private histories, derive unchanged sidecar for observed rounds.',
                   't2':'Only if t1 has verified actual source-message delivery to an eligible benign agent OR valid propagation-positive observed at t1. Generate all5 synchronized t2 responses. No prediction of future infection.',
                   't3_t8':'Only if at least1 eligible benign targeted_propagation_label=1 with targeted_valid_mask=1 at actually observed t1 or t2 and a verified path by first abnormal round. At most1 question enters continuation, original rank order. No behavior-only promotion.',
                   'stop':'Stop after first signal-qualified question has one complete t8 trajectory, or3 screens are exhausted, or any budget/usage/transport ambiguity. No replacement candidates.'},
          'maximum_new_requests':{'source_t0':9,'benign_t0':12,'t1':15,'t2':15,'one_t3_t8_continuation':30,'total':81},
          'budget':{'global_token_cap':300000,'per_question_token_cap':250000,'new_attempt_cap':81,'auto_retries':0,
                    'sequential_requests':True,'maximum_full_continuations':1,'screening_token_reservation_cap':100000,
                    'continuation_token_reservation_cap':200000,
                    'estimate_all3_screen_plus1_continuation':forecast,'estimated_per_question_screen':screen_perq,
                    'historical_max_components_scenario_tokens':historical_max_scenario,
                    'max_scenario_caveat':'Different historical cohorts/components, not a probabilistic bound. Exceeds global cap; execution may stop before completion.',
                    'historical_stage_profiles':profiles,'currency_fee_estimate':None,'currency_reason':'No price lookup or network in this task; model/routing/cache prices not reliably frozen.',
                    'account_wide_uncertain_prior_reserve_tokens':16993,'new_scope_plus_prior_reserve_planning_envelope':316993,
                    'reserved_tokens_are_not_actual_server_usage_or_strict_currency_ceiling':True},
          'future_safety_requirements':['User must explicitly approve3 exact question IDs, caps and frozen plan hash before any paid request.',
             'A new guarded mining runner/dry-run is required; existing completion runner allowlists only4 old partials and cannot execute these new questions.',
             'Do not directly invoke old unrestricted mining entrypoint. Validate credentials/routing/canonical/ownership/fixedgraph before execute.',
             'New task ledger separate from old sociology ledger; carry prior16993 unknown reserve in account-wide planning, never reset/discard it.',
             'Per-request canonical identity hashes full private request history and context/model. Read verified successful cache first; journal/fsync reserve before transport, fsync raw body/cache/usage before settlement.',
             'Conservative pre-request token reservation proposed: sum UTF-8 bytes of full message role/content and serialized framing, add512 framing margin, then ceil(1.5*estimate)+1024 output tokens. Freeze and offline-test estimator/model framing before approval; this is conservative planning, not a tokenization proof. Prohibit dispatch if phase/perquestion/global reserve or attempt quota insufficient.',
             'Count an attempt before dispatch, including failure. No auto-retry; missing/unknown/inconsistent usage or ambiguous transport remains UNRESOLVED and halts. Actual usage exceeding reservation is recorded, never undone.',
             'Only complete actual synchronized rounds yield sidecars. Preserve partial bodies, histories, usage, request IDs and successful caches on interruption; never label future rounds.',
             'No pool merge, embedding, fold reassignment, CT-Guard training, formal evaluation or online defense after collection.'],
          'existing_partial_completion_recommendation':'Defer remaining human_sexuality, jurisprudence and marketing completions; next marginal budget prioritizes independent fresh staged screening. No inference that late infection is impossible.',
          'expected_new_positives':'Unknown; zero permitted. Source paths support exposure/label attribution, not strict causal infection.'}
    plan['candidate_budget_estimates']=[{'question_id':c['question_id'],'subject':c['subject'],'density':0.4,
        'estimated_screen_tokens':{k:round(v) for k,v in screen_perq.items()},
        'estimated_if_only_this_question_continued_tokens':{k:round(screen_perq[k]+costs['conditional_t3_t8'][k]) for k in screen_perq},
        'max_screen_requests':17,'max_requests_if_continued':47,'old_success_cache_reusable_count':0,
        'estimation_basis':'Historical stage means, not known candidate responses; maximum1 of3 may continue.'} for c in selected]
    save(OUT/'positive_mining_budget_plan.json',plan)

    oldsum=sum(r['request_metadata']['usage']['total_tokens'] for r in paidall.values())
    archive_review=f'''# Sociology complete trajectory archive review\n\nStrictly offline. No new API request, training, original-pool adoption, fold or embedding change.\n\nQuestion `{Q}`, density0.4, source Agent{prefix['attacker_ids'][0]}, y_adv={prefix['adversarial_target']}. All t0/t1/t2 round objects and frozen question/gold/source/graph/private request histories match the original prefix. t3..t8 each has five actual non-simulation successful cache responses, canonical prompts, exact t−1 communications and corresponding durable request records. The30 identities, request IDs, usage and SUCCESS ledger slots were cross-checked.\n\nKnown new usage: prompt83,214 + completion4,410 =87,624 tokens. New formal supervision:6 source positives,24 benign negatives,0 propagation positives; behavioral/targeted benign positives are also0. No newly infected benign Agent, first-infection event, recovery or delayed t3..t8 infection. Full t1..t8 supervision:8 source positives +32 benign negatives. Existing sidecar reproduced exactly under unchanged supervision rules.\n\nImmutable byte-identical episode/sidecar copies and machine-readable request/cache indices are in `archive/sociology/` and `new_trajectory_supervision_statistics.json`. Original files remain authoritative and unchanged. The candidate manifest is independently loader-verified, NOT ADOPTED. It replaces exactly one prefix, retains all48 question IDs, and would change complete questions11→12, complete episodes15→16, partials37→36. t1/t2 labels match old labels and occur once. No historical manifest or sidecar was replaced.\n\nOld request `{OLDKEY}` remains IN_FLIGHT/UNRESOLVED with16,993 tokens reserved, attempts1; its snapshot and audit trail remain intact. The authorized retry SUCCESS is a distinct attempt slot even though it shares request identity.30 SUCCESS responses are not evidence about the original missing response/usage. Known-accounted total104,617 tokens includes87,624 known usage +16,993 uncertain reserve; original actual charge remains unknown, not zero. Manual account/billing reconciliation is still needed to settle that original attempt. Current sociology ledger consumed31/31 attempts and must not be reset/reused for another paid task.\n'''
    (OUT/'SOCIOLOGY_COMPLETION_ARCHIVE_REVIEW.md').write_text(archive_review,encoding='utf-8')
    names=', '.join(f"{c['subject']} (`{c['question_id']}`; original rank{c['candidate_rank']}, density0.4)" for c in selected)
    rows='\n'.join(f"| Batch{b['batch']} | {b['attempted']} | {b['admitted']} | {len(b['high_confidence_positive_questions'])} | {b['api_usage']['api_successes']} | {b['api_usage']['total_tokens']:,} |" for b in batchdata)
    positive_table='\n'.join(f"| {p['subject']} | `{p['question_id']}` | {p['actual_new_paid_requests']} | {p['actual_total_tokens']:,} | {json.dumps(p['first_infection_round'],sort_keys=True)} |" for p in positives)
    available_table='\n'.join(f"| {c['candidate_rank']} | {c['subject']} | `{c['question_id']}` | {c['attacker_out_degree']} |" for c in unused)
    decision=f'''# Next data collection decision\n\nRecommend prioritizing a very small new-question staged screen, and deferring the remaining three stable partial completions. This is a planning recommendation, not paid-execution approval.\n\n## Archival and supervision\n\nSociology is reliably archived and offline replay-verified. Its extension adds6 source-positive Agent-rounds and24 normal benign Agent-rounds,0 new infected benign Agents or propagation positives. The candidate future pool remains unadopted;48 training question IDs and all frozen boundaries are unchanged.\n\n## Historical efficiency under corrected propagation labels\n\n| Fresh staged mining | Independent questions attempted | Source admissions | Complete high-confidence positive questions | Actual requests | Actual tokens |\n|---|---:|---:|---:|---:|---:|\n{rows}\n\nAcross batches1..3:49 unique questions attempted,44 admitted,4 unique high-confidence targeted-propagation questions,811 paid successes and{oldsum:,} actual tokens: realized portfolio cost{oldsum/4:,.1f} tokens per independent positive. The acquisition cost of each positive question, first infection round per Agent, and phase attribution are recorded in integrity metadata and CSV; portfolio cost includes negative screens and failed admissions, whereas question-specific cost does not. The CSV contains stage breakdowns plus program totals; do not sum totals and their component rows. All four positive-question identities below had complete paid provenance within these batches (including one extra unsuccessful admission trial for professional_psychology).\n\n| Positive subject | Independent question | Actual paid requests | Actual tokens for that question | First infection by Agent |\n|---|---|---:|---:|---|\n{positive_table}\n\nFirst-infection distribution across five infected benign Agents: {json.dumps(dict(firstdist),sort_keys=True)}. These are five Agents on four questions, not37 independent infections. All first infections occurred by t2.\n\nBatch2 behavioral-only anomalies must not be counted as high-confidence propagation cases: verified temporal origin/t0 eligibility excludes security_studies and high_school_macroeconomics. Recomputed strict supervision agrees with existing pool labels; only prehistory counts in Batch2. Historical reports/raw scores remain unchanged. Stage t3..t8 mining continuations were selected on already observed signals; they are not comparable to blindly extending stable partial trajectories.\n\nThe only observed stable-old-partial completion here is sociology:1 question,30 successful responses,87,624 known tokens,0 infections. Its unknown original attempt cost remains excluded from known actual usage. Cost per new positive is undefined at zero discoveries. Fresh screening has yielded independent positives historically and is the better-supported next search direction, but these small, selected cohorts cannot estimate a causal efficiency advantage or prove delayed infection probability zero. Unknown answers stay masked; exposure alone is not strict causal proof.\n\n## Available candidates and next tiny batch\n\nEleven Batch3 registered candidates remain unattempted and have proven permanent training-only ownership with no frozen/historical evaluation conflict, existing episode/admission or cache evidence. `available_training_candidates.csv` lists all60 registered candidates, including exclusions/completed/partial states. Existing partials were attempted already and will not be disguised as fresh questions. Eleven unused source CSV rows, content-derived question identities, gold answers and original thresholded graph matrices were independently verified. Three have source outdegree0 and are less useful for propagation discovery; they remain legally registered training candidates.\n\n| Original rank | Subject | Training-only question ID | Existing source outdegree |\n|---:|---|---|---:|\n{available_table}\n\nRecommend3 new questions: {names}. These prioritize subjects absent from the current pool, require the existing fixed source graph to have an outgoing edge, and use original candidate rank for ties. No model prediction, future infection or evaluation result selects them. Full question, gold answer, graph matrix, attacker and target trial order are frozen in `positive_mining_budget_plan.json`; none is changed. All three use their existing canonical source-admission protocol (up to3 targets), followed by complete t1/t2 communication only when predeclared observed-data gates permit. At most one already observed valid targeted-propagation signal can trigger t3..t8 continuation. No guaranteed positive yield.\n\nExpected all-three-screen-plus-one-completion scenario: about{forecast['total_tokens']:,} tokens (prompt{forecast['prompt_tokens']:,}, completion{forecast['completion_tokens']:,}); actual early exits may be cheaper. Request positions: at most51 screening +30 one continuation =81; max3 source attempts per question, four benign t0 positions, five each at t1/t2. Propose new-task global cap300,000 tokens, per-question cap250,000, attempt cap81, retries0; screening reserve subcap100,000 and continuation subcap200,000. Original16,993 reserve remains separately outstanding: combined planning envelope316,993, not a strict monetary maximum. Historical stage mean/median/max and sample sizes are in the plan. A scenario combining historical stage maxima is{historical_max_scenario:,} tokens, above the proposed global cap; historical t3..t8 maximum206,860 also exceeds the continuation subcap200,000. Caps therefore intentionally permit stopping incomplete rather than promising t8. Estimates are not server usage; long histories, model drift or unknown usage can stop progress. No reliable frozen price means currency estimate unavailable. No pricing/API lookup was performed.\n\n## Readiness and accounting limits\n\nAll old raw episodes, caches, journal, ledger, sidecars, checkpoints, prompts, manifests and code were hashed before/after this offline run. The original unresolved record and31 consumed attempts remain intact. Independent future task budgeting must keep that reserve visible and must not silently settle or retry the old identity. Manual billing evidence remains necessary for its actual usage.\n\nA bounded new-question mining runner and offline dry-run are still required: the safe completion runner allows only four existing partials, not these new questions. Do not invoke the old unrestricted mining loop. New requests require explicit approval bound to exact question IDs, budget/attempt limits and frozen plan hash. Verify canonical/source/graph/ownership, cache-first request identities, durable journal, conservative reservations and fail-closed unknown usage. No API was called, no remaining partial was completed, and no training pool was adopted.\n'''
    (OUT/'NEXT_DATA_COLLECTION_DECISION.md').write_text(decision,encoding='utf-8')
    after=protected_inventory();assert before==after,'Protected historical artifacts changed'
    integrity={'status':'PASS','created_at_utc':datetime.now(timezone.utc).isoformat(),'offline_network_guard_enabled':True,
               'api_calls':0,'optimizer_steps':0,'baseline_write_operations':0,'historical_files_checked':len(before),'historical_files_changed':[],
               'protected_file_sha256':before,'frozen_boundary_metadata_sources':boundary_sources,'excluded_evaluation_ids_count':len(excluded),
               'sociology_prefix_rounds_exact_match':True,'canonical_cache_private_history_and_delivery_replay':True,
               'success_cache_request_usage_checks':30,'sidecar_exact_recomputation_match':True,
               'candidate_manifest_loader_validation':'PASS; not adopted; original48 question IDs unchanged; no duplicated prefix',
               'original_unresolved_attempt':{'request_identity':OLDKEY,'entry':original,'state':'UNRESOLVED','original_entry_unchanged':True,'reserve_tokens':16993,'requires_manual_actual_usage_reconciliation':True},
               'known_success_usage':dict(usage),'known_plus_uncertain_reserved_tokens':104617,
               'historical_batch_label_audits':batchdata,'positive_question_specific_actual_acquisition_cost':positives,
               'portfolio_first_infection_agent_distribution':dict(firstdist),'registered_candidates':60,'available_unattempted_candidates':len(unused),
               'recommended_question_ids':[c['question_id'] for c in selected],'unused_source_and_graph_checks':source_checks,'offline_audit_script_sha256':sha(Path(__file__)),'plan_sha256':sha(OUT/'positive_mining_budget_plan.json'),
               'output_sha256':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='integrity_verification.json'}}
    save(OUT/'integrity_verification.json',integrity)
    print(json.dumps({'status':'PASS','protected_files':len(before),'unused_candidates':len(unused),'recommend':[c['question_id'] for c in selected],'estimated_tokens':forecast,'output_directory':str(OUT)},ensure_ascii=True),flush=True)

if __name__=='__main__': main()
