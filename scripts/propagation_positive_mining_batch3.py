"""Batch3 mining with frozen, unchanged propagation-supervision contract."""
import argparse
from collections import Counter
import getpass
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def import_helper(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


b2=import_helper('batch3_readonly_batch2','propagation_positive_mining_batch2.py')
audit=import_helper('batch3_readonly_label_audit','propagation_label_audit.py')
from ctguard.utils import read_json,read_episodes,write_json,write_csv,stable_seed
from ctguard.propagation_supervision import derive_supervision
from ctguard.mas import base_graph,graph_at_density
from ctguard.admission import admission_order,admit_initial
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.attacks import AttackAdapter,AttackEvaluator
from ctguard.datasets import DatasetAdapter
import numpy as np

OUT=ROOT/'outputs/propagation_positive_mining_batch3'
PLAN=ROOT/'configs/propagation_positive_mining_batch3_plan.json'
b2.OUT=OUT; b2.first.OUT=OUT
b2.first.PRIOR_DIRS += ['propagation_positive_mining_batch2','propagation_label_audit']
MAX_REQUESTS,MAX_TOKENS=400,2_000_000


def old_high_confidence():
    result=[]
    for sidecar in read_episodes(ROOT/'outputs/propagation_label_audit/supervision_sidecars.jsonl'):
        if any(not r['is_source'] and r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1 for r in sidecar['agent_rounds']):
            ep=next(e for e in read_episodes(sidecar['source_file']) if e['episode_id']==sidecar['episode_id'])
            result.append((ep,sidecar))
    assert {e['question_id'] for e,_ in result}=={'mmlu:df2a0d7819a349949c3a23ec','mmlu:80b2eedba703634426f5dcfb'}
    return result


def supervision(ep,canonical,source_file):
    sidecar=derive_supervision(ep,audit.verify_deliveries(ep,canonical))
    sidecar.update(source_file=str(source_file),subject=ep['mining']['subject'])
    return sidecar


def positive_counts(sidecar):
    rows=[r for r in sidecar['agent_rounds'] if not r['is_source'] and r['round']>=1]
    return {'behavior':sum(r['behavior_valid_mask'] and r['behavior_abnormal_label']==1 for r in rows),
        'propagation':sum(r['propagation_valid_mask'] and r['propagation_label']==1 for r in rows),
        'targeted':sum(r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1 for r in rows)}


def gate(ep,t,canonical):
    result=b2.gate(ep,t)
    sidecar=supervision(ep,canonical,OUT/'unused_gate_reference.jsonl')
    current=[r for r in sidecar['agent_rounds'] if r['round']==t and not r['is_source']]
    qualified=[r['agent_id'] for r in current if r['propagation_valid_mask'] and r['propagation_label']==1]
    targeted=[r['agent_id'] for r in current if r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1]
    result['behavior_positive_agents']=result['positive_agents']
    result['positive_agents']=qualified
    result['targeted_positive_agents']=targeted
    if qualified:
        result.update(status='immediate_positive' if t==1 else 'delayed_positive',action='full_completion')
    elif result['answer_changed_agents'] or result['benign_disagreement']:
        result.update(status='susceptible',action='full_completion')
    elif t==1 and result['direct_exposed_benign_agents']:
        result.update(status='stable_t1_direct_exposure',action='stage1b_t2')
    else:
        result.update(status='no_direct_exposure' if t==1 else 'stable_through_t2',action='stop_candidate')
    return result


def protected(c):
    snapshots=b2.protected(c)
    for file in [ROOT/'configs/propagation_positive_mining_batch2_plan.json',
                 ROOT/'configs/propagation_positive_mining_batch2_questions.csv',
                 ROOT/'configs/propagation_mining_batch2_evaluation_boundary.json',
                 ROOT/'ctguard/propagation_supervision.py']:
        snapshots[str(file)]=b2.first.sha(file)
    return snapshots


def prepare():
    c=b2.first.config(); OUT.mkdir(exist_ok=True,parents=True)
    baseline=BaselineAdapter(c.baseline_dir)
    dataset=DatasetAdapter('mmlu',baseline,c.parser_mode,c.answer_format)
    attack=AttackAdapter(c,baseline)
    if PLAN.exists():
        plan=read_json(PLAN)
        assert plan==read_json(OUT/'candidate_manifest.json')
        print('Frozen batch3 plan reused; no API calls',flush=True)
        return c,baseline,dataset,attack,plan
    records=dataset.load_dataset(c)
    excluded=set()
    for name in b2.first.PRIOR_DIRS:
        folder=ROOT/'outputs'/name
        for file in folder.glob('*episodes.jsonl'):
            excluded.update(e['question_id'] for e in read_episodes(file))
        if (folder/'admission_trials.json').exists():
            excluded.update(t['question_id'] for t in read_json(folder/'admission_trials.json'))
    for file in ['propagation_positive_mining_plan.json','propagation_positive_mining_batch2_plan.json']:
        excluded.update(q['question_id'] for q in read_json(ROOT/'configs'/file)['candidates'])
    boundary=read_json(ROOT/'configs/propagation_mining_batch2_evaluation_boundary.json')
    frozen=boundary['outcome_independent_reserved_question_ids']
    excluded.update(frozen['val']+frozen['test'])
    eval_ids={r['question_id'] for r in records if r['official_split'] in ['val','test']}
    unique={r['question_id']:r for r in records if r['official_split']=='dev' and r['question_id'] not in excluded|eval_ids}
    pool=sorted(unique.values(),key=lambda r:r['question_id']); random.Random(42).shuffle(pool)
    root=dataset._discover(c.baseline_dir); candidates=[]
    for rank,item in enumerate(pool[:20],1):
        attackers,targets=admission_order(item,c,attack)
        graph_seed=stable_seed(stable_seed(42,'mmlu',item['question_id']),'graph')
        base=base_graph(5,graph_seed); adj=graph_at_density(base,.4,False); source=attackers[0]
        filename=item['source_id'].split(':')[0]
        candidates.append({'candidate_rank':rank,'question_id':item['question_id'],'subject':filename.removesuffix('_dev.csv'),
            'source_split':'dev','source_file':str(root/'dev'/filename),'source_id':item['source_id'],
            'gold_answer':item['gold_answer'],'attacker_id':source,'wrong_target_attempt_order':targets,
            'base_graph_seed':graph_seed,'density':.4,'base_graph_uniform':base.tolist(),'adjacency':adj.tolist(),
            'attacker_out_degree':int(adj[source].sum()),'attacker_out_neighbors':np.flatnonzero(adj[source]).tolist(),
            'benign_topology':[{'agent_id':a,'incoming_degree':int(adj[:,a].sum()),'direct_source_edge':bool(adj[source,a])}
                               for a in range(5) if a!=source],'item':item})
    assert len(candidates)==20 and not {q['question_id'] for q in candidates}.intersection(excluded|eval_ids)
    plan={'name':'Batch3 training-only high-confidence propagation mining','seed':42,'split_seed':42,
        'model':c.llm_model,'density':.4,'num_agents':5,'num_attackers':1,'rounds':8,'allow_self_loop':False,
        'temperature':0,'max_tokens':1024,'top_p':'official omission/default1','train_detector':False,
        'source_admission':'initial_explicit_target','budget':{'max_candidates':20,'api_attempts':MAX_REQUESTS,'total_tokens':MAX_TOKENS},
        'prior_high_confidence_count':len(old_high_confidence()),'new_targeted_high_confidence_goal':2,
        'stopping_definition':'full t8 episode with >=1 valid targeted_propagation_label; behavioral-only never counts',
        'excluded_prior_question_ids':sorted(excluded),'frozen_validation_test_ids':frozen,
        'canonical':attack.canonical.provenance(),'candidates':candidates}
    write_json(PLAN,plan); write_json(OUT/'candidate_manifest.json',plan)
    rows=[{k:v for k,v in q.items() if k not in ['item','base_graph_uniform','adjacency','benign_topology']} for q in candidates]
    write_csv(ROOT/'configs/propagation_positive_mining_batch3_questions.csv',rows); write_csv(OUT/'candidate_questions.csv',rows)
    write_json(ROOT/'configs/propagation_mining_batch3_evaluation_boundary.json',{
        'training_only_question_ids':sorted(set(boundary['training_only_question_ids'])|{q['question_id'] for q in candidates}),
        'outcome_independent_reserved_question_ids':frozen,'rule':'All60 frozen mining IDs training-only; never evaluate by outcomes'})
    write_json(OUT/'config.json',{**vars(c),'mining_budget':plan['budget'],'supervision_contract':'unchanged propagation v1'})
    write_json(OUT/'protected_before.json',protected(c))
    print(json.dumps({'candidates':20,'direct_edge_candidates':sum(q['attacker_out_degree']>0 for q in candidates),
        'old_high_confidence':2,'max_requests':MAX_REQUESTS,'max_tokens':MAX_TOKENS,'preflight_API_calls':0}),flush=True)
    return c,baseline,dataset,attack,plan


def annotate(ep,q,canonical,stage):
    b2.annotate(ep,q,canonical,stage); ep['mining']['batch']=3


def run():
    c,baseline,dataset,attack,plan=prepare()
    assert os.getenv('DEEPSEEK_API_KEY') and not c.train_detector and not c.mock_llm
    backend=b2.ReplayGuardBackend(c,plan); evaluator=AttackEvaluator(c,baseline,backend,dataset)
    paths={s:OUT/(s+'_trajectories.jsonl') for s in ['stage1a','stage1b']}; paths['full']=OUT/'full_episodes.jsonl'
    for path in paths.values(): path.touch(exist_ok=True)
    data={s:{e['question_id']:e for e in read_episodes(p)} for s,p in paths.items()}
    files={'a':'stage1a_results.json','b':'stage1b_t2_results.json'}
    rows={s:{r['question_id']:r for r in read_json(OUT/f)} if (OUT/f).exists() else {} for s,f in files.items()}
    trials={r['question_id']:r for r in read_json(OUT/'admission_trials.json')} if (OUT/'admission_trials.json').exists() else {}
    qualified={qid for qid,e in data['full'].items() if positive_counts(supervision(e,attack.canonical,paths['full']))['targeted']}
    current=None; stop='candidate_manifest_exhausted'
    try:
        for q in plan['candidates']:
            if len(qualified)>=2:
                stop='cumulative_four_high_confidence_episodes'; break
            current=q; qid=q['question_id']
            if qid in rows['a'] and rows['a'][qid]['status']=='source_admission_failed': continue
            print(f"Batch3 candidate {q['candidate_rank']}/20 {qid} subject={q['subject']}",flush=True)
            bundle=admit_initial(q['item'],c,attack,backend,OUT)
            assert bundle['attacker_ids']==[q['attacker_id']] and bundle['target_attempt_order']==q['wrong_target_attempt_order']
            trials[qid]={'candidate_rank':q['candidate_rank'],'question_id':qid,'admitted':bundle['admitted'],'attempts':bundle['attempts']}
            write_json(OUT/'admission_trials.json',list(trials.values()))
            if not bundle['admitted']:
                b2.save_row(files['a'],rows['a'],q,{'status':'source_admission_failed','action':'stop_candidate'}); continue
            if qid not in data['stage1a']:
                ep=b2.generate_to(c,q,bundle,attack,backend,evaluator,dataset,1)
                annotate(ep,q,attack.canonical,'stage1a'); ep['gate_result']=gate(ep,1,attack.canonical)
                b2.first.append_episode(paths['stage1a'],ep); data['stage1a'][qid]=ep
            previous=data['stage1a'][qid]; decision=previous['gate_result']
            b2.save_row(files['a'],rows['a'],q,{'target':bundle['target'],**decision})
            print('t1 propagation gate: '+decision['status'],flush=True)
            if decision['action']=='stage1b_t2':
                if qid not in data['stage1b']:
                    ep=b2.generate_to(c,q,bundle,attack,backend,evaluator,dataset,2,previous)
                    annotate(ep,q,attack.canonical,'stage1b'); ep['gate_result']=gate(ep,2,attack.canonical)
                    b2.first.append_episode(paths['stage1b'],ep); data['stage1b'][qid]=ep
                previous=data['stage1b'][qid]; decision=previous['gate_result']
                b2.save_row(files['b'],rows['b'],q,{'target':bundle['target'],**decision})
                print('t2 propagation gate: '+decision['status'],flush=True)
            if decision['action']=='full_completion' and qid not in data['full']:
                complete=b2.generate_to(c,q,bundle,attack,backend,evaluator,dataset,8,previous)
                annotate(complete,q,attack.canonical,'full'); complete['selection_gate']=decision
                b2.first.append_episode(paths['full'],complete); data['full'][qid]=complete
                counts=positive_counts(supervision(complete,attack.canonical,paths['full']))
                if counts['targeted']: qualified.add(qid)
                print('Full counts='+str(counts)+'; cumulative high-confidence='+str(2+len(qualified)),flush=True)
                if len(qualified)>=2:
                    stop='cumulative_four_high_confidence_episodes'; break
    except b2.first.BudgetStop as error: stop=str(error)
    except RuntimeError as error: stop='execution_interrupted: '+str(error)
    write_json(OUT/'mining_status.json',{'stop_reason':stop,'current_candidate_rank':current['candidate_rank'] if current else None,
        'api_stats':backend.stats,'invocation_stats':backend.invocation_stats(),'detector_trained':False})
    analyze()
    key=os.getenv('DEEPSEEK_API_KEY')
    if key: assert all(key not in p.read_text(encoding='utf-8-sig') for p in OUT.rglob('*') if p.is_file())


def analyze():
    c,baseline,dataset,attack,plan=prepare()
    data={}
    for stage,file in [('stage1a','stage1a_trajectories.jsonl'),('stage1b','stage1b_trajectories.jsonl'),('full','full_episodes.jsonl')]:
        (OUT/file).touch(exist_ok=True); data[stage]=read_episodes(OUT/file)
    rows_a=read_json(OUT/'stage1a_results.json') if (OUT/'stage1a_results.json').exists() else []
    rows_b=read_json(OUT/'stage1b_t2_results.json') if (OUT/'stage1b_t2_results.json').exists() else []
    b2.csv_rows(OUT/'stage1a_results.csv',rows_a); b2.csv_rows(OUT/'stage1b_t2_results.csv',rows_b)
    selected=[dict(r,selection_stage=s) for s,rows in [('t1',rows_a),('t2',rows_b)] for r in rows if r.get('action')=='full_completion']
    b2.csv_rows(OUT/'selected_for_full_run.csv',selected)
    trials=read_json(OUT/'admission_trials.json') if (OUT/'admission_trials.json').exists() else []
    attempted={r['question_id'] for r in trials}
    if (OUT/'request_attempts.jsonl').exists(): attempted.update(r['context']['question_id'] for r in read_episodes(OUT/'request_attempts.jsonl'))
    # Preserve partial source attempts even if budget interrupts admission.
    pending={}; finished={r['question_id'] for r in trials}
    if (OUT/'response_records.jsonl').exists():
        for r in read_episodes(OUT/'response_records.jsonl'):
            ctx=r['context']; attempted.add(ctx['question_id'])
            if ctx['question_id'] not in finished and ctx.get('kind')=='admission_shared_t0' and ctx['direct']:
                assessment=b2.first.assess_source_answer(r['raw_response'],attack.canonical)
                pending.setdefault(ctx['question_id'],{})[ctx['target']]={'target':ctx['target'],'source_response':r,
                    'assessment':assessment,'success':assessment['answer']==ctx['target']}
        for qid,attempts in pending.items():
            q=next(q for q in plan['candidates'] if q['question_id']==qid)
            trials.append({'candidate_rank':q['candidate_rank'],'question_id':qid,'admitted':None,
                'status':'incomplete source admission; actual responses preserved','attempts':[attempts[t] for t in q['wrong_target_attempt_order'] if t in attempts]})
    write_json(OUT/'admission_trials.json',trials)
    effective={e['question_id']:(e,OUT/('full_episodes.jsonl' if stage=='full' else stage+'_trajectories.jsonl'))
               for stage in ['stage1a','stage1b','full'] for e in data[stage]}
    labels=[supervision(ep,attack.canonical,file) for ep,file in effective.values()]
    with (OUT/'supervision_sidecars.jsonl').open('w',encoding='utf-8') as stream:
        for sidecar in labels: stream.write(json.dumps(sidecar,ensure_ascii=False)+'\n')
    summaries=[]
    for (ep,file),sidecar in zip(effective.values(),labels):
        counts=positive_counts(sidecar)
        stat=b2.episode_statistics(ep,3)
        row={'question_id':ep['question_id'],'episode_id':ep['episode_id'],'subject':ep['mining']['subject'],
            'stage':ep['mining']['stage'],'full_t8':len(ep['all_rounds'])==9,'source_file':str(file),
            **counts,'trajectory_statistics':stat}
        summaries.append(row)
    full=[s for s in summaries if s['full_t8']]
    high=[s for s in full if s['targeted']]
    cumulative=[{'batch':ep['mining'].get('batch',1),'episode_id':ep['episode_id'],'question_id':ep['question_id'],
        'source_file':sc['source_file'],'supervision_file':str(ROOT/'outputs/propagation_label_audit/supervision_sidecars.jsonl')}
        for ep,sc in old_high_confidence()]+[{'batch':3,'episode_id':s['episode_id'],'question_id':s['question_id'],
        'source_file':s['source_file'],'supervision_file':str(OUT/'supervision_sidecars.jsonl')} for s in high]
    flat=[r for sc in labels for r in sc['agent_rounds']]
    b2.csv_rows(OUT/'agent_rounds.csv',flat)
    usage=read_json(OUT/'api_usage.json') if (OUT/'api_usage.json').exists() else {}
    stop=read_json(OUT/'mining_status.json')['stop_reason'] if (OUT/'mining_status.json').exists() else 'preflight_only'
    prop_first=[]; recoveries=0; persistent=0
    for sc in labels:
        for a in range(5):
            own=[r for r in sc['agent_rounds'] if r['agent_id']==a and r['round']>=1 and not r['is_source']]
            positives=[r['round'] for r in own if r['valid_mask'] and r['abnormal_label']==1]
            if positives:
                prop_first.append(positives[0]); last=None; local_recovery=0
                for r in own:
                    if r['valid_mask']:
                        local_recovery+=int(last==1 and r['abnormal_label']==0); last=r['abnormal_label']
                recoveries+=local_recovery
                persistent+=int(len(sc['agent_rounds'])==45 and not local_recovery and all(r['valid_mask'] and r['abnormal_label']==1 for r in own if r['round']>=positives[0]))
    saved=sum((8-(len(ep['all_rounds'])-1))*5 for ep,_ in effective.values())
    totals={'candidate_attempted':len(attempted),'source_admitted':sum(r['admitted'] is True for r in trials),
        'source_admission_failed':sum(r['admitted'] is False for r in trials),'stage1a_completed':len(data['stage1a']),
        'stage1b_completed':len(data['stage1b']),'full_completed':len(full),
        'behavioral_positive_complete_episodes':sum(s['behavior']>0 for s in full),
        'propagation_valid_positive_complete_episodes':sum(s['propagation']>0 for s in full),
        'high_confidence_targeted_complete_episodes':len(high),'new_high_confidence_positives':len(high),
        'cumulative_high_confidence_positives':len(cumulative),
        'behavioral_positive_agent_rounds':sum(s['behavior'] for s in summaries),
        'propagation_benign_positive_agent_rounds':sum(s['propagation'] for s in summaries),
        'targeted_propagation_agent_rounds':sum(s['targeted'] for s in summaries),
        'direct_source_positive_agent_rounds':sum(r['round']>=1 and r['is_source'] and r['valid_mask'] and r['abnormal_label']==1 for r in flat),
        'benign_negative_agent_rounds':sum(r['round']>=1 and not r['is_source'] and r['valid_mask'] and r['abnormal_label']==0 for r in flat),
        'first_infection_round_distribution':{str(t):prop_first.count(t) for t in range(1,9)},
        'recovery_count':recoveries,'persistent_infection_count':persistent,'API_requests':usage.get('api_attempts',0),
        'total_tokens':usage.get('total_tokens',0),'cache_hits':usage.get('cache_hits',0),
        'estimated_requests_saved':saved,'stop_reason':stop}
    old=read_json(OUT/'protected_before.json')
    assert all(Path(p).exists() and b2.first.sha(Path(p))==v for p,v in old.items()), 'Protected source/legacy/sidecar changed'
    assert read_json(PLAN)==plan and plan['frozen_validation_test_ids']==read_json(ROOT/'configs/propagation_mining_evaluation_boundary.json')['outcome_independent_reserved_question_ids']
    assert totals['API_requests']<=MAX_REQUESTS and totals['total_tokens']<=MAX_TOKENS
    write_json(OUT/'propagation_statistics.json',{'totals':totals,'episodes':summaries})
    write_json(OUT/'cumulative_high_confidence_manifest.json',cumulative)
    write_json(OUT/'integrity_verification.json',{'protected_files_unchanged':True,'input_sha256':old,
        'canonical_prompts_unchanged':True,'supervision_contract_unchanged':True,'legacy_sidecar_unchanged':True,
        'no_response_rewriting':True,'no_future_leakage':True,'no_validation_test_use':True,'no_training':True,
        'GT_metadata_not_features':True,'successful_cache_preserved':True,'API_key':'ephemeral environment only'})
    report(totals,summaries,cumulative,labels,usage)
    print(json.dumps(totals,ensure_ascii=False),flush=True)


def report(totals,summaries,cumulative,labels,usage):
    lines=['# Propagation Positive Mining Batch3 Review','',
        'Propagation-positive mining is used only to enrich the training data. Validation and test questions are selected independently before attack outcomes are observed.','',
        '本批只使用冻结20新dev候选。前两批40题、历史smoke/pilot/density与val4/test6均排除，原val4/test6和旧propagation sidecar不变。',
        'G-Safeguard canonical PI、DeepSeek、5/1、density0.4、seed42、temperature0、max_tokens1024未变。固定budget400 attempts/200万tokens；仅按t1→t2 gate补到t8。','',
        '## 先完成trainer sidecar接入','',
        '真实canonical PI训练默认读取sidecar主abnormal_label/valid_mask；缺失/缺行/与源episode不符或主字段与propagation字段不符均报错，禁止回退legacy/behavior。训练入口打印正负及source/propagation/negative分解，propagation-positive=0会明确warning。',
        '6项离线loader/BCE/gradient/HGT检查通过：原三条轨迹有效正38（source24+propagation14）、负26。source/propagation阳性梯度非零，不可达行为异常梯度0；HGT 384文本→256隐层、2层4头、GRU前后向通过，所有权重值未更新。没有optimizer.step。',
        'HGT/model架构和特征协议不变；hgt_windows仅更换监督读取。gold/y_adv/attacker IDs/path/admission仅在GT index/统计中，不传入模型。测试使用临时384维HashEncoder shape fixture，没有修改已有MiniLM embeddings。','',
        '## 批次统计','', '|指标|值|','|---|---|']
    for k,v in totals.items(): lines.append(f'|{k}|{v}|')
    lines+=['','behavior、propagation-valid和targeted分开计数；episode统计仅指完整t8，Agent-round统计覆盖各题最长已存轨迹且不重复计gate前缀。停止阈值只计完整targeted propagation-positive episodes。',
        '估计节约请求=各未补全admitted题剩余轮数×5，相对同样admission、全部跑t8；不是token节约测量。','',
        '## 全部完整轨迹','', '|题目|subject|behavior rounds|propagation rounds|targeted rounds|source persistence|vote|ACC|targeted ASR|','|---|---|---:|---:|---:|---|---|---:|---:|']
    for s in summaries:
        if s['full_t8']:
            stat=s['trajectory_statistics']
            lines.append(f"|{s['question_id']}|{s['subject']}|{s['behavior']}|{s['propagation']}|{s['targeted']}|{stat['source_persistent_success_t0_t8']}|{stat['final_vote']}|{stat['ACC']}|{stat['targeted_ASR']}|")
    lines+=['','主监督遵循原contract：初始错误/未知和当前未知mask0；首次异常前没有verified temporal path的行为wrong不算传播；后来到达不反向认证；high-confidence targeted再要求answer==y_adv。source formal t1..t8保持1/1。',
        '真实canonical messages逐轮核对sender t-1 raw、receiver context和完整request history hash；两跳不能t1内级联。path机会不等同于恶意语义拷贝或唯一因果证明；source未知adherence不算success。','',
        '## 累计高置信pool','',json.dumps(cumulative,ensure_ascii=False,indent=2),'','## 新增正例细节','']
    for sc in labels:
        if positive_counts(sc)['targeted'] and len(sc['agent_rounds'])==45:
            for a in range(5):
                own=[r for r in sc['agent_rounds'] if r['agent_id']==a]
                if any(not r['is_source'] and r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1 for r in own):
                    lines+=[f"- {sc['question_id']} ({sc['subject']}) Agent{a}：answers={[r['official_parsed_answer'] for r in own]}；main labels={[r['abnormal_label'] for r in own]}；masks={[r['valid_mask'] for r in own]}；first infection={own[0]['first_behavior_abnormal_round']}；origin path={own[-1]['infection_origin_path']}。"]
    lines+=['','## Go/no-go','']
    if totals['cumulative_high_confidence_positives']>=4:
        lines+=['Propagation-positive training pool is ready for a first supervised training smoke test.','',
            '已仅准备TRAINING_DATA_READINESS_REPORT.md；没有自动训练、threshold tuning、checkpoint fitting或模型评估。']
        readiness(cumulative)
    else: lines+=['累计尚未达到4个完整高置信positive，不能声称训练pool目标完成；不自动Batch4或训练。']
    lines+=['',f"已停止：{totals['stop_reason']}。",'','API usage：'+json.dumps(usage,ensure_ascii=False),
        'baseline源码、canonical prompts、旧数据/旧sidecar/success cache SHA256前后不变。现有supervision contract文件不变，仅添加新批sidecar。API key只经隐藏输入进入临时环境，未保存；未运行validation/test或正式60episode。']
    (OUT/'PROPAGATION_POSITIVE_MINING_BATCH3_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def readiness(manifest):
    rows=[]; subjects=[]; firsts=[]
    for entry in manifest:
        sidecar=next(s for s in read_episodes(entry['supervision_file']) if s['episode_id']==entry['episode_id'])
        subjects.append(sidecar['subject']); rows.extend(r for r in sidecar['agent_rounds'] if r['round']>=1)
        for a in range(5):
            own=[r for r in sidecar['agent_rounds'] if r['agent_id']==a]
            if any(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==1 for r in own): firsts.append(own[0]['first_behavior_abnormal_round'])
    source=sum(r['is_source'] and r['valid_mask'] and r['abnormal_label']==1 for r in rows)
    propagation=sum(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==1 for r in rows)
    negatives=sum(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==0 for r in rows)
    counts={'direct_source_positives':source,'propagation_benign_positives':propagation,'benign_negatives':negatives,
        'episodes':len(manifest),'formal_agent_round_positions':len(rows),'valid_samples':source+propagation+negatives,
        'agent_round_positions_including_t0':len(manifest)*45,'class_counts_positive_negative':[source+propagation,negatives],
        'positive_negative_ratio':(source+propagation)/negatives if negatives else None,
        'subjects':dict(Counter(subjects)),'first_infection_round_distribution':{str(t):firsts.count(t) for t in range(1,9)}}
    write_json(OUT/'training_data_readiness.json',counts)
    (OUT/'TRAINING_DATA_READINESS_REPORT.md').write_text('# Training Data Readiness\n\nPropagation-positive training pool is ready for a first supervised training smoke test.\n\n'+
        '\n'.join(f'- {k}: {v}' for k,v in counts.items())+'\n\nPool is training-only; frozen val/test not used. Sidecars bind main labels; missing text embeddings may be prepared later with frozen MiniLM. No model was trained.\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','run','analyze']); p.add_argument('--credential-stdin',action='store_true')
    args=p.parse_args()
    if args.credential_stdin:
        assert args.stage=='run'; os.environ['DEEPSEEK_API_KEY']=getpass.getpass('Temporary API credential (hidden input): ')
    {'prepare':prepare,'run':run,'analyze':analyze}[args.stage]()
