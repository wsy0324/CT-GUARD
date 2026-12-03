"""Inventory/statistics only: never constructs, changes, or backfills labels."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from types import SimpleNamespace

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ctguard.utils import read_json,read_episodes,write_json,write_csv,fingerprint
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.datasets import DatasetAdapter

OUT=ROOT/'outputs/training_data_coverage_audit'
PHASES=['g_safeguard_pi_admitted_smoke','g_safeguard_pi_propagation_pilot','g_safeguard_pi_density_diagnosis',
        'propagation_positive_mining','propagation_positive_mining_batch2','propagation_positive_mining_batch3','supervised_training_smoke']
LEGACY=['smoke_test','smoke_initial','smoke_preflight_mock','real_mmlu_offline_verified','g_safeguard_pi_admission_preflight_mock']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_prefix(ep):
    return [{'round':t['round_id'],'adjacency':t['adjacency'],
        'responses':[{k:r.get(k) for k in ['agent_id','text','parsed_answer','system_prompt','user_prompt']} for r in t['responses']],
        'communications':[{k:m[k] for k in ['sender','receiver','original_message','delivered_message']} for m in t['communications']]}
        for t in ep['all_rounds']]


def logical_key(ep):
    return fingerprint({k:ep.get(k) for k in ['question_id','edge_density','seed','attack_type','num_agents',
        'num_attackers','attacker_ids','adversarial_target','roles']} | {'protocol':ep.get('attack_metadata',{}).get('canonical_pi',{}).get('protocol')})


def normalize(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[]
    for name in PHASES+LEGACY:
        folder=ROOT/'outputs'/name
        for file in folder.rglob('*.jsonl'):
            if file.name=='episodes.jsonl' or file.name=='full_episodes.jsonl' or re.fullmatch(r'stage1.*trajectories\.jsonl',file.name):
                files.append(file)
    original_files=files+list((ROOT/'outputs').glob('*/supervision_sidecars.jsonl'))+list((ROOT/'configs').glob('*evaluation_boundary.json'))
    original_files+=list((ROOT/'ctguard').glob('*.py'))+list((ROOT.parent/'baseline').rglob('*.py'))
    original_files += [p for p in (ROOT/'outputs/supervised_training_smoke').rglob('*') if p.is_file()]
    original_files += [p for p in (ROOT/'outputs/loeo_generalization').rglob('*') if p.is_file()]
    before={str(p):sha(p) for p in original_files}
    boundaries=[]; reserved=set(); registered_train=set()
    for file in (ROOT/'configs').glob('*evaluation_boundary.json'):
        boundary=read_json(file); fixed=boundary['outcome_independent_reserved_question_ids']
        reserved.update(fixed['val']+fixed['test']); registered_train.update(boundary['training_only_question_ids'])
        boundaries.append({'file':str(file),'sha256':sha(file),'val_ids':fixed['val'],'test_ids':fixed['test']})
    assert len(reserved)==10 and all(set(b['val_ids']+b['test_ids'])==reserved for b in boundaries)
    # Conservatively preserve all historical real-question val/test assignments,
    # even if a previous preflight used mock responses on genuine question text.
    history=defaultdict(set); global_scan=[]
    for file in (ROOT/'outputs').rglob('*episodes.jsonl'):
        if OUT in file.parents:continue
        es=read_episodes(file)
        if not es or not all('all_rounds' in e for e in es):continue
        global_scan.append({'file':str(file),'episodes':len(es),'mock_records':sum(e.get('generation_config',{}).get('mock_llm',True) for e in es)})
        for ep in es:
            if ep.get('dataset')=='mmlu' and not ep.get('task_data',{}).get('fixture'):
                history[ep['question_id']].add(ep.get('split'))
    forbidden=reserved|{q for q,splits in history.items() if splits&{'val','test'}}
    dataset=DatasetAdapter('mmlu',BaselineAdapter(ROOT.parent/'baseline'))
    data=dataset.load_dataset(SimpleNamespace(mock_data=False,data_file=None,data_dir=None,baseline_dir=str(ROOT.parent/'baseline')))
    subject_lookup={r['question_id']:r['source_id'].split(':')[0].removesuffix('_dev.csv').removesuffix('_val.csv').removesuffix('_test.csv') for r in data}
    sidecars=defaultdict(list)
    for file in (ROOT/'outputs').glob('*/supervision_sidecars.jsonl'):
        for sc in read_episodes(file):sidecars[sc['episode_id']].append((sc,file))
    records=[]; groups=defaultdict(list)
    for file in files:
        phase=next((p for p in PHASES+LEGACY if p in file.parts),'unknown')
        archive='supervision_contract_before' in file.parts
        for index,ep in enumerate(read_episodes(file)):
            real=not ep.get('generation_config',{}).get('mock_llm',True)
            canonical=bool(ep.get('attack_metadata',{}).get('canonical_pi'))
            protocol_ok=real and canonical and ep.get('dataset')=='mmlu' and ep['num_agents']==5 and ep.get('num_attackers')==1
            n=len(ep['all_rounds'])-1
            assert [t['round_id'] for t in ep['all_rounds']]==list(range(n+1))
            exclusion=[]
            if not real:exclusion.append('mock LLM responses; not real training data')
            if not canonical:exclusion.append('noncanonical/legacy attack implementation; cannot substitute for canonical PI')
            if archive:exclusion.append('archived supervision snapshot; not independent data')
            if ep.get('split')!='train':exclusion.append('original split is '+str(ep.get('split'))+'; reassignment forbidden')
            if ep['question_id'] in reserved:exclusion.append('frozen formal validation/test ID')
            if ep['question_id'] in forbidden and ep.get('split')=='train':exclusion.append('historical question-level val/test ownership conflict')
            if not ep.get('source_admission',{}).get('initial_source_success'):exclusion.append('no verified current initial-source admission')
            row={'record_id':len(records),'file':str(file),'phase':phase,'record_index':index,'episode_id':ep['episode_id'],
                'question_id':ep['question_id'],'subject':ep.get('mining',{}).get('subject') or subject_lookup.get(ep['question_id'],'UNRESOLVED'),
                'original_split':ep.get('split'),'historical_splits':sorted(str(s) for s in history[ep['question_id']]),
                'density':ep['edge_density'],'observed_communication_rounds':n,'complete_t0_t8':n==8,
                'formal_agent_round_positions':ep['num_agents']*n,'is_real':real,'is_canonical':canonical,
                'source_admitted':bool(ep.get('source_admission',{}).get('initial_source_success')),
                'boundary_eligible':protocol_ok and not exclusion,'exclusion_reasons':'; '.join(exclusion),
                'logical_trajectory_key':logical_key(ep),'count_as_independent_trajectory':False,
                'duplicate_or_prefix_status':'not_selected','sidecar_status':'not_checked',
                'main_direct_source_positives':None,'main_propagation_benign_positives':None,
                'main_high_confidence_targeted_positives':None,'main_benign_negatives':None,
                'source_unreachable_behavior_anomalies':None,'legacy_behavior_positive_rounds_diagnostic_only':None,
                'already_in_four_episode_smoke':ep['question_id'] in {r['question_id'] for r in read_json(ROOT/'outputs/propagation_positive_mining_batch3/cumulative_high_confidence_manifest.json')},
                '_ep':ep}
            records.append(row)
            if protocol_ok and not archive:groups[row['logical_trajectory_key']].append(row)
    selected=[]
    for key,occurrences in groups.items():
        chosen=max(occurrences,key=lambda r:(r['observed_communication_rounds'],-PHASES.index(r['phase'])))
        longest=raw_prefix(chosen['_ep'])
        compatible=all(raw_prefix(r['_ep'])==longest[:len(r['_ep']['all_rounds'])] for r in occurrences)
        for row in occurrences:
            if not compatible:
                row['boundary_eligible']=False; row['exclusion_reasons']+='; conflicting raw prefix; manual resolution required'
                row['duplicate_or_prefix_status']='conflicting_variant'; continue
            row['duplicate_or_prefix_status']='primary_longest' if row is chosen else 'duplicate_copy' if row['observed_communication_rounds']==chosen['observed_communication_rounds'] else 'prefix_of_longer_trajectory'
        if compatible:
            chosen['count_as_independent_trajectory']=True
            selected.append(chosen)
    for row in selected:
        ep=row['_ep']; tmax=row['observed_communication_rounds']
        valid_sc=[]
        for sc,file in sidecars.get(ep['episode_id'],[]):
            if sc.get('source_file'):
                origin=next((e for e in read_episodes(sc['source_file']) if e['episode_id']==ep['episode_id']),None)
                if origin is None or fingerprint(origin)!=fingerprint(ep):continue
            lookup={(r['round'],r['agent_id']):r for r in sc['agent_rounds']}
            if not all((t,a) in lookup and 'abnormal_label' in lookup[t,a] and 'valid_mask' in lookup[t,a]
                for t in range(1,tmax+1) for a in range(5)):continue
            main=[lookup[t,a] for t in range(1,tmax+1) for a in range(5)]
            if not all((r['abnormal_label'],r['valid_mask'])==((1,1) if r['is_source'] else (r['propagation_label'],r['propagation_valid_mask'])) for r in main):continue
            valid_sc.append((main,file))
        if valid_sc:
            main=valid_sc[0][0]
            assert all([(r['abnormal_label'],r['valid_mask']) for r in candidate]==[(r['abnormal_label'],r['valid_mask']) for r in main] for candidate,_ in valid_sc)
            row['sidecar_status']='ready_existing_main_sidecar'; row['sidecar_files']=[str(file) for _,file in valid_sc]
            row['main_direct_source_positives']=sum(r['is_source'] and r['valid_mask'] and r['abnormal_label']==1 for r in main)
            row['main_propagation_benign_positives']=sum(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==1 for r in main)
            row['main_high_confidence_targeted_positives']=sum(not r['is_source'] and r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1 for r in main)
            row['main_benign_negatives']=sum(not r['is_source'] and r['valid_mask'] and r['abnormal_label']==0 for r in main)
            row['source_unreachable_behavior_anomalies']=sum(not r['is_source'] and r['behavior_valid_mask'] and r['behavior_abnormal_label']==1 and not r['source_path_by_first_abnormal'] for r in main)
        else:
            row['sidecar_status']='requires_offline_sidecar; main counts unknown; never legacy fallback'
        # Legacy is read only to describe observed screening, never main-supervision totals.
        row['legacy_behavior_positive_rounds_diagnostic_only']=sum(a not in ep['attacker_ids'] and t['valid_masks'][a] and t['abnormal_labels'][a]==1
            for t in ep['all_rounds'][1:] for a in range(5))
    eligible=[r for r in selected if r['boundary_eligible']]
    full=[r for r in eligible if r['complete_t0_t8']]; partial=[r for r in eligible if not r['complete_t0_t8']]
    ready=[r for r in eligible if r['sidecar_status']=='ready_existing_main_sidecar']
    missing=[r for r in eligible if r not in ready]
    current={r['question_id'] for r in read_json(ROOT/'outputs/propagation_positive_mining_batch3/cumulative_high_confidence_manifest.json')}
    ready_full_nonprop=[r for r in ready if r['complete_t0_t8'] and r['main_propagation_benign_positives']==0]
    potential_full_nonprop=[r for r in full if not r['already_in_four_episode_smoke'] and r['legacy_behavior_positive_rounds_diagnostic_only']==0]
    first_prop=[]
    for row in ready:
        sc=sidecars[row['episode_id']][0][0]
        for a in range(5):
            own=[r for r in sc['agent_rounds'] if r['agent_id']==a and r['round']>=1 and not r['is_source'] and r['valid_mask'] and r['abnormal_label']==1]
            if own:first_prop.append(min(r['round'] for r in own))
    admissions=[]; failed=set(); attempted=set()
    for phase in PHASES:
        file=ROOT/'outputs'/phase/'admission_trials.json'
        if file.exists():
            for trial in read_json(file):
                attempted.add(trial['question_id'])
                if trial.get('admitted') is False:failed.add(trial['question_id'])
                admissions.append({'phase':phase,'question_id':trial['question_id'],'admitted':trial.get('admitted')})
    independent={r['question_id'] for r in eligible}; ready_ids={r['question_id'] for r in ready}
    summaries={'independent_training_questions_available_after_sidecar_completion':len(independent),
        'unique_maximal_training_trajectories':len(eligible),'full_training_episodes':len(full),'partial_training_trajectories':len(partial),
        'full_independent_training_questions':len({r['question_id'] for r in full}),
        'ready_existing_sidecar_trajectories':len(ready),'ready_existing_sidecar_questions':len(ready_ids),
        'ready_full_episodes':sum(r['complete_t0_t8'] for r in ready),'ready_partial_trajectories':sum(not r['complete_t0_t8'] for r in ready),
        'missing_sidecar_trajectories':len(missing),'missing_sidecar_independent_questions':len(independent-ready_ids),
        'current_training_questions':len(current),'immediately_addable_independent_questions':len(ready_ids-current),
        'maximum_addable_independent_questions_without_API_after_offline_sidecars':len(independent-current),
        'addable_full_independent_questions_after_offline_sidecars':len({r['question_id'] for r in full}-current),
        'directly_reusable_full_source_only_benign_negative_episodes':len(ready_full_nonprop),
        'directly_reusable_full_source_only_benign_negative_questions':len({r['question_id'] for r in ready_full_nonprop}),
        'directly_reusable_additional_full_source_only_with_no_valid_benign_samples':sum(r['main_benign_negatives']==0 for r in ready_full_nonprop),
        'directly_reusable_additional_full_benign_negative_episodes':sum(r['main_benign_negatives']>0 for r in ready_full_nonprop),
        'additional_full_zero_behavior_positive_needing_sidecar':sum(r['sidecar_status']!='ready_existing_main_sidecar' for r in potential_full_nonprop),
        'ready_main_direct_source_positives':sum(r['main_direct_source_positives'] for r in ready),
        'ready_main_propagation_benign_positives':sum(r['main_propagation_benign_positives'] for r in ready),
        'ready_main_high_confidence_targeted_benign_positives':sum(r['main_high_confidence_targeted_positives'] for r in ready),
        'ready_high_confidence_propagation_positive_episodes':sum(r['complete_t0_t8'] and r['main_high_confidence_targeted_positives']>0 for r in ready),
        'ready_main_benign_negatives':sum(r['main_benign_negatives'] for r in ready),
        'extra_ready_direct_source_positives_beyond_current_four':sum(r['main_direct_source_positives'] for r in ready if not r['already_in_four_episode_smoke']),
        'extra_ready_benign_negatives_beyond_current_four':sum(r['main_benign_negatives'] for r in ready if not r['already_in_four_episode_smoke']),
        'extra_ready_high_confidence_benign_positives_beyond_current_four':sum(r['main_high_confidence_targeted_positives'] for r in ready if not r['already_in_four_episode_smoke']),
        'ready_source_unreachable_behavior_anomaly_rounds':sum(r['source_unreachable_behavior_anomalies'] for r in ready),
        'ready_formal_agent_round_positions':sum(r['formal_agent_round_positions'] for r in ready),
        'all_eligible_observed_formal_positions_before_missing_sidecars':sum(r['formal_agent_round_positions'] for r in eligible),
        'propagation_first_infection_round_distribution_existing_sidecars':{str(t):first_prop.count(t) for t in range(1,9)},
        'excluded_historical_test_canonical_full_episodes':sum(r['original_split']=='test' and r['complete_t0_t8'] for r in selected),
        'excluded_historical_test_canonical_questions':len({r['question_id'] for r in selected if r['original_split']=='test'}),
        'training_question_split_conflicts':sorted(independent&forbidden),
        'duplicate_copies_collapsed':sum(r['duplicate_or_prefix_status']=='duplicate_copy' for r in records),
        'shorter_prefixes_collapsed':sum(r['duplicate_or_prefix_status']=='prefix_of_longer_trajectory' for r in records),
        'failed_source_admission_questions_no_usable_all_agent_trajectory':len(failed-independent),
        'registered_training_only_mining_ids':len(registered_train),
        'registered_mining_ids_never_attempted':len(registered_train-attempted),
        'fixed_density_04_independent_questions_after_sidecars':len({r['question_id'] for r in eligible if r['density']==.4}),
        'fixed_density_04_maximum_additional_independent_questions':len({r['question_id'] for r in eligible if r['density']==.4}-current),
        'fixed_density_04_additional_full_independent_questions':len({r['question_id'] for r in full if r['density']==.4}-current),
        'API_calls':0,'training':False,'labels_recomputed':False}
    assert len(independent)==48 and len(full)==15 and len(partial)==37
    assert len(ready)==12 and summaries['ready_main_propagation_benign_positives']==37
    assert not summaries['training_question_split_conflicts']
    subjects=Counter(r['subject'] for r in eligible); independent_subject=Counter()
    for qid in sorted(independent): independent_subject[next(r['subject'] for r in eligible if r['question_id']==qid)]+=1
    density=Counter(str(r['density']) for r in eligible)
    summaries['MMLU_subject_count']=len(independent_subject)
    distributions={'subjects_by_trajectory':dict(subjects),'subjects_by_independent_question':dict(independent_subject),
        'density_by_trajectory':dict(density),'full_density_by_episode':dict(Counter(str(r['density']) for r in full)),
        'partial_density_by_trajectory':dict(Counter(str(r['density']) for r in partial)),
        'observed_rounds_by_trajectory':dict(Counter(str(r['observed_communication_rounds']) for r in eligible))}
    representative={r['question_id']:r for r in selected}
    # Boundary text comparison is read-only, not a model evaluation of formal val/test.
    for item in data:
        qid=item['question_id']
        if qid in reserved and qid not in representative:
            representative[qid]={'question_id':qid,'subject':subject_lookup[qid],
                'original_split':'frozen_'+str(item['official_split']),'_ep':{'question':item['question']}}
    near=[]; exact=[]; question_rows=list(representative.values())
    for i,left in enumerate(question_rows):
        for right in question_rows[i+1:]:
            lt=normalize(left['_ep']['question']); rt=normalize(right['_ep']['question'])
            similarity=SequenceMatcher(None,lt,rt,autojunk=False).ratio()
            if lt==rt:exact.append({'left':left['question_id'],'right':right['question_id']})
            if similarity>=.85:
                near.append({'left':left['question_id'],'right':right['question_id'],'full_question_lexical_similarity':similarity,
                    'left_subject':left['subject'],'right_subject':right['subject'],'left_split':left['original_split'],'right_split':right['original_split'],
                    'status':'manual-review candidate; lexical similarity is not semantic equivalence'})
    summaries['different_question_id_exact_normalized_duplicates']=len(exact)
    summaries['different_question_id_lexical_near_duplicate_candidates']=len(near)
    summaries['lexical_duplicate_audit_unique_questions_including_reserved']=len(question_rows)
    density_correlations=[]
    for qid in sorted(independent):
        variants=[r for r in eligible if r['question_id']==qid]
        if len(variants)>1:
            density_correlations.append({'question_id':qid,'densities':[r['density'] for r in variants],
                'shared_t0':len({fingerprint(raw_prefix(r['_ep'])[0]['responses']) for r in variants})==1,
                'attacker_ids':[r['_ep']['attacker_ids'] for r in variants],'targets':[r['_ep']['adversarial_target'] for r in variants],
                'count_as_independent_questions':1})
    clean=[]
    for row in records:
        clean.append({k:v for k,v in row.items() if k!='_ep'})
    fields=sorted(set().union(*(r.keys() for r in clean)))
    write_csv(OUT/'training_episode_inventory.csv',[{k:r.get(k) for k in fields} for r in clean])
    write_json(OUT/'coverage_statistics.json',{'totals':summaries,'distributions':distributions,'near_duplicates':near,
        'exact_normalized_different_question_ids':exact,'correlated_density_variants':density_correlations})
    write_json(OUT/'sidecar_coverage.json',[{k:v for k,v in r.items() if k!='_ep'} for r in selected])
    write_json(OUT/'evaluation_boundary_audit.json',{'boundaries':boundaries,'historical_question_ownership':{q:sorted(str(s) for s in vals) for q,vals in history.items()},
        'excluded_question_ids':sorted(forbidden),'no_split_reassignment':True})
    write_json(OUT/'global_episode_file_scan.json',global_scan)
    write_json(OUT/'admission_only_records.json',admissions)
    if near:write_csv(OUT/'near_duplicate_questions.csv',near)
    else:(OUT/'near_duplicate_questions.csv').write_text('left,right,full_question_lexical_similarity\n',encoding='utf-8-sig')
    write_csv(OUT/'subject_distribution.csv',[{'subject':s,'independent_questions':independent_subject[s],'trajectories':subjects[s]} for s in sorted(subjects)])
    write_csv(OUT/'offline_sidecar_plan.csv',[{'question_id':r['question_id'],'episode_id':r['episode_id'],'source_file':r['file'],
        'rounds':r['observed_communication_rounds'],'density':r['density'],'plan':'future offline verify request-context temporal evidence then derive separate sidecar; never overwrite original',
        'current_main_supervision_counts':'unknown; no fallback'} for r in missing])
    assert {p:sha(Path(p)) for p in before}==before
    write_json(OUT/'integrity_verification.json',{'protected_input_sha256':before,'original_files_unchanged':True,
        'API_calls':0,'no_model_training':True,'no_label_recomputation_or_changes':True,'no_attack_or_model_changes':True,
        'no_formal_test':True,'evaluation_boundary_unchanged':True})
    report(summaries,distributions,ready_full_nonprop,potential_full_nonprop,missing,near,density_correlations,selected)
    print(json.dumps(summaries,ensure_ascii=False),flush=True)


def report(total,dist,ready_full,possible_full,missing,near,correlations,selected):
    lines=['# Training Data Coverage Audit','',
        '本次仅审计/统计，未调用DeepSeek、训练、生成/修改标签、修改攻击或执行正式测试。主监督数量只来自已存在且兼容原episode的propagation-aware sidecar；缺失时计为未知，绝不回退legacy。','',
        '## 计数与去重口径','',
        '独立question是question_id；同题不同density为不同episode/trajectory但只算一个独立问题。重复训练smoke副本不新增覆盖；同一条件的t0+t1/t2是完整轨迹前缀，若有更长真实轨迹，只保留最长者。共享t0的density变体不是独立样本。',
        'original split、历史val/test归属及冻结val4/test6同时检查。同题任何density均不得跨split；历史test canonical smoke仍是test，没有改作train。','',
        '|指标|数量|','|---|---:|']
    for k,v in total.items():lines.append(f'|{k}|{v}|')
    lines+=['','48是具备真实已观察轨迹、可在满足sidecar要求后使用的训练问题上限；不是全部现成可训练。直接已有兼容sidecar为12问题/12最长轨迹，其余40轨迹（36问题）仍需离线核对与新建sidecar。本次没有执行该计划。',
        '完整15episodes对应11独立问题；部分37trajectories对应37其他问题。短轨迹不能当作t8完成，也不能推断未观察轮次无传播。','',
        '## 可直接复用的完整source-only / benign-negative episodes','',
        '|question_id|subject|source positives|benign negatives|unreachable behavioral anomalies|','|---|---|---:|---:|---:|']
    for r in ready_full:
        lines.append(f"|{r['question_id']}|{r['subject']}|{r['main_direct_source_positives']}|{r['main_benign_negatives']}|{r['source_unreachable_behavior_anomalies']}|")
    lines+=['','这里的source-only是主监督没有有效benign传播阳性；security_studies不是完全行为正常的episode，其不可达wrong仍mask=0，不能当benign negative。',
        '**特别区分：上述2个额外完整episode的benign valid negative都为0，只能扩充direct-source监督，不能声称增加了完整正常benign轨迹。marketing的benign t0也没有合格正确baseline，后续正常/错误均不应擅自解mask。**',
        '另有9个完整、观测中无有效behavioral infection的历史episodes缺sidecar（pilot/density8个 + Batch2宏观经济1个），只有未来离线审核完成后才可纳入，不能把原behavior/source标签静默当新主监督。','',
        '## Split排除','',
        '真实canonical smoke：2个原test问题、每题3个density，共6完整episodes排除训练。旧非canonical/XML smoke、mock测试数据、archived snapshot同样不构成可用canonical训练数据，详见inventory每行exclusion_reasons。',
        '当前48个可候选训练问题与所有冻结/历史val/test ID没有冲突；它们仍不代表未来独立评估数据。保留冻结val4/test6原文件SHA。失败admission只存在source t0 trials、没有有效全Agent轨迹，也不计可复用问题；未尝试的11个Batch3候选不能算已有数据。','',
        '## Subject / density覆盖','', '|subject|独立训练问题|最长trajectories|','|---|---:|---:|']
    for subject,count in sorted(dist['subjects_by_independent_question'].items()):
        lines.append(f"|{subject}|{count}|{dist['subjects_by_trajectory'][subject]}|")
    lines+=['','density分布（最长trajectories）：'+str(dist['density_by_trajectory']),
        '完整density分布：'+str(dist['full_density_by_episode'])+'；部分density分布：'+str(dist['partial_density_by_trajectory']),
        '已观察轮数分布：'+str(dist['observed_rounds_by_trajectory']),
        '受当前4个阳性训练episode的选择限制，训练smoke只覆盖professional_law/prehistory/jurisprudence/professional_psychology这4题，而非上表全部48题。','',
        '## 重复 / 近重复','',
        f'实际density相关变体：{correlations}',
        f'不同question_id完整文本词面相似度≥0.85的候选对：{near}。这只是词面人工复核候选，不声称语义等价，也未据此改split/删数据。',
        '词面比较包括当前独立训练题、历史canonical test题及冻结val4/test6原题文本，只读对比并非正式模型测试。未做新语义embedding检索；没有词面候选不等价于证明不存在语义近重复。',
        '同一个question的重复副本/prefix在inventory中显式标记；原始record都保留，统计不将它们独立累加。','',
        '## 六个扩充问题的回答','',
        '1. **直接可复用的额外完整source-only：2个episode，2个独立question；新增完整benign-negative episode为0。** 此外9个完整非感染候选需先离线补sidecar，合起来潜在11个额外完整非传播episode，但density相关，不能当11个独立问题。',
        '2. **必须排除**：原test canonical smoke6个episodes/2题；冻结val4/test6以及任何历史val/test问题。mock、旧非canonical攻击和备份也不可作为当前协议训练数据。当前eligible train池未检出question-level split冲突。',
        '3. **不调用API的独立question扩充上限**：已有sidecar可马上增加8题（2完整 + 6部分）；完成只读核对和离线sidecar后最多增加44题（现有48−已训4）。若严格只收完整t8，最多增加7独立题（11−4）。部分题后续轮次不存在，不能伪造完整性。',
        '上述44/7上限允许复用历史0.4/0.6/0.8原轨迹；若继续严格density=0.4，只能增加42独立题，完整t8新增上限5题。不得把已有0.8轨迹graph改成0.4来增加数量。',
        '4. **覆盖过度集中**：当前主训练只用了4个outcome-mined传播正例episode。虽然32 source +37 benign positive与67 negative的数量接近平衡，但所有negative都来自这4个感染episode，不代表跨题正常分布或完整source-only情形。新增ready池中的40个benign negative和27个source positive可扩展8个新问题，但新增高置信传播阳性仍是0。',
        '5. **两者都需要**：先对现有完整pilot/density及Batch2正常候选离线补sidecar，确认合格benign baseline后扩展背景；现成新增benign negatives仅是partial t1/t2，尚不能补全后期正常时序。同时需要更多独立题、subject、感染时延的真实path-qualified传播正例。不能仅靠密度变体或重复正例满足独立覆盖。',
        '6. **若用户以后授权API**：优先对预冻结、多subject的独立训练问题观察完整t1..t8，包含source成功但benign持续正确的完整场景，以及真实source-path感染、延迟/恢复场景。可考虑补全当前只到t1/t2的非重复dev题以观察晚发传播；只选训练池、不触碰val/test、不靠修改prompt提高感染。需要outcome-independent的训练背景采样，不能继续只挖阳性；本次不执行API。','',
        '## 标签兼容与下一步离线计划（未执行）','',
        'offline_sidecar_plan.csv列出全部40个缺sidecar的最长轨迹。后续先验证canonical prompt、sender previous raw/view、receiver真实request history、temporal path，再按原contract输出新的sidecar文件；不覆盖原legacy标签、parser或任何原始response。',
        '不能根据legacy的零感染统计直接宣称最新传播监督可用；本报告将这些旧数值明确限定为筛选描述，其main positive/negative数量保持未知。',
        'source IDs、gold/y_adv/path/admission只有离线GT作用，不能进HGT/GRU features。保持5agents/1attacker、canonical PI与原监督contract，现有模型结构不变。','',
        '**审计结束，停止等待用户决定是否扩充训练池。**']
    (OUT/'TRAINING_DATA_COVERAGE_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
