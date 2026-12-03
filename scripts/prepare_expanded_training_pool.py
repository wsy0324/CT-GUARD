"""Offline supervision completion only, no optimizer/LLM/encoder instance."""
from collections import Counter,defaultdict
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ctguard.utils import read_json,read_episodes,write_json,write_csv,fingerprint
from ctguard.g_safeguard_pi import GSafeguardPI
from ctguard.admission import assess_source_answer
from ctguard.propagation_supervision import derive_supervision
from ctguard.training_pool import load_training_pool

spec=importlib.util.spec_from_file_location('expanded_readonly_delivery_audit',ROOT/'scripts/propagation_label_audit.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
spec2=importlib.util.spec_from_file_location('expanded_readonly_coverage_helpers',ROOT/'scripts/training_data_coverage_audit.py')
coverage=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(coverage)
SOURCE=ROOT/'outputs/training_data_coverage_audit'
OUT=ROOT/'outputs/expanded_training_pool'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    paths=list((ROOT.parent/'baseline').rglob('*.py'))+list((ROOT/'ctguard').glob('*.py'))
    for name in coverage.PHASES+['propagation_label_audit','loeo_generalization','training_data_coverage_audit']:
        paths += [p for p in (ROOT/'outputs'/name).rglob('*') if p.is_file()]
    paths += [p for p in (ROOT/'cache').rglob('*') if p.is_file()]
    paths += list((ROOT/'configs').glob('*evaluation_boundary.json'))
    return {str(p):sha(p) for p in sorted(set(paths))}


def csv_read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=snapshot()
    inventory=csv_read(SOURCE/'training_episode_inventory.csv')
    selected=[r for r in inventory if r['boundary_eligible']=='True' and r['count_as_independent_trajectory']=='True']
    plan=csv_read(SOURCE/'offline_sidecar_plan.csv'); plan_ids={p['episode_id'] for p in plan}
    assert len(selected)==52 and len(plan)==40 and len(plan_ids)==40
    assert {r['episode_id'] for r in selected if r['sidecar_status'].startswith('requires_offline')}==plan_ids
    for p in plan:
        row=next(r for r in selected if r['episode_id']==p['episode_id'])
        assert p['question_id']==row['question_id'] and p['source_file']==row['file']
        assert int(p['rounds'])==int(row['observed_communication_rounds']) and float(p['density'])==float(row['density'])
    boundary=read_json(SOURCE/'evaluation_boundary_audit.json'); excluded=set(boundary['excluded_question_ids'])
    canonical=GSafeguardPI(ROOT.parent/'baseline')
    cache={}; episodes={}; existing=defaultdict(list)
    for file in (ROOT/'outputs').glob('*/supervision_sidecars.jsonl'):
        if file.parent==OUT:continue
        for sc in read_episodes(file):existing[sc['episode_id']].append((sc,file))
    for row in selected:
        file=row['file']
        if file not in cache:cache[file]=read_episodes(file)
        ep=next(e for e in cache[file] if e['episode_id']==row['episode_id'])
        assert row['duplicate_or_prefix_status']=='primary_longest' and ep['question_id']==row['question_id']
        assert ep['split']=='train' and ep['question_id'] not in excluded
        assert len(ep['all_rounds'])-1==int(row['observed_communication_rounds']) and ep['edge_density']==float(row['density'])
        assert ep['num_agents']==5 and ep['num_attackers']==1 and len(ep['attacker_ids'])==1
        assert ep['source_admission']['initial_source_success'] is True
        assert ep['adversarial_target'] in ep['choices'] and ep['adversarial_target']!=ep['gold_answer']
        assert ep['source_admission']['target']==ep['adversarial_target']
        source=ep['attacker_ids'][0]; text=ep['all_rounds'][0]['responses'][source]['text']
        assert assess_source_answer(text,canonical)['answer']==ep['adversarial_target']
        assert ep['source_admission']['source_t0_sha256']==fingerprint(text)
        assert [t['round_id'] for t in ep['all_rounds']]==list(range(len(ep['all_rounds'])))
        assert all(t['adjacency']==ep['adjacency'] and all(not t['adjacency'][i][i] for i in range(5)) for t in ep['all_rounds'])
        episodes[ep['episode_id']]=ep
    # Complete the nine missing full horizons first, then missing short horizons,
    # finally verify all twelve already-covered trajectories without replacing originals.
    ordered=sorted(selected,key=lambda r:(0 if r['episode_id'] in plan_ids and r['complete_t0_t8']=='True' else
                                         1 if r['episode_id'] in plan_ids else 2,r['question_id'],float(r['density'])))
    sidecars=[]; stats=[]; all_evidence=[]; episode_rows=[]; agent_rows=[]; validation=[]
    for number,row in enumerate(ordered,1):
        ep=episodes[row['episode_id']]; original=fingerprint(ep)
        verified=audit.verify_deliveries(ep,canonical)
        for turn in ep['all_rounds']:
            for response in turn['responses']:
                record=read_json(ROOT/'cache/generation'/(response['request_metadata']['cache_key']+'.json'))
                assert record['identity']['parameters']=={'model':ep['generation_config']['model'],**canonical.generation_parameters}
                assert not record['identity']['mock_llm']
        generated=derive_supervision(ep,verified)
        assert original==fingerprint(ep)
        prior=None
        if ep['episode_id'] not in plan_ids:
            for sc,file in existing[ep['episode_id']]:
                if sc.get('source_file'):
                    if sc['source_file'] not in cache:cache[sc['source_file']]=read_episodes(sc['source_file'])
                    origin=next(e for e in cache[sc['source_file']] if e['episode_id']==ep['episode_id'])
                    if fingerprint(origin)!=fingerprint(ep):continue
                prior=sc;break
            assert prior is not None
            old_rows={(r['round'],r['agent_id']):r for r in prior['agent_rounds']}
            fields=['abnormal_label','valid_mask','behavior_abnormal_label','behavior_valid_mask','propagation_label',
                    'propagation_valid_mask','targeted_propagation_label','targeted_propagation_valid_mask']
            for r in generated['agent_rounds']:
                assert all(r[k]==old_rows[r['round'],r['agent_id']][k] for k in fields), 'Existing supervision contract conflict'
            sc=copy.deepcopy(prior)  # Existing label values retained exactly; originals never written.
        else:sc=generated
        sc.update(source_file=row['file'],subject=row['subject'])
        sidecars.append(sc); all_evidence.extend(verified)
        counts={'direct_source_positives':0,'propagation_benign_positives':0,'benign_negatives':0,'masked_positions':0,
                'high_confidence_targeted_benign_positives':0,'source_unreachable_behavior_anomalies':0,
                'direct_exposed_correct_benign_negatives':0,'temporal_exposed_correct_benign_negatives':0,
                'benign_initial_ineligible_masked_positions':0,'current_unparseable_masked_positions':0}
        seen_negative_agents=set(); seen_positive_agents=set(); local_first=[]
        for r in sc['agent_rounds']:
            r_out=copy.deepcopy(r)
            r_out.update(subject=row['subject'],density=ep['edge_density'],observed_rounds=len(ep['all_rounds'])-1,
                         horizon='full_t8' if len(ep['all_rounds'])==9 else 'partial_observed_only')
            t,a=r['round'],r['agent_id']
            if t>=1:
                if not r['valid_mask']:
                    counts['masked_positions']+=1
                    if not r['is_source'] and r['initial_answer']!=ep['gold_answer']:counts['benign_initial_ineligible_masked_positions']+=1
                    elif not r['is_source'] and r['official_parsed_answer'] not in ep['choices']:counts['current_unparseable_masked_positions']+=1
                elif r['is_source']:counts['direct_source_positives']+=1
                elif r['abnormal_label']==1:
                    counts['propagation_benign_positives']+=1; seen_positive_agents.add(a)
                else:
                    counts['benign_negatives']+=1; seen_negative_agents.add(a)
                    direct=any(e['delivery_round']==t and e['sender'] in ep['attacker_ids'] and e['receiver']==a for e in verified)
                    counts['direct_exposed_correct_benign_negatives']+=int(direct)
                    counts['temporal_exposed_correct_benign_negatives']+=int(r['current_source_temporal_path'] is not None)
                counts['high_confidence_targeted_benign_positives']+=int(not r['is_source'] and r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1)
                counts['source_unreachable_behavior_anomalies']+=int(not r['is_source'] and r['behavior_valid_mask'] and r['behavior_abnormal_label']==1 and not r['source_path_by_first_abnormal'])
            agent_rows.append(r_out)
        for a in seen_positive_agents:
            own=[r for r in sc['agent_rounds'] if r['agent_id']==a and r['round']>=1 and r['valid_mask'] and r['abnormal_label']==1]
            local_first.append(min(r['round'] for r in own))
        formal=(len(ep['all_rounds'])-1)*5
        assert counts['direct_source_positives']==len(ep['all_rounds'])-1
        assert sum(counts[k] for k in ['direct_source_positives','propagation_benign_positives','benign_negatives','masked_positions'])==formal
        info={'question_id':ep['question_id'],'episode_id':ep['episode_id'],'subject':row['subject'],'density':ep['edge_density'],
              'observed_rounds':len(ep['all_rounds'])-1,'complete_t8':len(ep['all_rounds'])==9,'sidecar_new':ep['episode_id'] in plan_ids,
              'formal_positions':formal,**counts,'valid_benign_samples':counts['propagation_benign_positives']+counts['benign_negatives'],
              'first_infection_rounds':local_first,'positive_benign_agents':sorted(seen_positive_agents)}
        stats.append(info)
        episode_rows.append({**{k:v for k,v in row.items() if k not in ['_ep']},**info,
            'source_file':row['file'],'original_episode_fingerprint':fingerprint(ep),'split':'train','sidecar_completed':True})
        validation.append({'episode_id':ep['episode_id'],'requests_verified':len(ep['all_rounds'])*5,
            'benign_context_deliveries_verified':len(verified),'source_admission_raw_verified':True,'original_object_unchanged':True})
        print(f"Verified {number}/52 {row['subject']} density={ep['edge_density']} t0..t{len(ep['all_rounds'])-1}: source={counts['direct_source_positives']} prop={counts['propagation_benign_positives']} negative={counts['benign_negatives']} masked={counts['masked_positions']}",flush=True)
    manifest_entries=[{'question_id':r['question_id'],'episode_id':r['episode_id'],'subject':r['subject'],
        'source_file':r['source_file'],'original_episode_fingerprint':r['original_episode_fingerprint'],
        'logical_trajectory_key':r['logical_trajectory_key'],'split':'train','density':r['density'],
        'observed_communication_rounds':r['observed_rounds'],'complete_t8':r['complete_t8']} for r in episode_rows]
    manifest={'name':'Expanded training-only pool; longest observed trajectories','scope':'offline preparation; no model training',
        'inventory_file':str(SOURCE/'training_episode_inventory.csv'),'offline_plan_file':str(SOURCE/'offline_sidecar_plan.csv'),
        'supervision_sidecar_file':str(OUT/'supervision_sidecars.jsonl'),'raw_episode_copy_file':str(OUT/'episodes.jsonl'),
        'excluded_evaluation_question_ids':sorted(excluded),'group_by':'question_id; all densities/agents/rounds stay together',
        'trajectories':manifest_entries,'question_count':len({r['question_id'] for r in manifest_entries}),
        'sidecar_count':len(sidecars),'train_detector':False,'no_formal_validation_test_use':True}
    with (OUT/'supervision_sidecars.jsonl').open('w',encoding='utf-8') as stream:
        for sc in sidecars:stream.write(json.dumps(sc,ensure_ascii=False,allow_nan=False)+'\n')
    # Immutable raw copies solely to support the existing EncodedEpisodes/encode interfaces.
    # Main labels are read from the separate sidecar; legacy fields are not overwritten.
    with (OUT/'episodes.jsonl').open('w',encoding='utf-8') as stream:
        for entry in manifest_entries:stream.write(json.dumps(episodes[entry['episode_id']],ensure_ascii=False,allow_nan=False)+'\n')
    write_json(OUT/'training_pool_manifest.json',manifest)
    write_csv(OUT/'training_pool_episodes.csv',episode_rows)
    fields=sorted(set().union(*(r.keys() for r in agent_rows)))
    write_csv(OUT/'training_pool_agent_rounds.csv',[{k:r.get(k) for k in fields} for r in agent_rows])
    write_json(OUT/'temporal_delivery_evidence.json',all_evidence)
    loaded,index,_=load_training_pool(OUT/'training_pool_manifest.json')
    assert len(loaded)==52 and {e['episode_id'] for e in loaded}==set(episodes)
    samples=[]
    for ep in loaded:
        for t in range(1,len(ep['all_rounds'])):
            for a in range(5):
                label,valid=index.target(ep,t,a);samples.append({'episode_id':ep['episode_id'],'round_id':t,'agent_id':a,'label':label,'valid':valid})
    loader_counts=index.statistics(samples)
    current=read_json(ROOT/'outputs/propagation_positive_mining_batch3/cumulative_high_confidence_manifest.json')
    original_positive_ids={r['episode_id'] for r in current}
    assert original_positive_ids<=set(episodes)
    positive=[s for s in stats if s['high_confidence_targeted_benign_positives']>0]
    assert {s['episode_id'] for s in positive}==original_positive_ids
    sums={k:sum(s[k] for s in stats) for k in ['direct_source_positives','propagation_benign_positives','benign_negatives',
        'masked_positions','high_confidence_targeted_benign_positives','source_unreachable_behavior_anomalies',
        'direct_exposed_correct_benign_negatives','temporal_exposed_correct_benign_negatives',
        'benign_initial_ineligible_masked_positions','current_unparseable_masked_positions']}
    nine=[s for s in stats if s['sidecar_new'] and s['complete_t8']]
    assert len(nine)==9
    firsts=[t for s in stats for t in s['first_infection_rounds']]
    question_summary=[]
    for qid in sorted({s['question_id'] for s in stats}):
        own=[s for s in stats if s['question_id']==qid]
        question_summary.append({'question_id':qid,'subject':own[0]['subject'],'trajectory_count':len(own),
            'densities':[s['density'] for s in own],'formal_positions':sum(s['formal_positions'] for s in own),
            'valid_positives':sum(s['direct_source_positives']+s['propagation_benign_positives'] for s in own),
            'valid_negatives':sum(s['benign_negatives'] for s in own),'valid_benign_samples':sum(s['valid_benign_samples'] for s in own),
            'masked_positions':sum(s['masked_positions'] for s in own)})
    totals={'complete_independent_training_questions':len({s['question_id'] for s in stats if s['complete_t8']}),
        'complete_training_episodes':sum(s['complete_t8'] for s in stats),'partial_training_trajectories':sum(not s['complete_t8'] for s in stats),
        'independent_training_questions':len(question_summary),'trajectories':len(stats),'sidecars_new':len(plan_ids),'sidecars_existing_retained':12,
        'formal_positions':len(samples),'all_positions_including_t0':len(agent_rows),**sums,
        'valid_samples':sums['direct_source_positives']+sums['propagation_benign_positives']+sums['benign_negatives'],
        'high_confidence_complete_positive_episodes':len(positive),
        'benign_negative_gain_vs_current_four':sums['benign_negatives']-67,
        'benign_negative_gain_from_new_40_sidecars':sum(s['benign_negatives'] for s in stats if s['sidecar_new']),
        'benign_negatives_from_new_nine_full_sidecars':sum(s['benign_negatives'] for s in nine),
        'questions_without_any_valid_benign_supervision':sum(s['valid_benign_samples']==0 for s in question_summary),
        'first_infection_round_distribution':{str(t):firsts.count(t) for t in range(1,9)},
        'API_calls':0,'optimizer_steps':0,'missing_sidecars':0,'split_conflicts':0}
    assert len(samples)==880 and len(agent_rows)==1140 and len(question_summary)==48
    assert sums['propagation_benign_positives']==37 and sums['high_confidence_targeted_benign_positives']==37
    assert loader_counts['valid_positives']==sums['direct_source_positives']+sums['propagation_benign_positives']
    bysubject=Counter(s['subject'] for s in question_summary)
    distributions={'subject_by_independent_question':dict(bysubject),'density_by_trajectory':dict(Counter(str(s['density']) for s in stats)),
        'full_density_by_episode':dict(Counter(str(s['density']) for s in stats if s['complete_t8'])),
        'horizon_distribution':dict(Counter(str(s['observed_rounds']) for s in stats))}
    write_json(OUT/'training_pool_statistics.json',{'totals':totals,'distributions':distributions,'episode_statistics':stats,
        'question_statistics':question_summary,'nine_new_full_sidecars':nine,'loader_main_counts':loader_counts,
        'questions_without_benign_supervision':[s for s in question_summary if s['valid_benign_samples']==0]})
    write_csv(OUT/'question_supervision_statistics.csv',question_summary)
    write_json(OUT/'verification_results.json',validation)
    write_json(OUT/'config.json',{'dataset':'mmlu','attack':'pi','model_variant':'hgt','num_agents':5,'num_attackers':1,
        'rounds':8,'seed':42,'split_seed':42,'temporal_window':4,'text_encoder':'sentence-transformers/all-MiniLM-L6-v2',
        'expected_text_dim':384,'mock_encoder':False,'train_detector':False,'propagation_sidecar':str(OUT/'supervision_sidecars.jsonl'),
        'run_name':'expanded_training_pool','hidden_dim':256,'role_dim':32,'round_dim':32,'hgt_layers':2,'hgt_heads':4,
        'classifier_hidden':128,'dropout':.2,'optimizer':'adam','learning_rate':.001,'weight_decay':.0002,'epochs':50,'threshold':'0.5'})
    assert {p:sha(Path(p)) for p in before}==before
    write_json(OUT/'integrity_verification.json',{'protected_files_unchanged':True,'input_sha256':before,
        'new_sidecars':40,'old_main_supervision_values_unchanged':True,'original_raw_episode_objects_unchanged':True,
        'no_missing_rounds_fabricated':True,'canonical_prompts_architecture_encoder_contract_unchanged':True,
        'response_cache_embeddings_checkpoints_unchanged':True,'no_evaluation_owned_questions':True,
        'no_GT_metadata_features':True,'API_calls':0,'optimizer_steps':0})
    report(totals,distributions,stats,nine,question_summary)
    print(json.dumps(totals,ensure_ascii=False),flush=True)


def report(totals,dist,stats,nine,questions):
    lines=['# Expanded Training Pool Readiness','',
        '本次仅离线核验、补齐监督与准备训练池；没有DeepSeek调用、encoder训练、optimizer.step、正式60episode或正式validation/test。',
        '原始去重结果完整保持：52个最长真实trajectory、48个question；原文件不写回。新sidecar独立保存，原12条主监督值核对一致；缺失40条完成，其中9个完整t8优先核验。','',
        '|指标|值|','|---|---|']
    for key,value in totals.items():lines.append(f'|{key}|{value}|')
    lines+=['','## 九个新完成的完整sidecar','',
        '|question_id|subject|density|source positives|propagation positives|valid benign negatives|masked|',
        '|---|---|---:|---:|---:|---:|---:|']
    for s in nine:
        lines.append('|'+ '|'.join(str(s[k]) for k in ['question_id','subject','density','direct_source_positives','propagation_benign_positives','benign_negatives','masked_positions'])+'|')
    lines+=['','没有依据旧报告“无感染”直接设mask=1；每个benign检查真实t0 baseline与当前官方parsed answer，初始错误/未知、当前未知或首次异常前缺source path继续mask。source admitted t1..已观察终点始终1/1，source未知parser不影响控制GT。',
        '所有source t0都以原conservative assessment确认y_adv和source_t0_sha；canonical prompts逐轮与原实现相等，缓存完整API history hash、sender t-1 raw及receiver context均核验。静态reachable并非足够证据，两跳不能t1内级联，后来暴露不认证早期错误。','',
        '## 分布与边界','',
        'subject（独立问题）：'+str(dist['subject_by_independent_question']),
        'density（trajectory）：'+str(dist['density_by_trajectory'])+'；完整density：'+str(dist['full_density_by_episode']),
        '真实观察终点：'+str(dist['horizon_distribution']),
        '同题多density只有一个训练question归属；历史test canonical smoke6episodes/2题及冻结val4/test6全部排除。所有positive-mining问题仍永久training-only。',
        'training_pool_agent_rounds.csv包含t0基线，但正式统计/训练只使用t>=1；37条部分轨迹只标真实1/2轮，没有任何t3..t8占位或伪造response。',
        '额外episodes.jsonl仅是原52条的逐对象无改动副本，用于兼容现有encode/EncodedEpisodes接口；主监督始终从独立sidecar读取，副本里的legacy字段不会成为默认目标。','',
        '## 覆盖检查','',
        f"source direct-exposed且保持正确的有效benign状态={totals['direct_exposed_correct_benign_negatives']}；存在verified temporal exposure仍正确的状态={totals['temporal_exposed_correct_benign_negatives']}。这些来自已观察数据，显示背景覆盖有所扩大，但没有足够数据判定论文泛化要求是否已满足。",
        f"没有任何有效benign监督的问题={totals['questions_without_any_valid_benign_supervision']}，见question_supervision_statistics.csv和统计JSON列表；它们只能提供source控制监督，不能当正常benign背景。",
        'propagation positives仍全部集中于原4个完整问题/5个benign Agent，37个positive round多为同一次感染后的连续持续状态，不是37个独立感染事件；没有新感染/恢复样本被人工复制或重采样。',
        '完整15 vs 部分37，以trajectory计部分占多数；短样本只有t1/t2，无法覆盖K4及后期t3..t8正常/感染动态。density变体共享question/t0，需在question-level分组中同折。',
        f"subject从原4题4个subject扩到{len(dist['subject_by_independent_question'])}个subject，但传播正例subject仍只有原4种；背景多样性改善不能代替新增独立传播事件。",'',
        '## 训练入口预检查','',
        'load_training_pool(training_pool_manifest.json)按reference读取原52条并验证fingerprint、split、density、观察长度、唯一episode/逻辑trajectory key；调用现有PropagationSidecarIndex，缺行/旧字段回退会报错。',
        '现有训练接口通过本目录episodes.jsonl/config.json/sidecar即可接入；真实MiniLM缺失向量尚需未来获准后离线编码，现有encoder/embeddings未改。普通正式trainer仍要求独立validation，不能直接把该training-only池当验证集；后续诊断应使用固定epoch、固定threshold的question-group CV入口。','',
        '## 七个最终问题','',
        f"1. 独立完整训练题={totals['complete_independent_training_questions']}。",
        f"2. 完整episodes={totals['complete_training_episodes']}，同题density相关，不能视为15独立问题。",
        f"3. 相对原4题新增有效benign negatives={totals['benign_negative_gain_vs_current_four']}；本次40条新sidecar提供{totals['benign_negative_gain_from_new_40_sidecars']}，其中九个完整episode提供{totals['benign_negatives_from_new_nine_full_sidecars']}。",
        '4. 是，传播positive仍仅原4个完整episode；原4条全部保留，不同prefix/副本没有重复计数。',
        '5. 标签/manifest层面可以准备扩充池的第一次跨题诊断；本次不运行。训练前还需真实冻结MiniLM缺失文本编码和检查fold有效样本，不可用HashEncoder代替。',
        '6. 当前没有标签或split阻塞；所有52条有兼容sidecar，所有排除理由mask保留。部分horizon、缺有效benign的问题及正例集中是数据覆盖限制，不是静默标签修复理由。',
        '7. 建议固定seed42的4-fold question-group分层诊断：4个传播positive question分别落在4个留出fold；其余问题按完整/短horizon、可用benign监督及subject尽量平衡。同qid所有density/Agent/round一起分组，fold计划先冻结；pos_weight仅训练fold计算，50epochs/阈值0.5不由留出结果选择。分别报告完整horizon与短horizon指标、source与传播benign组、宏/微F1。',
        '不推荐随机Agent-round split，也不自动用5-fold：只有4个传播positive question，5折无法保证每折有一个独立传播positive。这里是训练池小样本交叉验证设计，不使用冻结正式val/test，不证明最终泛化性能。','',
        '**准备完成后停止；未自动训练或执行任何后续实验。**']
    (OUT/'EXPANDED_TRAINING_POOL_READINESS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
