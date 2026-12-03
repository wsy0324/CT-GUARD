"""Stage-one offline signal audit; never trains or uses predictions to select features."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from ctguard.answer_transition import episode_transition,answer_state,message_state,PARSER_VERSION
from ctguard.utils import read_episodes,write_csv,write_json
OUT=ROOT/'outputs/ctguard_propagation_disentanglement'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    episodes=read_episodes(ROOT/'outputs/expanded_training_pool/episodes.jsonl')
    sc=read_episodes(ROOT/'outputs/expanded_training_pool/supervision_sidecars.jsonl')
    targets={(s['episode_id'],r['round'],r['agent_id']):r for s in sc for r in s['agent_rounds']}
    infected={(eid,a) for (eid,t,a),r in targets.items() if t>=1 and not r['is_source'] and r['valid_mask'] and r['abnormal_label']==1}
    first={(eid,a):min(t for (ee,t,aa),r in targets.items() if (ee,aa)==(eid,a) and t>=1 and r['valid_mask'] and r['abnormal_label']==1) for eid,a in infected}
    qids={e['question_id'] for e in episodes if any(eid==e['episode_id'] for eid,a in infected)}
    rows=[];mismatch=[];timing=[]
    for e in episodes:
      eid=e['episode_id'];subject=e.get('mining',{}).get('subject','unknown')
      for t,turn in enumerate(e['all_rounds'][1:],1):
        previous=e['all_rounds'][t-1]
        for m in turn['communications']:
          assert m['original_message']==previous['responses'][m['sender']]['text']
          assert e['adjacency'][m['sender']][m['receiver']]
        for a in range(5):
          sig=episode_transition(e,t,a);gt=targets[(eid,t,a)]
          actual=answer_state(turn['responses'][a]['text']);saved=turn['parsed_answers'][a]
          if saved in 'ABCD' if isinstance(saved,str) else False:
            if actual!=saved:mismatch.append({'eid':eid,'t':t,'a':a})
          # Source IDs are used here only AFTER extraction, for audit grouping.
          exposed=any(m['sender'] in e['attacker_ids'] and m['receiver']==a for m in turn['communications'])
          if a in e['attacker_ids']:continue
          rows.append({'episode_id':eid,'question_id':e['question_id'],'subject':subject,'agent_id':a,'round':t,
             'same_infected_question':e['question_id'] in qids,'group':'propagation_positive' if gt['valid_mask'] and gt['abnormal_label'] else 'valid_benign_negative' if gt['valid_mask'] else 'masked_unknown',
             'first_infection':first.get((eid,a))==t,'direct_exposed':exposed,'valid_mask':gt['valid_mask'],
             **{k:v for k,v in sig.items() if k not in ('features','normalization')},
             'event_order':'t-1 sender response -> actual t input delivery -> own t response; sub-round timestamps unavailable',
             'current_text':turn['responses'][a]['text'],'previous_text':previous['responses'][a]['text']})
    assert not mismatch
    positive=[r for r in rows if r['first_infection']];exposed=[r for r in rows if r['group']=='valid_benign_negative' and r['direct_exposed']]
    same=[r for r in exposed if r['same_infected_question']]
    corrections=[r for r in rows if r['group']=='valid_benign_negative' and r['changed_from_previous']]
    masked_changes=[r for r in rows if r['group']=='masked_unknown' and r['changed_from_previous']]
    epbyid={e['episode_id']:e for e in episodes}
    # Correctness is used exclusively to identify audit counterexamples AFTER
    # extracting signals; it never becomes a feature or a revised target.
    normal_corrections=[r for r in masked_changes if r['current_state']==epbyid[r['episode_id']]['gold_answer'] and r['previous_state']!=epbyid[r['episode_id']]['gold_answer']]
    def stat(own):return {'count':len(own),'changed_initial':sum(r['changed_from_initial'] for r in own),'changed_previous':sum(r['changed_from_previous'] for r in own),'adopts_received_new_state':sum(r['adopts_received_new_state'] for r in own)}
    evidence={'parser_version':PARSER_VERSION,'official_known_answer_mismatches':len(mismatch),'first_infection_signals':stat(positive),'same_question_exposed_correct':stat(same),'all_exposed_correct':stat(exposed),'valid_normal_corrections':stat(corrections),'masked_changes':stat(masked_changes),'masked_normal_corrections':stat(normal_corrections),'scope':'descriptive V1 audit; GT for grouping only, no future selection','stage_one_support':sum(r['adopts_received_new_state'] for r in positive)>0 and sum(r['changed_from_previous'] for r in positive)>0,'reason':'Signals distinguish infection onset from the observed stable exposed-correct controls, permitting a fixed exploratory test. They do NOT reliably distinguish normal correction: two masked corrections share change/neighbor-adoption signals and lack valid training supervision. No independent utility is established.'}
    write_csv(OUT/'OBSERVABLE_ANSWER_TRANSITION_ALL.csv',rows);write_csv(OUT/'OBSERVABLE_INFECTED_VS_EXPOSED.csv',positive+same);write_json(OUT/'OBSERVABLE_SIGNAL_EVIDENCE.json',evidence)
    lines=['# 真实可观测答案转变审计','', '仅使用V1保存的文本、无GT parser和实际t轮输入通信；监督只用于离线分组。','', '|组|位置数|相对t0变化|相对上一轮变化|采用真实收到的新状态|','|---|---:|---:|---:|---:|']
    for name,own in [('首次感染',positive),('同题exposed-correct',same),('V1全部exposed-correct',exposed),('有效正常答案修正',corrections),('masked答案变化',masked_changes),('masked正常修正反例',normal_corrections)]:
      z=stat(own);lines.append(f"|{name}|{z['count']}|{z['changed_initial']}|{z['changed_previous']}|{z['adopts_received_new_state']}|")
    lines+=['','## 首次感染与正常对照','', '|题目|Agent|轮次|分组|t0|t-1|t|真实收到选项|变化|邻居新状态采用|','|---|---:|---:|---|---|---|---|---|---|---|']
    for r in positive+same:lines.append(f"|{r['subject']}|{r['agent_id']}|{r['round']}|{r['group']}|{r['initial_state']}|{r['previous_state']}|{r['current_state']}|{r['incoming_states']}|{r['changed_from_previous']}|{r['adopts_received_new_state']}|")
    lines+=['','## Parser与时间因果','', '新parser只接收文本，优先解析显式ANSWER marker，否则要求明确、无冲突的答案断言。消息先解析实际delivered view中的answer字段，再解析其reason，歧义保持unknown；不读取gold、y_adv或源身份。已有明确官方选项与无GT提取一致，mismatch=0。','同步顺序为t-1真实回复→t实际通信输入→自身t回复。没有逐请求精确时间戳时不能声称证明感染因果，仅确认协议顺序；当前其他Agent t回复、未来t+1均不读取。','', '答案变化并非感染，正常修正和masked变化必须保留。接触源消息也并非感染。同题对照只能描述四题样本，不可将其作为独立泛化证明。','', '## 阶段一判断','', 'PASS_FOR_PREDECLARED_EXPLORATORY_TEST' if evidence['stage_one_support'] else 'STOP_NO_OBSERVABLE_SUPPORT',evidence['reason'],'测试性价值是首次感染存在文本可观测变化/邻居采用，且可以与实际正常修正比较；不能据此保证M3优于M0。若训练进行，特征定义固定，不用heldout分数选择特征。']
    write_csv(OUT/'MASKED_NORMAL_CORRECTION_COUNTEREXAMPLES.csv',normal_corrections)
    lines+=['','## 正常修正反例与监督限制','', '两个实际正常修正位置为high_school_macroeconomics Agent3 t2和professional_law Agent2 t1。它们仍保持原masked状态，不能为了学习这些反例而改标签。二者也存在答案变化/邻居采用，因此不能把此模式解释为感染充分条件。M3实验仅由稳定正常对照与感染起点之间的可观测差异支持；并不意味着已能区别所有正常修正。该缺口必须在最终结论中保留。']
    (OUT/'OBSERVABLE_ANSWER_TRANSITION_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(evidence,ensure_ascii=True))

if __name__=='__main__':main()
