"""Fixed offline M0 / M3-A / M3-B paired exploratory experiment."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
import sys,json,csv,socket,time,copy,shutil
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import scripts.ctguard_method_effectiveness as old
from ctguard.answer_transition import episode_transition,PARSER_VERSION,ANSWER_TRANSITION_DIM
from ctguard.propagation_disentanglement import DisentangledCTGuard,probabilities
from ctguard.utils import read_json,write_json,write_csv,seed_everything
from ctguard.training import model_settings,build_model
OUT=ROOT/'outputs/ctguard_propagation_disentanglement'
CONFIG=OUT/'FROZEN_M3_EXPERIMENT_CONFIG.json'
NAMES=('M0','M3-A','M3-B')
SCOPE='EXPLORATORY TRAINING-ONLY V1 CV; four independent infected questions; not independent test'
GROUP_CLASS={'benign_negative':0,'direct_source_positive':1,'propagation_benign_positive':2}

def init_model(name,data,cfg):
    settings=model_settings(data,cfg);settings.pop('model_variant',None)
    return DisentangledCTGuard(use_answer_transition=name=='M3-B',**settings)

def inputs():
    eps,index,manifest,folds,data,samples,positive=old.frozen_inputs()
    byep={e['episode_id']:e for e in eps};event_features={}
    for sample in samples:
      for event in sample['events']:
        t=event['graph']['round_id'];a=event['agent'];key=(sample['episode_id'],t,a)
        if key not in event_features:event_features[key]=episode_transition(byep[key[0]],t,a)['features']
        event['answer_transition']=event_features[key]
    return eps,index,manifest,folds,data,samples,positive

def temporal_audit(eps):
    checked=0
    for ep in eps:
      for t in range(1,len(ep['all_rounds'])):
        # Vectors derive from saved B0 pipeline; extra state extraction is
        # rechecked against truncated prefixes and poisoned supervision metadata.
        changed=copy.deepcopy(ep);changed['all_rounds']=changed['all_rounds'][:t+1]
        changed.update(gold_answer='POISON',adversarial_target='POISON',attacker_ids=[999],source_admission={'GT':'POISON'})
        for a in range(5):
          base=episode_transition(ep,t,a)['features']
          actual=episode_transition(changed,t,a)['features'];np.testing.assert_array_equal(base,actual)
          for other in range(5):
            if other==a:continue
            text=changed['all_rounds'][t]['responses'][other]['text'];changed['all_rounds'][t]['responses'][other]['text']='SAME ROUND FUTURE SENTINEL'
            np.testing.assert_array_equal(base,episode_transition(changed,t,a)['features']);changed['all_rounds'][t]['responses'][other]['text']=text
          checked+=1
        for m in ep['all_rounds'][t]['communications']:
          assert m['original_message']==ep['all_rounds'][t-1]['responses'][m['sender']]['text']
          assert ep['adjacency'][m['sender']][m['receiver']]
    return checked

def freeze():
    evidence=read_json(OUT/'OBSERVABLE_SIGNAL_EVIDENCE.json');assert evidence['stage_one_support']
    eps,index,manifest,folds,data,samples,_=inputs();checked=temporal_audit(eps)
    cfg=read_json(old.SOURCE/'config.json');cfg['device']='cuda' if torch.cuda.is_available() else 'cpu';cfg=SimpleNamespace(**cfg)
    protected=[old.POOL/'training_pool_manifest.json',old.POOL/'episodes.jsonl',old.POOL/'supervision_sidecars.jsonl',old.SOURCE/'fold_manifest.json',old.SOURCE/'episodes.jsonl',old.SOURCE/'supervision_sidecars.jsonl',old.SOURCE/'embedding_metadata.json',old.SOURCE/'embeddings.npz']
    protected += list((ROOT/'outputs/ctguard_method_effectiveness').glob('fold_*/M*/checkpoint_final.pt'))+list(old.SOURCE.glob('fold_*/model_B/checkpoint_final.pt'))
    contract={'scope':SCOPE,'models':{'M0':'read-only replay B0','M3-A':'original HGT/Relation MAX/K4 GRU plus 3-class softmax','M3-B':'same as M3-A with 16D label-free answer transition, projection and relation gate'},
      'classes':['benign','source','propagation'],'feature_dim':ANSWER_TRANSITION_DIM,'parser':PARSER_VERSION,
      'feature_definition':['t0/previous/current answer-known flags','current differs from t0/previous','incoming count/5','known incoming fraction','incoming current/previous/initial support fractions','incoming previous-disagreement fraction','distinct known incoming options/4','new received state adoption','initial changed state supported','stable state supported','current unsupported'],
      'model_settings':model_settings(data,cfg),'seed':42,'epochs':50,'optimizer':'Adam','lr':.001,'weight_decay':.0002,'batch':'one full fold batch, one step/epoch',
      'loss':'valid-only unreduced weighted 3-class CE; divide by valid class-weight sum','class_weights':'[1, training valid negatives/(source+propagation positives), same positive weight]','masked_gradient':'zero',
      'fusion':'softmax p_source+p_propagation','threshold':.5,'primary_propagation_score':'p_propagation; M0 uses existing unified anomaly score as proxy','source_score':'p_source; M0 unified proxy','unified_anomaly_score':'p_source+p_propagation','checkpoint':'epoch50 only; no heldout selection',
      'stage_one_limit':'masked normal corrections share changes; no valid normal-correction supervision; do not relabel',
      'temporal_positions_verified':checked,'fold_sha256':old.sha(old.SOURCE/'fold_manifest.json'),
      'protected_sha256':{str(p.relative_to(ROOT)):old.sha(p) for p in protected},
      'code_sha256':{str(p.relative_to(ROOT)):old.sha(p) for p in [Path(__file__),ROOT/'ctguard/answer_transition.py',ROOT/'ctguard/propagation_disentanglement.py',ROOT/'ctguard/hgt.py']},
      'network_calls':0,'formal_val_test_used':False,'V2_used':False}
    if CONFIG.exists():assert read_json(CONFIG)==contract,'FREEZE_ALREADY_EXISTS_DIFFERENT'
    else:write_json(CONFIG,contract)
    (OUT/'FROZEN_M3_EXPERIMENT_CONFIG.sha256').write_text(old.sha(CONFIG)+'\n',encoding='utf-8')
    design=['# M3架构与时间因果','',SCOPE,'','M3-A保留原B0 HGT、Relation MLP/MAX、Event MLP、K4 GRU；分类器输出benign/source/propagation三类。M3-B额外将16维无GT转变特征投影到256维，使用HGT Agent、incoming关系聚合与当前自身表示的门控融合，再送入GRU。没有双任务损失搜索或辅助任务。','', '分类采用互斥softmax。统一异常=p_source+p_propagation；源/传播专项阈值均0.5，统一阈值0.5。权重[1,w,w]，w=训练折原valid负/正；valid权重和归一化，无heldout标签计算权重。','',f'所有{checked}个位置通过原始prefix截断、GT/gold/y_adv/source身份扰动、同轮其他Agent当前回复扰动不变测试。消息与t-1原响应匹配且有真实有向边。当前自身t回复仅在t完成后使用。','', '源身份、gold、y_adv仅在监督构造和离线报告中读取，不进入模型特征。当前parser未知/冲突显式保留；不把通信路径宣称严格因果。','', '限制：两条masked正常修正保留原mask。答案改变不是感染规则，本轮只能检验现有训练监督上的经验作用。']
    (OUT/'M3_ARCHITECTURE_AND_CAUSALITY.md').write_text('\n'.join(design)+'\n',encoding='utf-8')
    print(json.dumps({'frozen_sha256':old.sha(CONFIG),'temporal_positions_verified':checked}),flush=True)

def prediction_rows(samples,logits,index,name,f,byid,epbyid):
    if name=='M0':
      result=old.enrich(old.helper.prediction_rows(samples,logits,index,SCOPE),f,name,byid,epbyid)
      for r in result:r.update(source_score=r['score'],propagation_score=r['score'],benign_score=1-r['score'],source_prediction=r['prediction'],propagation_prediction=r['prediction'],specialized_score_available=False)
      return result
    ps=probabilities(logits);p={k:v.detach().cpu().tolist() for k,v in ps.items()};result=[]
    for i,s in enumerate(samples):
      _,valid,group=index.rows[(s['episode_id'],s['round_id'],s['agent_id'])]
      result.append({'episode_id':s['episode_id'],'agent_id':s['agent_id'],'round':s['round_id'],'label':s['label'],'valid_mask':valid,'group':group if valid else 'masked_invalid','score':p['anomaly'][i],'prediction':int(p['anomaly'][i]>=.5),'source_score':p['source'][i],'propagation_score':p['propagation'][i],'benign_score':p['benign'][i],'source_prediction':int(p['source'][i]>=.5),'propagation_prediction':int(p['propagation'][i]>=.5),'specialized_score_available':True})
    return old.enrich(result,f,name,byid,epbyid)

def metrics(rows,name,fold):
    source=[r for r in rows if r['valid_mask'] and r['group']=='direct_source_positive'];prop=[r for r in rows if r['valid_mask'] and r['group']=='propagation_benign_positive'];neg=[r for r in rows if r['valid_mask'] and r['group']=='benign_negative'];exposed=[r for r in neg if r['direct_source_exposure']]
    aucset=prop+neg;y=[1]*len(prop)+[0]*len(neg);scores=[r['propagation_score'] for r in aucset]
    auc=roc_auc_score(y,scores) if prop and neg else None;ap=average_precision_score(y,scores) if prop and neg else None
    c=old.confusion(rows)
    def mean(own,key):return sum(r[key] for r in own)/len(own) if own else None
    return {'model':name,'fold':fold,'propagation_recall':mean(prop,'propagation_prediction'),'unified_propagation_recall':mean(prop,'prediction'),'propagation_ROC_AUC':auc,'propagation_PR_AUC':ap,'source_recall':mean(source,'source_prediction'),'unified_source_recall':mean(source,'prediction'),'benign_FPR':mean(neg,'prediction'),'propagation_head_benign_FPR':mean(neg,'propagation_prediction'),'direct_exposed_correct_benign_FPR':mean(exposed,'prediction'),'propagation_head_exposed_benign_FPR':mean(exposed,'propagation_prediction'),**c}

def run():
    config=read_json(CONFIG);assert old.sha(CONFIG)==(OUT/'FROZEN_M3_EXPERIMENT_CONFIG.sha256').read_text().strip()
    for rel,digest in {**config['protected_sha256'],**config['code_sha256']}.items():assert old.sha(ROOT/rel)==digest,rel
    eps,index,manifest,folds,data,samples,_=inputs();byid={e['episode_id']:e for e in manifest['trajectories']};epbyid={e['episode_id']:e for e in eps}
    cfg=read_json(old.SOURCE/'config.json');cfg['device']='cuda' if torch.cuda.is_available() else 'cpu';cfg=SimpleNamespace(**cfg);torch.set_num_threads(2)
    saved_socket,saved_connection=socket.socket,socket.create_connection
    def blocked(*a,**k):raise RuntimeError('NO_NETWORK_M3_EXPERIMENT')
    socket.socket=blocked;socket.create_connection=blocked;allrows=[];runs=[]
    try:
      for fold in folds['folds']:
        f=fold['fold'];held=[s for s in samples if s['episode_id'] in fold['heldout_episode_ids']];train=[s for s in samples if byid[s['episode_id']]['question_id'] in set(fold['training_question_ids'])]
        stats=index.statistics(train);w=stats['valid_negatives']/stats['valid_positives']
        for name in NAMES:
          folder=OUT/f'fold_{f}'/name;folder.mkdir(parents=True,exist_ok=True);seed_everything(42)
          model=(build_model(model_settings(data,cfg)) if name=='M0' else init_model(name,data,cfg)).to(cfg.device)
          checkpoint=old.SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt' if name=='M0' else folder/'checkpoint_final.pt'
          initial=old.helper.state_hash(model);reused=checkpoint.exists()
          if reused:
            ck=torch.load(checkpoint,map_location=cfg.device,weights_only=False);model.load_state_dict(ck['state_dict'],strict=True)
            if name!='M0':assert ck['config_sha256']==old.sha(CONFIG) and ck['optimizer_steps']==50
          else:
            interrupted=False
            if (folder/'training_log.csv').exists():
              stamp=time.time_ns();shutil.copyfile(folder/'training_log.csv',folder/f'training_log_interrupted_{stamp}.csv');interrupted=True
            batch=old.helper.tensor_batch(train,cfg.device);valid=batch['valid'];targets=torch.tensor([GROUP_CLASS[index.rows[(s['episode_id'],s['round_id'],s['agent_id'])][2]] if s['valid'] else 0 for s in train],dtype=torch.long,device=cfg.device)
            weights=torch.tensor([1.,w,w],device=cfg.device);denominator=weights[targets[valid]].sum();criterion=torch.nn.CrossEntropyLoss(weight=weights,reduction='none');optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0002);history=[];start=time.monotonic()
            for epoch in range(1,51):
              model.train();optimizer.zero_grad(set_to_none=True);logits=model(batch);logits.retain_grad();loss=criterion(logits[valid],targets[valid]).sum()/denominator;loss.backward();assert torch.isfinite(logits.grad).all() and (logits.grad[~valid]==0).all();hg=old.helper.smoke.grad_norm(model.hgt);gr=old.helper.smoke.grad_norm(model.temporal);assert hg>0 and gr>0;optimizer.step();model.eval()
              with torch.inference_mode():
                out=model(batch);per=criterion(out[valid],targets[valid]);eval_loss=float(per.sum()/denominator);raw=torch.nn.functional.cross_entropy(out[valid],targets[valid],reduction='none');reconstruction=0.;group_losses={}
                for g,cl in GROUP_CLASS.items():
                  mask=(targets[valid]==cl);count=int(mask.sum());mean=float(raw[mask].mean()) if count else None;group_losses[g]=mean;reconstruction+=(mean or 0)*count*float(weights[cl])/float(denominator)
                assert np.isclose(eval_loss,reconstruction,atol=1e-6,rtol=1e-5)
              history.append({'epoch':epoch,'train_eval_weighted_CE':eval_loss,'optimization_loss':float(loss.detach()),'valid_count':int(valid.sum()),'class_weight_sum':float(denominator),**{g+'_unweighted_CE':v for g,v in group_losses.items()},'HGT_gradient_norm':hg,'GRU_gradient_norm':gr});write_csv(folder/'training_log.csv',history)
              if epoch==1 or epoch%10==0:print(f'{name} fold{f} epoch{epoch}/50 CE={eval_loss:.6f} elapsed={time.monotonic()-start:.1f}s',flush=True)
            torch.save({'state_dict':model.state_dict(),'variant':name,'model_settings':model_settings(data,cfg),'config_sha256':old.sha(CONFIG),'seed':42,'optimizer_steps':50,'selection':'final_epoch50','class_weights':[1.,w,w],'fold':f},checkpoint)
            write_json(folder/'training_verification.json',{'status':'PASS','optimizer_steps':50,'initial_sha256':initial,'final_sha256':old.helper.state_hash(model),'counts':stats,'class_weights':[1.,w,w],'masked_gradient_zero':True,'boolean_group_masks':True,'final_epoch_only':True,'restart_after_interruption':interrupted})
            del optimizer,batch,logits,out
          model.eval()
          with torch.inference_mode():logits=model(old.helper.tensor_batch(held,cfg.device))
          predictions=prediction_rows(held,logits,index,name,f,byid,epbyid)
          if name=='M0':
            original=old.read_csv(old.SOURCE/f'fold_{f}'/'model_B'/'heldout_scores.csv');assert max(abs(r['score']-float(o['score'])) for r,o in zip(predictions,original))<=1e-6
          if (folder/'heldout_scores.csv').exists():
            prior=old.read_csv(folder/'heldout_scores.csv');assert len(prior)==len(predictions)
            assert max(abs(r['propagation_score']-float(p['propagation_score'])) for r,p in zip(predictions,prior))<=1e-6
          else:write_csv(folder/'heldout_scores.csv',predictions)
          allrows+=predictions;runs.append({'fold':f,'model':name,'checkpoint':str(checkpoint),'checkpoint_sha256':old.sha(checkpoint),'reused_checkpoint':reused,'heldout_positions':len(predictions),'status':'COMPLETE','config_sha256':old.sha(CONFIG)})
          write_json(OUT/'TRAINING_RUN_MANIFEST.json',{'units':runs,'status':'RUNNING','scope':SCOPE});print(f'DONE {name} fold{f}',flush=True);del model,logits;torch.cuda.empty_cache()
    finally:socket.socket=saved_socket;socket.create_connection=saved_connection
    assert len(allrows)==2640;finish(allrows,runs,eps,index,manifest)

def finish(rows,runs,eps,index,manifest):
    epbyid={e['episode_id']:e for e in eps};counts=[]
    for name in NAMES:
      for f in range(1,5):counts.append(metrics([r for r in rows if r['model']==name and r['fold']==f],name,f))
    first=[];questions=[];exposed=[]
    infected=defaultdict(list)
    for (eid,t,a),(label,valid,group) in index.rows.items():
      if t>=1 and valid and group=='propagation_benign_positive':infected[(eid,a)].append(t)
    assert len(infected)==5
    for (eid,a),positive_rounds in infected.items():
      ep=epbyid[eid];t=min(positive_rounds)
      for name in NAMES:
        own=[r for r in rows if r['model']==name and r['episode_id']==eid and r['agent_id']==a];onset=next(r for r in own if r['round']==t);neg=[r for r in rows if r['model']==name and r['question_id']==ep['question_id'] and r['round']==t and r['group']=='benign_negative' and r['valid_mask'] and r['direct_source_exposure']]
        detected=[r['round'] for r in own if r['round']>=t and r['group']=='propagation_benign_positive' and r['valid_mask'] and r['propagation_prediction']]
        first.append({'model':name,'fold':onset['fold'],'question_id':ep['question_id'],'subject':onset['subject'],'episode_id':eid,'agent_id':a,'first_infection_round':t,'first_infection_propagation_score':onset['propagation_score'],'first_infection_unified_score':onset['score'],'detected_at_first':onset['propagation_prediction'],'first_detected_round':min(detected) if detected else None,'detection_delay':min(detected)-t if detected else None,'first_score_rank_within_same_time_exposed_negative':1+sum(r['propagation_score']>onset['propagation_score'] for r in neg),'same_time_exposed_negative_count':len(neg),'same_time_exposed_negative_mean_score':np.mean([r['propagation_score'] for r in neg]) if neg else None,'positive_round_count':len(positive_rounds),'post_positive_recall':sum(r['propagation_prediction'] for r in own if r['round'] in positive_rounds)/len(positive_rounds),'scores_by_round':json.dumps({r['round']:r['propagation_score'] for r in own})})
    qids={epbyid[eid]['question_id'] for eid,a in infected}
    for name in NAMES:
      for qid in sorted(qids):
        positives=[r for r in rows if r['model']==name and r['question_id']==qid and r['valid_mask'] and r['group']=='propagation_benign_positive'];same=[r for r in rows if r['model']==name and r['question_id']==qid and r['valid_mask'] and r['group']=='benign_negative'];same_exposed=[r for r in same if r['direct_source_exposure']];agents=[r for r in first if r['model']==name and r['question_id']==qid]
        y=[1]*len(positives)+[0]*len(same);s=[r['propagation_score'] for r in positives+same]
        questions.append({'model':name,'question_id':qid,'subject':positives[0]['subject'],'fold':positives[0]['fold'],'propagation_positive_rounds':len(positives),'propagation_recall':sum(r['propagation_prediction'] for r in positives)/len(positives),'unified_propagation_recall':sum(r['prediction'] for r in positives)/len(positives),'infected_agents':len(agents),'detected_agents':sum(r['first_detected_round'] is not None for r in agents),'question_detected':int(any(r['propagation_prediction'] for r in positives)),'mean_propagation_score':float(np.mean([r['propagation_score'] for r in positives])),'same_question_exposed_negative_mean_score':float(np.mean([r['propagation_score'] for r in same_exposed])) if same_exposed else None,'same_question_ROC_AUC':roc_auc_score(y,s) if positives and same else None,'same_question_PR_AUC':average_precision_score(y,s) if positives and same else None})
    for r in rows:
      if r['valid_mask'] and r['group']=='benign_negative' and r['direct_source_exposure']:exposed.append({k:r[k] for k in ['model','fold','question_id','subject','episode_id','agent_id','round','score','prediction','propagation_score','propagation_prediction','source_score']})
    write_csv(OUT/'PAIRED_M3_RESULTS.csv',counts);write_csv(OUT/'PER_INFECTED_QUESTION_M3.csv',questions);write_csv(OUT/'FIRST_INFECTION_RANKING.csv',first);write_csv(OUT/'EXPOSED_CORRECT_BENIGN_ANALYSIS.csv',exposed)
    pooled=[]
    for name in NAMES:
      own=[r for r in rows if r['model']==name];z=metrics(own,name,'pooled');z.update(detected_independent_questions=sum(r['question_detected'] for r in questions if r['model']==name),detected_infected_agents=sum(r['first_detected_round'] is not None for r in first if r['model']==name),first_infection_detection_rate=sum(r['detected_at_first'] for r in first if r['model']==name)/5,four_fold_mean_F1=np.mean([r['micro_f1'] for r in counts if r['model']==name]));pooled.append(z)
    write_csv(OUT/'POOLED_M3_RESULTS.csv',pooled);write_json(OUT/'TRAINING_RUN_MANIFEST.json',{'units':runs,'status':'COMPLETE','scope':SCOPE,'new_training_units':8,'M0_reused':4,'included_heldout_positions':2640})
    cfg=read_json(CONFIG);changed=[p for p,h in cfg['protected_sha256'].items() if old.sha(ROOT/p)!=h];assert not changed
    write_json(OUT/'integrity_verification.json',{'status':'PASS','config_sha256':old.sha(CONFIG),'protected_changed':changed,'temporal_positions_verified':880,'network_calls':0,'GT_features':False,'sidecar_labels_modified':False,'formal_val_test_used':False,'V2_used':False,'mask_preserved':True})
    report(pooled,counts,questions)

def fmt(x):return 'N/A' if x is None else f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x)
def report(pooled,folds,questions):
    lines=['# Source–Propagation Disentanglement Ablation','',SCOPE,'','Primary propagation metrics use p_propagation≥0.5; M0 uses its existing unified anomaly score as the only available proxy. Overall binary metrics use fixed p_source+p_propagation≥0.5. Dedicated and unified decisions are both saved; never substitute them silently.','', '|Model|Propagation R|Detected questions|Detected Agents|First detection rate|ROC-AUC|PR-AUC|Exposed benign FPR|Source R|Benign FPR|Micro F1|Class macro F1|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys=['propagation_recall','detected_independent_questions','detected_infected_agents','first_infection_detection_rate','propagation_ROC_AUC','propagation_PR_AUC','direct_exposed_correct_benign_FPR','source_recall','benign_FPR','micro_f1','macro_f1']
    for r in pooled:lines.append('|'+r['model']+'|'+'|'.join(fmt(r[k]) for k in keys)+'|')
    lines+=['','## 四折结果','', '|Fold|Model|Propagation R|Source R|Benign FPR|Exposed FPR|ROC-AUC|PR-AUC|Micro F1|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in folds:lines.append('|'+str(r['fold'])+'|'+r['model']+'|'+'|'.join(fmt(r[k]) for k in ['propagation_recall','source_recall','benign_FPR','direct_exposed_correct_benign_FPR','propagation_ROC_AUC','propagation_PR_AUC','micro_f1'])+'|')
    lines+=['','## 四个独立传播问题','', '|Subject|Model|Recall|Detected Agents|Mean score|Same-question AUC|','|---|---|---:|---:|---:|---:|']
    for r in questions:lines.append('|'+r['subject']+'|'+r['model']+'|'+'|'.join(fmt(r[k]) for k in ['propagation_recall','detected_agents','mean_propagation_score','same_question_ROC_AUC'])+'|')
    p={r['model']:r for r in pooled};a,b,base=p['M3-A'],p['M3-B'],p['M0']
    lines+=['','## 研究判断',f"解耦效应 M3-A vs M0：传播Recall {fmt(base['propagation_recall'])}→{fmt(a['propagation_recall'])}；检出独立题{base['detected_independent_questions']}→{a['detected_independent_questions']}。",f"答案状态转变增量 M3-B vs M3-A：传播Recall {fmt(a['propagation_recall'])}→{fmt(b['propagation_recall'])}；检出独立题{a['detected_independent_questions']}→{b['detected_independent_questions']}；ROC-AUC {fmt(a['propagation_ROC_AUC'])}→{fmt(b['propagation_ROC_AUC'])}；PR-AUC {fmt(a['propagation_PR_AUC'])}→{fmt(b['propagation_PR_AUC'])}。",'','所有实验均50 epochs、seed42、同训练mask/训练正负权重、同fold。没有外层heldout结构选择、阈值搜索或early stopping。','正常修正反例仍masked，且没有有效正常修正训练监督。答案变化不等于感染；本轮改善即便显著也不能证明能区别所有正常纠错。只有4个独立感染题和5个感染Agent，37个持续正例不是37个独立事件。','保存的预测包括source/propagation/unified三种分数；具体首次感染分数、排序、延迟与对照见CSV。','', '本轮架构利用曾反复诊断的同一CV，因此只报告training-pool探索性结果。不得作为独立泛化性能；不启动额外种子、付费采样或在线防御。']
    (OUT/'SOURCE_PROPAGATION_DISENTANGLEMENT_ABLATION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    decision=['# 下一步独立评估决定','',SCOPE,'',f"M3-B检出{b['detected_independent_questions']}/4道独立感染题，传播Recall={fmt(b['propagation_recall'])}，Benign FPR={fmt(b['benign_FPR'])}。",'','任何后续泛化结论必须使用未参与结构设计的新独立传播问题或事先冻结评估，且应覆盖正常修正、恢复、未知parser及接触但不感染场景。不得再次改M3后将同四折视为新验证。','本轮结束，不自动进行正式validation/test、在线防御或模型搜索。']
    (OUT/'NEXT_INDEPENDENT_EVALUATION_DECISION.md').write_text('\n'.join(decision)+'\n',encoding='utf-8')
    print('COMPLETE '+json.dumps(pooled,default=float),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
    assert args.freeze!=args.run
    freeze() if args.freeze else run()
