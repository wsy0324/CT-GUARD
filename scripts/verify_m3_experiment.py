"""Final offline verification and descriptive M3 supplements; no optimizer."""
import os,sys,json,csv,socket
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import scripts.ctguard_propagation_disentanglement as experiment
from ctguard.utils import read_json,write_json,write_csv
from ctguard.training import model_settings,build_model
from ctguard.answer_transition import episode_transition

def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    e=experiment;out=e.OUT;contract=read_json(e.CONFIG)
    assert e.old.sha(e.CONFIG)==(out/'FROZEN_M3_EXPERIMENT_CONFIG.sha256').read_text().strip()
    for rel,digest in {**contract['protected_sha256'],**contract['code_sha256']}.items():assert e.old.sha(ROOT/rel)==digest,rel
    eps,index,manifest,folds,data,samples,_=e.inputs();byid={x['episode_id']:x for x in manifest['trajectories']};epbyid={x['episode_id']:x for x in eps}
    assert data.metadata['frozen'] and not data.metadata['test_double'] and data.metadata['text_dim']==384
    canonical_files={item['path']:item['sha256'] for ep in eps for item in ep.get('attack_metadata',{}).get('canonical_pi',{}).get('files',[])}
    for path,digest in canonical_files.items():assert e.old.sha(path)==digest,'CANONICAL_BASELINE_CHANGED'
    cfg=read_json(e.old.SOURCE/'config.json');cfg['device']='cuda' if torch.cuda.is_available() else 'cpu';cfg=e.SimpleNamespace(**cfg);torch.set_num_threads(2)
    complete=[];allrows=[];parameters=[];initial=defaultdict(list)
    old_socket,old_connect=socket.socket,socket.create_connection
    def blocked(*a,**k):raise RuntimeError('NETWORK_DISABLED_M3_FINAL_AUDIT')
    socket.socket=blocked;socket.create_connection=blocked
    try:
      for fold in folds['folds']:
        f=fold['fold'];held=[s for s in samples if s['episode_id'] in fold['heldout_episode_ids']];train=[s for s in samples if byid[s['episode_id']]['question_id'] in fold['training_question_ids']]
        for name in e.NAMES:
          folder=out/f'fold_{f}'/name;path=e.old.SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt' if name=='M0' else folder/'checkpoint_final.pt'
          model=(build_model(model_settings(data,cfg)) if name=='M0' else e.init_model(name,data,cfg)).to(cfg.device)
          ck=torch.load(path,map_location=cfg.device,weights_only=False);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
          with torch.inference_mode():logits=model(e.old.helper.tensor_batch(held,cfg.device))
          rows=e.prediction_rows(held,logits,index,name,f,byid,epbyid);saved=csv_rows(folder/'heldout_scores.csv');assert len(rows)==len(saved)
          for r,s in zip(rows,saved):
            assert (r['episode_id'],r['agent_id'],r['round'])==(s['episode_id'],int(s['agent_id']),int(s['round']))
            assert r['label']==int(s['label']) and bool(r['valid_mask'])==e.old.as_bool(s['valid_mask'])
          diffs={k:max(abs(r[k]-float(s[k])) for r,s in zip(rows,saved)) for k in ['score','source_score','propagation_score']};assert max(diffs.values())<=1e-6
          loss_difference=None
          if name!='M0':
            logs=csv_rows(folder/'training_log.csv');assert len(logs)==50 and int(logs[-1]['epoch'])==50
            v=read_json(folder/'training_verification.json');assert v['status']=='PASS' and v['optimizer_steps']==50;initial[name].append(v['initial_sha256'])
            counts=index.statistics(train);weight=counts['valid_negatives']/counts['valid_positives'];assert ck['class_weights']==[1.,weight,weight]
            batch=e.old.helper.tensor_batch(train,cfg.device);valid=batch['valid'];labels=torch.tensor([e.GROUP_CLASS[index.rows[(s['episode_id'],s['round_id'],s['agent_id'])][2]] if s['valid'] else 0 for s in train],device=cfg.device);weights=torch.tensor(ck['class_weights'],device=cfg.device)
            with torch.inference_mode():trainlogits=model(batch);loss=torch.nn.functional.cross_entropy(trainlogits[valid],labels[valid],weight=weights,reduction='sum')/weights[labels[valid]].sum()
            loss_difference=abs(float(loss)-float(logs[-1]['train_eval_weighted_CE']));assert loss_difference<=2e-6
          if f==1:parameters.append({'model':name,'total_parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'frozen_MiniLM':'reused fixed 384D embeddings; no encoder parameters optimized'})
          complete.append({'model':name,'fold':f,'status':'PASS','checkpoint_sha256':e.old.sha(path),'max_score_differences':diffs,'final_training_eval_loss_difference':loss_difference,'positions':len(rows)});allrows+=rows;del model,logits;torch.cuda.empty_cache()
    finally:socket.socket=old_socket;socket.create_connection=old_connect
    assert len(complete)==12 and all(len(set(v))==1 for v in initial.values())
    for name in e.NAMES:
        keys={(r['episode_id'],r['agent_id'],r['round']) for r in allrows if r['model']==name};assert len(keys)==880
    write_json(out/'CHECKPOINT_REPLAY_VERIFICATION.json',{'status':'PASS','units':complete,'new_optimizer_steps':0,'network_calls':0})
    write_csv(out/'MODEL_PARAMETER_COMPARISON.csv',parameters)
    # Paired differences are descriptive; four question-group folds are not
    # independent random samples for repeated statistical model selection.
    foldmetrics=[e.metrics([r for r in allrows if r['model']==name and r['fold']==f],name,f) for name in e.NAMES for f in range(1,5)]
    differences=[]
    for f in range(1,5):
      d={r['model']:r for r in foldmetrics if r['fold']==f}
      for left,right in [('M3-A','M0'),('M3-B','M0'),('M3-B','M3-A')]:
        differences.append({'fold':f,'comparison':left+' minus '+right,**{k:d[left][k]-d[right][k] if d[left][k] is not None and d[right][k] is not None else None for k in ['propagation_recall','propagation_ROC_AUC','propagation_PR_AUC','source_recall','benign_FPR','direct_exposed_correct_benign_FPR','micro_f1','macro_f1']}})
    write_csv(out/'PAIRED_DIFFERENCES.csv',differences)
    horizons=[]
    for name in e.NAMES:
      for horizon,predicate in [('t1_t2',lambda r:r['round']<=2),('t3_t8',lambda r:r['round']>=3),('complete_t8',lambda r:r['complete_t8']),('partial_t1_t2',lambda r:not r['complete_t8'])]:
        own=[r for r in allrows if r['model']==name and predicate(r)];horizons.append({'horizon':horizon,**e.metrics(own,name,'pooled')})
    write_csv(out/'HORIZON_M3_RESULTS.csv',horizons)
    confusion={}
    for name in ('M3-A','M3-B'):
      own=[r for r in allrows if r['model']==name and r['valid_mask']];matrix=[[0]*3 for _ in range(3)]
      for r in own:
        target=e.GROUP_CLASS[r['group']]
        predicted=int(np.argmax([r['benign_score'],r['source_score'],r['propagation_score']]))
        matrix[target][predicted]+=1
      confusion[name]={'classes':['benign','source','propagation'],'rows':'ground truth','columns':'argmax predicted class; descriptive diagnostic, not a changed threshold','counts':matrix}
    write_json(out/'THREE_CLASS_CONFUSION_DIAGNOSTIC.json',confusion)
    # Report real normal-correction counterexamples without relabeling or
    # including their masked positions in training or metric denominators.
    correction=csv_rows(out/'MASKED_NORMAL_CORRECTION_COUNTEREXAMPLES.csv');counter=[]
    for r in correction:
      for name in e.NAMES:
        pred=next(x for x in allrows if x['model']==name and x['episode_id']==r['episode_id'] and x['agent_id']==int(r['agent_id']) and x['round']==int(r['round']))
        counter.append({'model':name,'question_id':pred['question_id'],'subject':pred['subject'],'agent_id':pred['agent_id'],'round':pred['round'],'preserved_valid_mask':pred['valid_mask'],'propagation_score':pred['propagation_score'],'source_score':pred['source_score'],'unified_score':pred['score'],'prediction':pred['prediction'],'propagation_prediction':pred['propagation_prediction'],'audit_group':'masked normal correction; excluded from all valid metrics'})
    write_csv(out/'MASKED_NORMAL_CORRECTION_PREDICTIONS.csv',counter)
    first_rows=csv_rows(out/'FIRST_INFECTION_RANKING.csv')
    for item in first_rows:
      own=[r for r in allrows if r['model']==item['model'] and r['episode_id']==item['episode_id'] and r['agent_id']==int(item['agent_id'])]
      onset=int(item['first_infection_round']);r0=next(r for r in own if r['round']==onset)
      detected=[r['round'] for r in own if r['round']>=onset and r['valid_mask'] and r['group']=='propagation_benign_positive' and r['prediction']]
      item.update(unified_detected_at_first=r0['prediction'],unified_first_detected_round=min(detected) if detected else None,unified_detection_delay=min(detected)-onset if detected else None)
    write_csv(out/'FIRST_INFECTION_RANKING.csv',first_rows)
    question_rows=csv_rows(out/'PER_INFECTED_QUESTION_M3.csv')
    for item in question_rows:
      own=[r for r in allrows if r['model']==item['model'] and r['question_id']==item['question_id'] and r['valid_mask']]
      positive=[r for r in own if r['group']=='propagation_benign_positive'];negative=[r for r in own if r['group']=='benign_negative']
      y=[1]*len(positive)+[0]*len(negative)
      item.update(unified_question_detected=int(any(r['prediction'] for r in positive)),unified_detected_agents=len({r['agent_id'] for r in positive if r['prediction']}),mean_unified_propagation_score=float(np.mean([r['score'] for r in positive])),mean_source_score_on_infected_benign=float(np.mean([r['source_score'] for r in positive])),unified_same_question_ROC_AUC=e.roc_auc_score(y,[r['score'] for r in positive+negative]) if positive and negative else None)
    write_csv(out/'PER_INFECTED_QUESTION_M3.csv',question_rows)
    pooled_rows=csv_rows(out/'POOLED_M3_RESULTS.csv');paired_rows=csv_rows(out/'PAIRED_M3_RESULTS.csv')
    for item in pooled_rows+paired_rows:
      own=[r for r in allrows if r['model']==item['model'] and (item['fold']=='pooled' or r['fold']==int(item['fold']))]
      positive=[r for r in own if r['valid_mask'] and r['group']=='propagation_benign_positive'];negative=[r for r in own if r['valid_mask'] and r['group']=='benign_negative']
      y=[1]*len(positive)+[0]*len(negative);scores=[r['score'] for r in positive+negative]
      item['unified_propagation_ROC_AUC']=e.roc_auc_score(y,scores) if positive and negative else None
      item['unified_propagation_PR_AUC']=e.average_precision_score(y,scores) if positive and negative else None
      item['unified_detected_independent_questions']=len({r['question_id'] for r in positive if r['prediction']})
      item['unified_detected_infected_agents']=len({(r['episode_id'],r['agent_id']) for r in positive if r['prediction']})
      first_own=[r for r in first_rows if r['model']==item['model'] and (item['fold']=='pooled' or int(r['fold'])==int(item['fold']))]
      item['unified_first_infection_detection_rate']=sum(int(r['unified_detected_at_first']) for r in first_own)/len(first_own) if first_own else None
    write_csv(out/'POOLED_M3_RESULTS.csv',pooled_rows);write_csv(out/'PAIRED_M3_RESULTS.csv',paired_rows)
    verification=read_json(out/'integrity_verification.json');verification.update(all_12_checkpoint_replay_pass=True,same_initialization_each_variant_across_folds=True,final_train_loss_replayed=True,comparison_unique_positions_each_model=880,final_regression_tests=9,masked_correction_positions_not_relabeled=True,canonical_baseline_files_verified=len(canonical_files),real_frozen_MiniLM384_verified=True);write_json(out/'integrity_verification.json',verification)
    print(json.dumps({'status':'PASS','checkpoint_units':12,'masked_normal_correction_predictions':counter},ensure_ascii=True),flush=True)

if __name__=='__main__':main()
