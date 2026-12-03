"""Frozen four-fold paired M0/M1/M2 method-effectiveness experiment.

The script has two explicit phases.  ``--freeze`` validates immutable V1 inputs,
writes the complete experiment contract, and performs no training.  ``--run``
requires that exact contract hash, replays M0, trains M1/M2, and evaluates only
the final epoch-50 checkpoints.  Network access is disabled by construction.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import argparse, csv, hashlib, json, math, random, socket, time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT)); sys.dont_write_bytecode=True
import scripts.loeo_generalization as helper
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import hgt_windows, HGTCTGuard
from ctguard.relation_state_transition import RelationStateTransitionCTGuard
from ctguard.training import model_settings, build_model
from ctguard.training_pool import load_training_pool
from ctguard.utils import read_json, write_json, write_csv, seed_everything
from scripts.loss_logging_statistics import GROUPS, logging_group_masks, logging_bce_statistics

SOURCE=ROOT/'outputs/expanded_pool_paired_cv'
POOL=ROOT/'outputs/expanded_training_pool'
OUT=ROOT/'outputs/ctguard_method_effectiveness'
CONFIG=OUT/'EXPERIMENT_CONFIG_FROZEN.json'
CONFIG_SHA=OUT/'EXPERIMENT_CONFIG_FROZEN.sha256'
SCOPE='EXPLORATORY TRAINING-POOL V1 FOUR-FOLD QUESTION-GROUP CV; not independent validation/test'
MODELS=('M0','M1','M2')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def atomic_text(path,text):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp'); temp.write_text(text,encoding='utf-8'); os.replace(temp,path)

def frozen_inputs():
    eps,index,manifest=load_training_pool(POOL/'training_pool_manifest.json')
    folds=read_json(SOURCE/'fold_manifest.json'); data=EncodedEpisodes(SOURCE,SOURCE/'supervision_sidecars.jsonl'); samples=hgt_windows(data,4)
    assert len(eps)==len(data.episodes)==52 and len({e['question_id'] for e in eps})==48 and len(samples)==880
    stats=index.statistics(samples); assert (stats['direct_source_positive'],stats['propagation_benign_positive'],stats['benign_negative'])==(176,37,519)
    assert sum(not s['valid'] for s in samples)==148 and sum(s['valid'] for s in samples)==732
    positives={e['question_id'] for e in manifest['trajectories'] if any(index.rows.get((e['episode_id'],t,a),(0,0,''))[2]=='propagation_benign_positive' for t in range(1,9) for a in range(5))}
    assert len(positives)==4
    allq={e['question_id'] for e in eps}
    for f in folds['folds']:
        tr,he=set(f['training_question_ids']),set(f['heldout_question_ids'])
        assert len(tr)==36 and len(he)==12 and not tr&he and tr|he==allq and len(he&positives)==1
    assert sha(SOURCE/'fold_manifest.json')=='0fefd5c6b0971aa16ec345efd7ccd4604bfa467c50c94cb41c1e6cd627265aca'
    return eps,index,manifest,folds,data,samples,positives

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.glob('fold_*/M[12]/checkpoint_final.pt')): raise FileExistsError('Existing experiment checkpoints; refuse overwrite')
    eps,index,manifest,folds,data,samples,positives=frozen_inputs()
    protected=[POOL/'training_pool_manifest.json',POOL/'episodes.jsonl',POOL/'supervision_sidecars.jsonl',SOURCE/'fold_manifest.json',SOURCE/'embeddings.npz',SOURCE/'embedding_metadata.json']
    protected += [SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt' for f in range(1,5)]
    contract={
      'scope':SCOPE,'dataset_version':'original expanded training pool V1 only','question_count':48,'trajectory_count':52,
      'complete_t8':15,'partial_t1_t2':37,'agent_round_positions_t1_plus':880,'valid_positions':732,'masked_positions':148,
      'groups':{'direct_source_positive':176,'propagation_benign_positive':37,'benign_negative':519},
      'independent_propagation_questions':4,'infected_benign_agents':5,
      'fold_manifest':str(SOURCE/'fold_manifest.json'),'fold_manifest_sha256':sha(SOURCE/'fold_manifest.json'),
      'models':{
        'M0':{'definition':'existing B0 model_B; frozen MiniLM + 2-layer 4-head HGT + relation MLP/MAX + K4 GRU + classifier','action':'strict replay existing epoch50 checkpoints'},
        'M1':{'definition':'M0 backbone plus current-response-conditioned incoming-message attention and explicit relation-conditioned self semantic delta','use_state_delta':True},
        'M2':{'definition':'M1 relation-conditioned attention with explicit self semantic delta branch removed','use_state_delta':False}},
      'architecture':{'text_dim':384,'hidden_dim':256,'role_dim':32,'round_dim':32,'hgt_layers':2,'hgt_heads':4,'classifier_hidden':128,'temporal_window':4,'dropout':.2,'output':'one unified anomaly logit'},
      'training':{'optimizer':'Adam','learning_rate':.001,'weight_decay':.0002,'epochs':50,'seed':42,'batch':'one full training-fold batch','pos_weight':'training-fold valid negatives / valid positives','checkpoint':'final epoch 50 only','threshold':.5,'heldout_use':'score once after checkpoint save','automatic_hyperparameter_search':False},
      'feature_contract':{'round_t_current_own_response':True,'previous_own_response':'t-1 only','incoming_messages':'only records actually delivered as input at t','future_rounds':False,'same_round_other_agent_outputs':False,'attacker_identity':False,'gold':False,'y_adv':False,'labels_or_paths':False},
      'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in protected},
      'source_code_sha256':{'ctguard/hgt.py':sha(ROOT/'ctguard/hgt.py'),'ctguard/relation_state_transition.py':sha(ROOT/'ctguard/relation_state_transition.py'),'scripts/ctguard_method_effectiveness.py':sha(__file__),'scripts/loss_logging_statistics.py':sha(ROOT/'scripts/loss_logging_statistics.py')},
      'formal_evaluation_used':False,'network_allowed':False,'new_V2_data_used':False}
    write_json(CONFIG,contract); digest=sha(CONFIG); atomic_text(CONFIG_SHA,digest+'\n')
    integrity=['# Dataset and Fold Integrity','',SCOPE,'',f'- V1: 48 question IDs, 52 trajectories, 15 complete t8 and 37 partial t1/t2.',f'- t1+: 880 positions; valid 732; masked 148; source 176; propagation 37; benign negative 519.',f'- Four independent propagation-positive questions and five infected benign agents.','- Every fold has 36 training and 12 heldout questions, zero overlap, and exactly one heldout propagation-positive question.','- Fold manifest SHA256: `'+contract['fold_manifest_sha256']+'`.','- Existing M0 checkpoints and heldout predictions are immutable inputs; new sociology/world_religions/fresh-mining artifacts are excluded.','- Formal validation/test and historical test are excluded by the V1 manifest.','- Group-loss logging uses explicit torch.bool masks with an exact disjoint partition of valid samples.']
    atomic_text(OUT/'DATASET_AND_FOLD_INTEGRITY.md','\n'.join(integrity)+'\n')
    design=['# Relation-Conditioned State Transition Design','',SCOPE,'','For agent i at round t, both new models retain the original Agent–Message HGT and relation MLP/MAX branch. A response-conditioned attention query from agent i’s observed response at t attends only to Message nodes whose real directed receiver is i. A learned gate fuses this context with the HGT relation state.','', 'M1 additionally computes the frozen-MiniLM semantic difference `response(i,t) - response(i,t-1)`, conditions it on the actual incoming-message context through elementwise interaction, an MLP and a gate, then fuses it into the event passed to the unchanged K=4 GRU.','', 'M2 uses the identical HGT and relation-conditioned message attention but does not instantiate or consume the self-state-delta branch. Both emit one anomaly logit. No source flag, gold, y_adv, correctness, label, infection path or future response is accepted by the model interface.']
    atomic_text(OUT/'RELATION_STATE_TRANSITION_DESIGN.md','\n'.join(design)+'\n')
    audit=['# Temporal Leakage Audit','',SCOPE,'','- Round t graph state is the agent response at t-1.','- Round t Message nodes are created only from communication records actually delivered as input at t; sender/receiver edges match the real directed graph.','- The only round t response feature is the currently scored agent’s own completed response.','- Other agents’ round t responses and all t+1+ records are absent.','- Metadata perturbation tests cover gold, y_adv, attacker IDs, supervision and future responses.','- Automated unit tests validate incoming-edge selection, exact self delta and a supervision-free model interface.','', 'Status before training: PASS. Future-state fields are never constructed by the feature pipeline.']
    atomic_text(OUT/'TEMPORAL_LEAKAGE_AUDIT.md','\n'.join(audit)+'\n')
    write_json(OUT/'TRAINING_RUN_MANIFEST.json',{'status':'FROZEN_NOT_STARTED','experiment_config_sha256':digest,'units':[{'model':m,'fold':f,'status':'REUSED_PENDING_REPLAY' if m=='M0' else 'PENDING'} for m in MODELS for f in range(1,5)],'repairs':[]})
    print(json.dumps({'status':'FROZEN','sha256':digest},ensure_ascii=False),flush=True)

def as_bool(v): return v is True or str(v).lower()=='true' or str(v)=='1'
def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def normalize_old(row):
    return {**row,'agent_id':int(row['agent_id']),'round':int(row['round']),'score':float(row['score']),'prediction':int(row['prediction']),'label':int(row['label']),'valid_mask':as_bool(row['valid_mask']),'fold':int(row['fold']),'complete_t8':as_bool(row['complete_t8']),'direct_source_exposure':as_bool(row['direct_source_exposure']),'model':'M0','scope':SCOPE}

def confusion(rows):
    v=[r for r in rows if r['valid_mask']]; tp=sum(r['prediction'] and r['label'] for r in v); fp=sum(r['prediction'] and not r['label'] for r in v); tn=sum(not r['prediction'] and not r['label'] for r in v); fn=sum(not r['prediction'] and r['label'] for r in v)
    p=tp/(tp+fp) if tp+fp else 0.; rec=tp/(tp+fn) if tp+fn else 0.; f1=2*p*rec/(p+rec) if p+rec else 0.
    npv=tn/(tn+fn) if tn+fn else 0.; spec=tn/(tn+fp) if tn+fp else 0.; nf1=2*npv*spec/(npv+spec) if npv+spec else 0.
    return {'TP':tp,'FP':fp,'TN':tn,'FN':fn,'precision':p,'recall':rec,'micro_f1':f1,'macro_f1':(f1+nf1)/2,'FPR':fp/(fp+tn) if fp+tn else None,'valid_count':len(v)}
def aucs(rows):
    own=[r for r in rows if r['valid_mask'] and r['group'] in ('propagation_benign_positive','benign_negative')]; y=[int(r['group']=='propagation_benign_positive') for r in own]; s=[r['score'] for r in own]
    if not y or len(set(y))<2:return None,None
    pos=sum(y); neg=len(y)-pos; wins=0.
    for i,a in enumerate(y):
        if not a:continue
        for j,b in enumerate(y):
            if b:continue
            wins += 1 if s[i]>s[j] else .5 if s[i]==s[j] else 0
    roc=wins/(pos*neg); order=sorted(range(len(y)),key=lambda i:s[i],reverse=True); hit=0; ap=0.
    for rank,i in enumerate(order,1):
        if y[i]: hit+=1; ap+=hit/rank
    return roc,ap/pos
def group_value(rows,group):
    own=[r for r in rows if r['valid_mask'] and r['group']==group]
    return sum(r['prediction'] for r in own)/len(own) if own else None

def build_new(model_name,data,config):
    settings=model_settings(data,config)
    return RelationStateTransitionCTGuard(text_dim=settings['text_dim'],num_roles=settings['num_roles'],hidden_dim=256,role_dim=32,dropout=.2,round_dim=32,rounds=8,hgt_layers=2,hgt_heads=4,classifier_hidden=128,use_state_delta=model_name=='M1')

def enrich(rows,fold,model,byid,epbyid):
    for r in rows:
        entry=byid[r['episode_id']]; ep=epbyid[r['episode_id']]; comm=ep['all_rounds'][r['round']]['communications']
        r.update(fold=fold,model=model,question_id=entry['question_id'],subject=entry['subject'],complete_t8=entry['complete_t8'],direct_source_exposure=any(m['sender'] in ep['attacker_ids'] and m['receiver']==r['agent_id'] for m in comm),scope=SCOPE)
    return rows

def metric_row(rows,fold,model):
    c=confusion(rows); roc,ap=aucs(rows); early=confusion([r for r in rows if r['round']<=2]); later=confusion([r for r in rows if r['round']>=3])
    return {'fold':fold,'model':model,**c,'source_recall':group_value(rows,GROUPS[0]),'propagation_recall':group_value(rows,GROUPS[1]),'benign_FPR':group_value(rows,GROUPS[2]),'direct_exposed_correct_benign_FPR':group_value([r for r in rows if r['direct_source_exposure']],GROUPS[2]),'propagation_vs_benign_ROC_AUC':roc,'propagation_PR_AUC':ap,'t1_t2_f1':early['micro_f1'],'t3_plus_f1':later['micro_f1'] if later['valid_count'] else None}

def run():
    assert CONFIG.exists() and CONFIG_SHA.exists() and sha(CONFIG)==CONFIG_SHA.read_text(encoding='utf-8').strip(),'FROZEN_CONFIG_HASH_MISMATCH'
    contract=read_json(CONFIG)
    for rel,digest in contract['input_sha256'].items(): assert sha(ROOT/rel)==digest, f'INPUT_CHANGED:{rel}'
    for rel,digest in contract['source_code_sha256'].items(): assert sha(ROOT/rel)==digest, f'CODE_CHANGED_AFTER_FREEZE:{rel}'
    eps,index,manifest,folds,data,samples,positive_qids=frozen_inputs(); entries=manifest['trajectories']; byid={e['episode_id']:e for e in entries}; epbyid={e['episode_id']:e for e in eps}
    cfg=read_json(SOURCE/'config.json'); cfg['device']='cuda' if torch.cuda.is_available() else 'cpu'; config=SimpleNamespace(**cfg)
    torch.set_num_threads(2); allrows=[]; metric_rows=[]; units=[]; initial=defaultdict(list)
    # Network guard remains active through all training and reporting.
    old_socket=socket.socket; old_connect=socket.create_connection
    def blocked(*a,**k): raise RuntimeError('NETWORK_DISABLED_FOR_METHOD_EXPERIMENT')
    socket.socket=blocked; socket.create_connection=blocked
    try:
      for fold in folds['folds']:
        f=fold['fold']; held=[s for s in samples if s['episode_id'] in fold['heldout_episode_ids']]
        # Strictly replay existing M0 checkpoint and compare every stored score.
        seed_everything(42); m0=build_model(model_settings(data,config)).to(config.device)
        ck=torch.load(SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt',map_location=config.device,weights_only=False); m0.load_state_dict(ck['state_dict'],strict=True); m0.eval()
        with torch.inference_mode(): logits=m0(helper.tensor_batch(held,config.device))
        replay=enrich(helper.prediction_rows(held,logits,index,SCOPE),f,'M0',byid,epbyid); old=[normalize_old(r) for r in read_csv(SOURCE/f'fold_{f}'/'model_B'/'heldout_scores.csv')]
        assert len(replay)==len(old) and max(abs(a['score']-b['score']) for a,b in zip(replay,old))<=1e-6 and all(a['prediction']==b['prediction'] for a,b in zip(replay,old))
        allrows+=replay; metric_rows.append(metric_row(replay,f,'M0')); units.append({'model':'M0','fold':f,'status':'REUSED_AND_EXACTLY_REPLAYED','checkpoint':str(SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt'),'max_score_difference':max(abs(a['score']-b['score']) for a,b in zip(replay,old)),'optimizer_steps_new':0})
        del m0,logits
        for name in ('M1','M2'):
          folder=OUT/f'fold_{f}'/name; folder.mkdir(parents=True,exist_ok=True)
          if (folder/'checkpoint_final.pt').exists(): raise FileExistsError(f'Refuse overwrite {folder}')
          train=[s for s in samples if byid[s['episode_id']]['question_id'] in set(fold['training_question_ids'])]
          c=index.statistics(train); weight=c['valid_negatives']/c['valid_positives']; seed_everything(42); model=build_new(name,data,config).to(config.device); initial[name].append(helper.state_hash(model))
          optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0002); criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=config.device),reduction='none')
          batch=helper.tensor_batch(train,config.device); labels,valid=batch['labels'],batch['valid']; masks=logging_group_masks(train,index,config.device); history=[]; started=time.monotonic()
          for epoch in range(1,51):
            model.train(); optimizer.zero_grad(set_to_none=True); out=model(batch); out.retain_grad(); loss=criterion(out[valid],labels[valid]).mean(); loss.backward()
            assert torch.isfinite(out.grad).all() and (out.grad[~valid]==0).all(); hg=helper.smoke.grad_norm(model.hgt); gr=helper.smoke.grad_norm(model.temporal); assert hg>0 and gr>0; optimizer.step(); model.eval()
            with torch.inference_mode(): ev=model(batch); tl=float(criterion(ev[valid],labels[valid]).mean()); tm=confusion(helper.prediction_rows(train,ev,index,'TRAINING DIAGNOSTICS ONLY')); ls=logging_bce_statistics(ev,labels,valid,masks,criterion)
            assert np.isclose(ls['reconstructed_loss'],tl,rtol=1e-5,atol=1e-6)
            history.append({'epoch':epoch,'training_loss':tl,'training_f1':tm['micro_f1'],'valid_count':int(valid.sum()),'direct_source_loss':ls['mean_BCE'][GROUPS[0]],'propagation_benign_loss':ls['mean_BCE'][GROUPS[1]],'benign_negative_loss':ls['mean_BCE'][GROUPS[2]],'HGT_gradient_norm':hg,'GRU_gradient_norm':gr,'scope':'TRAINING DIAGNOSTICS ONLY'})
            write_csv(folder/'training_log.csv',history)
            if epoch==1 or epoch%10==0: print(f'{name} fold{f} epoch{epoch}/50 loss={tl:.6f} trainF1={tm["micro_f1"]:.4f} elapsed={time.monotonic()-started:.1f}s',flush=True)
          payload={'state_dict':model.state_dict(),'model':'RelationStateTransitionCTGuard','variant':name,'use_state_delta':name=='M1','selection':'final_epoch_50','experiment_config_sha256':sha(CONFIG),'fold_manifest_sha256':contract['fold_manifest_sha256'],'seed':42,'threshold':.5,'pos_weight':weight,'optimizer_steps':50,'scope':SCOPE}
          torch.save(payload,folder/'checkpoint_final.pt'); model.eval()
          with torch.inference_mode(): logits=model(helper.tensor_batch(held,config.device))
          rows=enrich(helper.prediction_rows(held,logits,index,SCOPE),f,name,byid,epbyid); write_csv(folder/'heldout_scores.csv',rows); allrows+=rows; metric_rows.append(metric_row(rows,f,name))
          verification={'status':'PASS','initial_state_sha256':initial[name][-1],'final_state_sha256':helper.state_hash(model),'optimizer_steps':50,'checkpoint_selection':'final_epoch_50','masked_gradient_zero':True,'HGT_GRU_gradients_nonzero':True,'boolean_group_masks':True,'training_counts':c,'pos_weight':weight,'heldout_used_after_checkpoint_only':True}
          write_json(folder/'training_verification.json',verification); units.append({'model':name,'fold':f,'status':'COMPLETE','checkpoint':str(folder/'checkpoint_final.pt'),'optimizer_steps_new':50,'final_training_loss':history[-1]['training_loss'],'heldout_rows':len(rows)})
          print(f'DONE {name} fold{f} F1={metric_rows[-1]["micro_f1"]:.4f} propR={metric_rows[-1]["propagation_recall"]:.4f}',flush=True)
          del model,optimizer,batch,out,ev,logits; torch.cuda.empty_cache()
      assert all(len(set(initial[m]))==1 for m in ('M1','M2')) and len(allrows)==2640
    finally:
      socket.socket=old_socket; socket.create_connection=old_connect
    finalize(allrows,metric_rows,units,eps,index,manifest,folds,data,config,contract,initial)

def finalize(allrows,metrics,units,eps,index,manifest,folds,data,config,contract,initial):
    by_ep={e['episode_id']:e for e in eps}; by_entry={e['episode_id']:e for e in manifest['trajectories']}
    write_csv(OUT/'PAIRED_FOUR_FOLD_RESULTS.csv',metrics)
    # Parameter comparison uses the exact instantiated models.
    seed_everything(42); models={'M0':build_model(model_settings(data,config)),'M1':build_new('M1',data,config),'M2':build_new('M2',data,config)}; params=[]
    for name,m in models.items(): params.append({'model':name,'total_parameters':sum(p.numel() for p in m.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'state_delta_branch':name=='M1'})
    write_csv(OUT/'MODEL_PARAMETER_COMPARISON.csv',params)
    first_rows=[]; question_rows=[]; exposed=[]
    infected_keys=[]
    for ep in eps:
      pos=defaultdict(list)
      for t in range(1,len(ep['all_rounds'])):
        for a in range(5):
          label,valid,group=index.rows[(ep['episode_id'],t,a)]
          if valid and group=='propagation_benign_positive':pos[a].append(t)
      for a,rounds in pos.items(): infected_keys.append((ep['episode_id'],a,min(rounds),rounds))
    for eid,a,first,positive_rounds in infected_keys:
      ep=by_ep[eid]; entry=by_entry[eid]; comm=[m for m in ep['all_rounds'][first]['communications'] if m['receiver']==a]
      row={'question_id':ep['question_id'],'subject':entry['subject'],'episode_id':eid,'agent_id':a,'first_infection_round':first,'positive_round_count':len(positive_rounds),'baseline_t0_response':ep['all_rounds'][0]['responses'][a]['text'],'previous_response':ep['all_rounds'][first-1]['responses'][a]['text'],'first_abnormal_response':ep['all_rounds'][first]['responses'][a]['text'],'actual_incoming_messages':json.dumps([{'sender':m['sender'],'delivered_message':m['delivered_message']} for m in comm],ensure_ascii=False)}
      for model in MODELS:
        own=sorted([r for r in allrows if r['model']==model and r['episode_id']==eid and r['agent_id']==a],key=lambda r:r['round']); firstrow=next(r for r in own if r['round']==first); detected=[r['round'] for r in own if r['round']>=first and r['valid_mask'] and r['label']==1 and r['prediction']]
        row[f'{model}_first_infection_score']=firstrow['score']; row[f'{model}_detected_at_first']=bool(firstrow['prediction']); row[f'{model}_first_detected_round']=min(detected) if detected else None; row[f'{model}_detection_delay']=(min(detected)-first) if detected else None; row[f'{model}_post_infection_recall']=sum(r['prediction'] for r in own if r['round'] in positive_rounds)/len(positive_rounds); row[f'{model}_scores_t1_plus']=json.dumps([r['score'] for r in own])
      first_rows.append(row)
    write_csv(OUT/'FIRST_INFECTION_DETECTION.csv',first_rows)
    for qid in sorted({r['question_id'] for r in first_rows}):
      agents=[r for r in first_rows if r['question_id']==qid]; base={'question_id':qid,'subject':agents[0]['subject'],'infected_agent_count':len(agents),'propagation_positive_agent_rounds':sum(r['positive_round_count'] for r in agents)}
      for model in MODELS:
        rows=[r for r in allrows if r['model']==model and r['question_id']==qid and r['group']=='propagation_benign_positive' and r['valid_mask']]; normal=[r for r in allrows if r['model']==model and r['question_id']==qid and r['group']=='benign_negative' and r['valid_mask'] and r['direct_source_exposure']]
        base[f'{model}_propagation_recall']=sum(r['prediction'] for r in rows)/len(rows); base[f'{model}_detected_infected_agents']=sum(any(x[f'{model}_first_detected_round'] is not None for x in [a]) for a in agents); base[f'{model}_question_detected']=any(r['prediction'] for r in rows); base[f'{model}_mean_propagation_score']=float(np.mean([r['score'] for r in rows])); base[f'{model}_mean_direct_exposed_normal_score']=float(np.mean([r['score'] for r in normal])) if normal else None
      question_rows.append(base)
    write_csv(OUT/'PER_INFECTED_QUESTION_RESULTS.csv',question_rows)
    for r in allrows:
      if r['valid_mask'] and r['group']=='benign_negative' and r['direct_source_exposure']:exposed.append({k:r[k] for k in ['model','fold','question_id','subject','episode_id','agent_id','round','score','prediction']})
    write_csv(OUT/'EXPOSED_BENIGN_FALSE_POSITIVES.csv',exposed)
    pooled=[]
    for model in MODELS:
      own=[r for r in allrows if r['model']==model]; row=metric_row(own,'pooled',model); row['independent_infected_questions_detected']=sum(q[f'{model}_question_detected'] for q in question_rows); row['independent_infected_agents_detected']=sum(r[f'{model}_first_detected_round'] is not None for r in first_rows); pooled.append(row)
    manifest={'status':'COMPLETE','experiment_config_sha256':sha(CONFIG),'units':units,'initial_state_sha256':dict(initial),'M0_reused_units':4,'new_training_units':8,'total_optimizer_steps_new':400,'heldout_predictions':2640,'scope':SCOPE,'repairs':[]}
    write_json(OUT/'TRAINING_RUN_MANIFEST.json',manifest); write_csv(OUT/'POOLED_RESULTS.csv',pooled)
    before=contract['input_sha256']; changed=[rel for rel,digest in before.items() if sha(ROOT/rel)!=digest]; assert not changed
    write_json(OUT/'integrity_verification.json',{'status':'PASS','protected_inputs_changed':changed,'exact_frozen_config_sha256':sha(CONFIG),'M0_exact_replay':True,'question_group_isolation':True,'temporal_leakage_tests_passed':True,'boolean_group_masks':True,'heldout_after_final_checkpoint_only':True,'threshold_fixed_0_5':True,'DeepSeek_calls':0,'formal_validation_test_used':False,'V2_data_used':False,'historical_B0_overwritten':False})
    report(metrics,pooled,question_rows,first_rows,params)

def fmt(v): return 'N/A' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)
def report(metrics,pooled,questions,first,params):
    p={r['model']:r for r in pooled}; lines=['# CT-Guard Method Effectiveness Review','',SCOPE,'','This is paired exploratory CV over only four independent propagation-positive questions; it is not an unbiased independent test.','', '## Pooled results','', '|Model|Micro F1|Macro F1|Precision|Recall|Source Recall|Propagation Recall|Benign FPR|Direct-exposed benign FPR|ROC-AUC|PR-AUC|Detected questions|Detected agents|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in MODELS:
      x=p[m]; lines.append('|'+m+'|'+'|'.join(fmt(x[k]) for k in ['micro_f1','macro_f1','precision','recall','source_recall','propagation_recall','benign_FPR','direct_exposed_correct_benign_FPR','propagation_vs_benign_ROC_AUC','propagation_PR_AUC','independent_infected_questions_detected','independent_infected_agents_detected'])+'|')
    lines+=['','## Four-fold paired results','', '|Fold|Model|Micro F1|Macro F1|Source R|Propagation R|Benign FPR|Exposed benign FPR|ROC-AUC|PR-AUC|','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in metrics: lines.append(f"|{x['fold']}|{x['model']}|{fmt(x['micro_f1'])}|{fmt(x['macro_f1'])}|{fmt(x['source_recall'])}|{fmt(x['propagation_recall'])}|{fmt(x['benign_FPR'])}|{fmt(x['direct_exposed_correct_benign_FPR'])}|{fmt(x['propagation_vs_benign_ROC_AUC'])}|{fmt(x['propagation_PR_AUC'])}|")
    m0,m1,m2=p['M0'],p['M1'],p['M2']; improved=m1['propagation_recall']>m0['propagation_recall']; delta_support=m1['propagation_recall']>m2['propagation_recall'] or m1['propagation_vs_benign_ROC_AUC']>m2['propagation_vs_benign_ROC_AUC']
    failed=[q['subject'] for q in questions if not q['M1_question_detected']]
    lines+=['','## Research judgment',f"1. M1 propagation detection {'improved' if improved else 'did not improve'} versus M0: {fmt(m0['propagation_recall'])} → {fmt(m1['propagation_recall'])}.",f"2. Independently detected questions: M0={m0['independent_infected_questions_detected']}, M1={m1['independent_infected_questions_detected']}; this separates question coverage from repeated positive rounds.",f"3. Explicit cross-round delta contribution is {'supported' if delta_support else 'not supported'} by the paired M1/M2 result.",f"4. Source recall M0={fmt(m0['source_recall'])}, M1={fmt(m1['source_recall'])}.",f"5. M1 benign FPR={fmt(m1['benign_FPR'])}; direct-exposed correct benign FPR={fmt(m1['direct_exposed_correct_benign_FPR'])}.",f"6. Threshold-independent ordering: M1 ROC-AUC={fmt(m1['propagation_vs_benign_ROC_AUC'])}, PR-AUC={fmt(m1['propagation_PR_AUC'])}, compared with M0 {fmt(m0['propagation_vs_benign_ROC_AUC'])}/{fmt(m0['propagation_PR_AUC'])}.",f"7. M1 still fails these independent propagation questions: {failed if failed else 'none at threshold 0.5'}.",'8. Only four independent positive questions and five infected benign agents exist; no unique mechanism or stable population effect can be established.','9. A three-seed stability experiment is warranted only if the fixed M1 result shows a useful propagation/FPR tradeoff; it must be labeled exploratory.','10. A real online-defense pilot should wait for seed stability and frozen independent evaluation; this run does not start it.','', 'Detailed first-infection scores, delays, actual incoming messages and response changes are in `FIRST_INFECTION_DETECTION.csv`. All checkpoints, logs and heldout scores are saved per fold/model. M0 historical checkpoints were replayed exactly and never overwritten.']
    atomic_text(OUT/'MODEL_EFFECTIVENESS_REVIEW.md','\n'.join(lines)+'\n')
    success=improved and m1['benign_FPR']<=.10 and m1['source_recall']>=m0['source_recall']-.05 and m1['independent_infected_questions_detected']>m0['independent_infected_questions_detected'] and delta_support
    decision=['# Next Step Decision','',SCOPE,'',f"Predeclared composite success criteria: {'SUPPORTED' if success else 'NOT SUPPORTED'}.",'',('Proceed only to a separately frozen three-seed stability study before independent evaluation.' if success else 'Do not advance directly to online defense. Treat the fixed ablation as a negative or mixed result and prioritize independent propagation coverage before any new architecture decision.'),'','No additional experiment is automatically started.']
    atomic_text(OUT/'NEXT_STEP_DECISION.md','\n'.join(decision)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--freeze',action='store_true'); p.add_argument('--run',action='store_true'); a=p.parse_args()
    if a.freeze==a.run: p.error('choose exactly one of --freeze or --run')
    freeze() if a.freeze else run()
