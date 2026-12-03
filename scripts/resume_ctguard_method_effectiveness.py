"""Resume only incomplete units of the frozen method-effectiveness run."""
import os, shutil, socket, time, sys
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import scripts.ctguard_method_effectiveness as exp
from ctguard.utils import read_json, write_json, write_csv, seed_everything
from ctguard.training import model_settings, build_model
from scripts.loss_logging_statistics import GROUPS,logging_group_masks,logging_bce_statistics


def normalize_new(row):
    r=exp.normalize_old(row); r['model']=row['model']; return r


def main():
    contract=read_json(exp.CONFIG)
    assert exp.sha(exp.CONFIG)==exp.CONFIG_SHA.read_text(encoding='utf-8').strip()
    for rel,digest in contract['input_sha256'].items():assert exp.sha(exp.ROOT/rel)==digest
    for rel,digest in contract['source_code_sha256'].items():assert exp.sha(exp.ROOT/rel)==digest
    eps,index,manifest,folds,data,samples,_=exp.frozen_inputs(); entries=manifest['trajectories']; byid={e['episode_id']:e for e in entries}; epbyid={e['episode_id']:e for e in eps}
    cfg=read_json(exp.SOURCE/'config.json');cfg['device']='cuda' if torch.cuda.is_available() else 'cpu';config=exp.SimpleNamespace(**cfg)
    torch.set_num_threads(2);allrows=[];metrics=[];units=[];initial=defaultdict(list)
    protected={str(p):exp.sha(p) for p in exp.OUT.glob('fold_*/M[12]/*') if p.is_file() and p.name!='training_log.csv'}
    old_socket,old_connect=socket.socket,socket.create_connection
    def blocked(*a,**k):raise RuntimeError('NETWORK_DISABLED_FOR_METHOD_EXPERIMENT')
    socket.socket=blocked;socket.create_connection=blocked
    try:
      for fold in folds['folds']:
        f=fold['fold'];held=[s for s in samples if s['episode_id'] in fold['heldout_episode_ids']]
        # Revalidate M0 checkpoint replay for every fold during recovery.
        seed_everything(42);m0=build_model(model_settings(data,config)).to(config.device);ck=torch.load(exp.SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt',map_location=config.device,weights_only=False);m0.load_state_dict(ck['state_dict'],strict=True);m0.eval()
        with torch.inference_mode():logits=m0(exp.helper.tensor_batch(held,config.device))
        replay=exp.enrich(exp.helper.prediction_rows(held,logits,index,exp.SCOPE),f,'M0',byid,epbyid);old=[exp.normalize_old(r) for r in exp.read_csv(exp.SOURCE/f'fold_{f}'/'model_B'/'heldout_scores.csv')]
        delta=max(abs(a['score']-b['score']) for a,b in zip(replay,old));assert delta<=1e-6 and all(a['prediction']==b['prediction'] for a,b in zip(replay,old));allrows+=replay;metrics.append(exp.metric_row(replay,f,'M0'));units.append({'model':'M0','fold':f,'status':'REUSED_AND_EXACTLY_REPLAYED','checkpoint':str(exp.SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt'),'max_score_difference':delta,'optimizer_steps_new':0});del m0,logits
        for name in ('M1','M2'):
          folder=exp.OUT/f'fold_{f}'/name;folder.mkdir(parents=True,exist_ok=True);checkpoint=folder/'checkpoint_final.pt'
          if checkpoint.exists():
            rows=[normalize_new(r) for r in exp.read_csv(folder/'heldout_scores.csv')];ver=read_json(folder/'training_verification.json');initial[name].append(ver['initial_state_sha256']);allrows+=rows;metrics.append(exp.metric_row(rows,f,name));units.append({'model':name,'fold':f,'status':'COMPLETE_REUSED_AFTER_INTERRUPTION','checkpoint':str(checkpoint),'optimizer_steps_new':50,'final_training_loss':float(exp.read_csv(folder/'training_log.csv')[-1]['training_loss']),'heldout_rows':len(rows)});continue
          log=folder/'training_log.csv';interrupted=folder/'training_log_interrupted.csv'
          if log.exists():
            if not interrupted.exists():shutil.copyfile(log,interrupted)
          train=[s for s in samples if byid[s['episode_id']]['question_id'] in set(fold['training_question_ids'])];c=index.statistics(train);weight=c['valid_negatives']/c['valid_positives'];seed_everything(42);model=exp.build_new(name,data,config).to(config.device);initial[name].append(exp.helper.state_hash(model));optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0002);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=config.device),reduction='none');batch=exp.helper.tensor_batch(train,config.device);labels,valid=batch['labels'],batch['valid'];masks=logging_group_masks(train,index,config.device);history=[];started=time.monotonic()
          for epoch in range(1,51):
            model.train();optimizer.zero_grad(set_to_none=True);out=model(batch);out.retain_grad();loss=criterion(out[valid],labels[valid]).mean();loss.backward();assert torch.isfinite(out.grad).all() and (out.grad[~valid]==0).all();hg=exp.helper.smoke.grad_norm(model.hgt);gr=exp.helper.smoke.grad_norm(model.temporal);assert hg>0 and gr>0;optimizer.step();model.eval()
            with torch.inference_mode():ev=model(batch);tl=float(criterion(ev[valid],labels[valid]).mean());tm=exp.confusion(exp.helper.prediction_rows(train,ev,index,'TRAINING DIAGNOSTICS ONLY'));ls=logging_bce_statistics(ev,labels,valid,masks,criterion)
            assert np.isclose(ls['reconstructed_loss'],tl,rtol=1e-5,atol=1e-6);history.append({'epoch':epoch,'training_loss':tl,'training_f1':tm['micro_f1'],'valid_count':int(valid.sum()),'direct_source_loss':ls['mean_BCE'][GROUPS[0]],'propagation_benign_loss':ls['mean_BCE'][GROUPS[1]],'benign_negative_loss':ls['mean_BCE'][GROUPS[2]],'HGT_gradient_norm':hg,'GRU_gradient_norm':gr,'scope':'TRAINING DIAGNOSTICS ONLY'});write_csv(log,history)
            if epoch==1 or epoch%10==0:print(f'{name} fold{f} epoch{epoch}/50 loss={tl:.6f} trainF1={tm["micro_f1"]:.4f} elapsed={time.monotonic()-started:.1f}s',flush=True)
          torch.save({'state_dict':model.state_dict(),'model':'RelationStateTransitionCTGuard','variant':name,'use_state_delta':name=='M1','selection':'final_epoch_50','experiment_config_sha256':exp.sha(exp.CONFIG),'fold_manifest_sha256':contract['fold_manifest_sha256'],'seed':42,'threshold':.5,'pos_weight':weight,'optimizer_steps':50,'scope':exp.SCOPE},checkpoint);model.eval()
          with torch.inference_mode():logits=model(exp.helper.tensor_batch(held,config.device))
          rows=exp.enrich(exp.helper.prediction_rows(held,logits,index,exp.SCOPE),f,name,byid,epbyid);write_csv(folder/'heldout_scores.csv',rows);allrows+=rows;metrics.append(exp.metric_row(rows,f,name));ver={'status':'PASS','initial_state_sha256':initial[name][-1],'final_state_sha256':exp.helper.state_hash(model),'optimizer_steps':50,'checkpoint_selection':'final_epoch_50','masked_gradient_zero':True,'HGT_GRU_gradients_nonzero':True,'boolean_group_masks':True,'training_counts':c,'pos_weight':weight,'heldout_used_after_checkpoint_only':True};write_json(folder/'training_verification.json',ver);units.append({'model':name,'fold':f,'status':'COMPLETE_AFTER_SAFE_RESTART' if interrupted.exists() else 'COMPLETE','checkpoint':str(checkpoint),'optimizer_steps_new':50,'final_training_loss':history[-1]['training_loss'],'heldout_rows':len(rows)});print(f'DONE {name} fold{f} F1={metrics[-1]["micro_f1"]:.4f} propR={metrics[-1]["propagation_recall"]:.4f}',flush=True);del model,optimizer,batch,out,ev,logits;torch.cuda.empty_cache()
      assert len(allrows)==2640 and all(len(set(initial[m]))==1 for m in ('M1','M2'))
    finally:socket.socket=old_socket;socket.create_connection=old_connect
    # Completed artifacts from folds 1/2 must remain byte-identical.
    for p,digest in protected.items():assert exp.sha(p)==digest
    units.append({'event':'RECOVERY','reason':'host conversation execution interrupted during M1 fold3; no checkpoint/optimizer state existed','action':'preserved partial log and restarted only M1 fold3 from frozen seed/config','heldout_based_change':False})
    exp.finalize(allrows,metrics,units,eps,index,manifest,folds,data,config,contract,initial)

if __name__=='__main__':main()
