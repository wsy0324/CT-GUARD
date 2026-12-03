"""Offline replay audit for all 12 paired method-effectiveness units."""
import csv,json,sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import scripts.ctguard_method_effectiveness as exp
from ctguard.training import model_settings,build_model
from ctguard.utils import read_json,write_json,write_csv,seed_everything

def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def number(v):
    if v in ('','N/A',None):return None
    return float(v)

def main():
    assert exp.sha(exp.CONFIG)==exp.CONFIG_SHA.read_text(encoding='utf-8').strip()
    contract=read_json(exp.CONFIG)
    for rel,digest in contract['input_sha256'].items():assert exp.sha(exp.ROOT/rel)==digest
    eps,index,manifest,folds,data,samples,_=exp.frozen_inputs();byid={e['episode_id']:e for e in manifest['trajectories']};epbyid={e['episode_id']:e for e in eps}
    cfg=read_json(exp.SOURCE/'config.json');cfg['device']='cuda' if torch.cuda.is_available() else 'cpu';config=exp.SimpleNamespace(**cfg);torch.set_num_threads(2)
    stored=rows(exp.OUT/'PAIRED_FOUR_FOLD_RESULTS.csv');verified=[];allkeys=defaultdict(set)
    for fold in folds['folds']:
      f=fold['fold'];held=[s for s in samples if s['episode_id'] in fold['heldout_episode_ids']]
      for name in exp.MODELS:
        if name=='M0':
          seed_everything(42);model=build_model(model_settings(data,config)).to(config.device);checkpoint=exp.SOURCE/f'fold_{f}'/'model_B'/'checkpoint_final.pt';saved=exp.torch.load(checkpoint,map_location=config.device,weights_only=False);model.load_state_dict(saved['state_dict'],strict=True);saved_rows=[exp.normalize_old(r) for r in exp.read_csv(exp.SOURCE/f'fold_{f}'/'model_B'/'heldout_scores.csv')]
        else:
          checkpoint=exp.OUT/f'fold_{f}'/name/'checkpoint_final.pt';saved=exp.torch.load(checkpoint,map_location=config.device,weights_only=False);assert saved['selection']=='final_epoch_50' and saved['optimizer_steps']==50 and saved['experiment_config_sha256']==exp.sha(exp.CONFIG);model=exp.build_new(name,data,config).to(config.device);model.load_state_dict(saved['state_dict'],strict=True);saved_rows=[{**exp.normalize_old(r),'model':name} for r in exp.read_csv(exp.OUT/f'fold_{f}'/name/'heldout_scores.csv')];log=rows(exp.OUT/f'fold_{f}'/name/'training_log.csv');assert len(log)==50 and int(log[-1]['epoch'])==50;ver=read_json(exp.OUT/f'fold_{f}'/name/'training_verification.json');assert ver['status']=='PASS' and ver['optimizer_steps']==50 and ver['boolean_group_masks']
        model.eval()
        with torch.inference_mode():logits=model(exp.helper.tensor_batch(held,config.device))
        replay=exp.enrich(exp.helper.prediction_rows(held,logits,index,exp.SCOPE),f,name,byid,epbyid);assert len(replay)==len(saved_rows);delta=max(abs(a['score']-b['score']) for a,b in zip(replay,saved_rows));assert delta<=1e-6 and all(a['prediction']==b['prediction'] for a,b in zip(replay,saved_rows));metric=exp.metric_row(replay,f,name);expected=next(x for x in stored if int(x['fold'])==f and x['model']==name)
        for key in ['TP','FP','TN','FN','micro_f1','macro_f1','source_recall','propagation_recall','benign_FPR','direct_exposed_correct_benign_FPR','propagation_vs_benign_ROC_AUC','propagation_PR_AUC']:
          a=metric[key];b=number(expected[key]);assert (a is None and b is None) or abs(float(a)-float(b))<=1e-10,(f,name,key,a,b)
        for r in replay:allkeys[name].add((r['episode_id'],r['agent_id'],r['round']))
        verified.append({'fold':f,'model':name,'checkpoint':str(checkpoint),'score_max_abs_difference':delta,'prediction_changes':0,'rows':len(replay)})
        del model,logits
    assert all(len(allkeys[m])==880 for m in exp.MODELS)
    pooled=rows(exp.OUT/'POOLED_RESULTS.csv')
    for row in pooled:
      vals=[float(x['micro_f1']) for x in stored if x['model']==row['model']]
      row['four_fold_mean_F1']=sum(vals)/4
      row['class_macro_F1']=row.pop('macro_f1')
    write_csv(exp.OUT/'POOLED_RESULTS.csv',pooled)
    integrity=read_json(exp.OUT/'integrity_verification.json');integrity.update(all_12_checkpoint_predictions_replayed=True,checkpoint_replay_tolerance=1e-6,checkpoint_replay_units=verified,each_model_unique_heldout_positions=880,uncertainty_unit='independent question_id; only 4 propagation-positive questions',four_fold_mean_F1_added=True);write_json(exp.OUT/'integrity_verification.json',integrity)
    write_json(exp.OUT/'CHECKPOINT_REPLAY_AUDIT.json',{'status':'PASS','units':verified,'total_units':12,'unique_positions_per_model':880,'metric_recomputation':'exact','network_calls':0,'optimizer_steps':0})
    print(json.dumps({'status':'PASS','four_fold_mean_F1':{r['model']:r['four_fold_mean_F1'] for r in pooled}},ensure_ascii=False))

if __name__=='__main__':main()
