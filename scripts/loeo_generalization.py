"""Four whole-question folds; held-out labels are used only after final training."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import importlib.util
import hashlib
import json
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('loeo_readonly_smoke_helpers',ROOT/'scripts/supervised_training_smoke.py')
smoke=importlib.util.module_from_spec(spec); spec.loader.exec_module(smoke)
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import hgt_windows,collate_hgt,HGTCTGuard
from ctguard.training import model_settings,build_model
from ctguard.supervision_loader import assert_training_supervision
from ctguard.utils import read_json,write_json,write_csv,seed_everything
from scripts.loss_logging_statistics import logging_group_masks,logging_bce_statistics

INPUT=ROOT/'outputs/supervised_training_smoke'
OUT=ROOT/'outputs/loeo_generalization'
SCOPE='LOEO SMALL-SAMPLE DIAGNOSTIC ONLY — not independent validation/test'


def fold_plan(episodes):
    assert len(episodes)==4 and len({e['question_id'] for e in episodes})==4 and len({e['episode_id'] for e in episodes})==4
    return [{'fold':i+1,'heldout_question_id':ep['question_id'],'heldout_episode_id':ep['episode_id'],
        'heldout_subject':ep['mining']['subject'],
        'training_question_ids':[e['question_id'] for e in episodes if e['episode_id']!=ep['episode_id']],
        'training_episode_ids':[e['episode_id'] for e in episodes if e['episode_id']!=ep['episode_id']]}
        for i,ep in enumerate(episodes)]


def split_samples(samples,fold):
    train=[s for s in samples if s['episode_id'] in fold['training_episode_ids']]
    held=[s for s in samples if s['episode_id']==fold['heldout_episode_id']]
    assert len(train)==120 and len(held)==40
    assert not {s['episode_id'] for s in train}&{s['episode_id'] for s in held}
    assert {s['episode_id'] for s in held}=={fold['heldout_episode_id']}
    assert all({s['round_id'] for s in train if s['episode_id']==eid and s['agent_id']==a}==set(range(1,9))
        for eid in fold['training_episode_ids'] for a in range(5))
    assert all({s['round_id'] for s in held if s['agent_id']==a}==set(range(1,9)) for a in range(5))
    return train,held


def summarize(rows):
    valid=[r for r in rows if r['valid_mask']]
    tp=sum(r['prediction']==1 and r['label']==1 for r in valid)
    fp=sum(r['prediction']==1 and r['label']==0 for r in valid)
    tn=sum(r['prediction']==0 and r['label']==0 for r in valid)
    fn=sum(r['prediction']==0 and r['label']==1 for r in valid)
    p=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
    return {'TP':tp,'FP':fp,'TN':tn,'FN':fn,'precision':p,'recall':recall,
        'f1':2*p*recall/(p+recall) if p+recall else 0.,'FPR':fp/(fp+tn) if fp+tn else 0.,
        'valid_samples':len(valid),'threshold':.5,'scope':SCOPE}


def grouping(rows):
    result={}
    for group in ['direct_source_positive','propagation_benign_positive','benign_negative']:
        own=[r for r in rows if r['valid_mask'] and r['group']==group]
        abnormal=sum(r['prediction'] for r in own)
        result[group]={'count':len(own),'predicted_abnormal':abnormal,'predicted_normal':len(own)-abnormal,
            'recall' if group!='benign_negative' else 'FPR':abnormal/len(own) if own else None,'scope':SCOPE}
    return result


def prediction_rows(samples,logits,index,scope):
    scores=logits.sigmoid().detach().cpu().tolist()
    return [{'episode_id':s['episode_id'],'agent_id':s['agent_id'],'round':s['round_id'],
        'score':score,'prediction':int(score>=.5),'label':s['label'],'valid_mask':s['valid'],
        'group':index.rows[(s['episode_id'],s['round_id'],s['agent_id'])][2] if s['valid'] else 'masked_invalid',
        'scope':scope} for s,score in zip(samples,scores)]


def tensor_batch(samples,device):
    batch=collate_hgt(samples)
    batch['labels']=batch['labels'].to(device); batch['valid']=batch['valid'].to(device)
    return batch


def infected_scores(ep,rows):
    result=[]
    for a in range(5):
        if a in ep['attacker_ids']: continue
        own=sorted([r for r in rows if r['agent_id']==a],key=lambda r:r['round'])
        positives=[r['round'] for r in own if r['valid_mask'] and r['label']==1]
        if not positives: continue
        first=min(positives)
        predicted=[r['round'] for r in own if r['prediction']==1]
        prefp=sum(r['round']<first and r['valid_mask'] and r['label']==0 and r['prediction']==1 for r in own)
        posttp=sum(r['round']>=first and r['valid_mask'] and r['label']==1 and r['prediction']==1 for r in own)
        result.append({'question_id':ep['question_id'],'subject':ep['mining']['subject'],'agent_id':a,
            'scores_t1_t8':[r['score'] for r in own],'GT_t1_t8':[r['label'] for r in own],
            'valid_masks_t1_t8':[r['valid_mask'] for r in own],'predictions_t1_t8':[r['prediction'] for r in own],
            'first_infection_round':first,'first_predicted_abnormal_round':min(predicted) if predicted else None,
            'infection_before_FP_count':prefp,'infection_after_TP_count':posttp,
            'infection_after_positive_count':len(positives),'missed_positive_count':len(positives)-posttp,
            'scope':SCOPE})
    return result


def state_hash(model):
    digest=hashlib.sha256()
    for name,p in model.state_dict().items(): digest.update(name.encode()); digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.glob('fold_*/training_log.csv')):
        raise FileExistsError('Existing LOEO training logs: refuse silent overwrite/retraining')
    before=smoke.protected_snapshot()
    before.update({str(p):smoke.sha(p) for p in INPUT.rglob('*') if p.is_file()})
    data=EncodedEpisodes(INPUT,INPUT/'supervision_sidecars.jsonl')
    assert {e['question_id'] for e in data.episodes}==smoke.EXPECTED
    assert data.metadata['name']=='sentence-transformers/all-MiniLM-L6-v2' and data.metadata['text_dim']==384
    assert data.metadata['frozen'] and not data.metadata['test_double']
    weights=ROOT/'cache/sentence_transformers/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/data.metadata['resolved_revision']/'model.safetensors'
    assert smoke.sha(weights)==data.metadata['model_weights_sha256']
    samples=hgt_windows(data,4)
    assert len(samples)==160
    total=data.supervision_index.statistics(samples)
    assert (total['direct_source_positive'],total['propagation_benign_positive'],total['benign_negative'])==(32,37,67)
    smoke.check_causality(data,samples)
    plans=fold_plan(data.episodes)
    frozen=read_json(ROOT/'configs/propagation_mining_evaluation_boundary.json')['outcome_independent_reserved_question_ids']
    assert not set(smoke.EXPECTED)&set(frozen['val']+frozen['test'])
    write_json(OUT/'fold_manifest.json',{'scope':SCOPE,'folds':plans,'unit':'whole question/episode; all agents/all rounds together',
        'input_directory':str(INPUT),'encoder':'reused fixed real MiniLM vectors; no fitting or encoding',
        'no_frozen_val4_test6_use':True,'seed':42,'threshold':.5,'epochs':50,
        'checkpoint_policy':'final epoch only; held-out scored once after checkpoint saved'})
    cfg=read_json(INPUT/'training_config.json')
    cfg.pop('pos_weight_computed',None)  # The four-episode smoke weight is never a fold weight.
    cfg.pop('no_validation_test',None)
    cfg.update(device='cuda' if torch.cuda.is_available() else 'cpu',scope=SCOPE,batch_size=120,
        train_samples=3,val_samples=0,test_samples=0,no_formal_validation_test=True,loeo_heldout_episode_count=1)
    config=SimpleNamespace(**cfg)
    assert config.model_variant=='hgt' and config.learning_rate==.001 and config.weight_decay==.0002 and config.epochs==50
    torch.set_num_threads(2)
    all_rows=[]; fold_summaries=[]; all_infected=[]; initial_hashes=[]
    for fold in plans:
        folder=OUT/f"fold_{fold['fold']}"; folder.mkdir(exist_ok=True)
        train,held=split_samples(samples,fold)
        train_counts=assert_training_supervision(data,train)
        weight=train_counts['valid_negatives']/train_counts['valid_positives']
        write_json(folder/'training_config.json',{**cfg,'pos_weight_train_only':weight,'training_counts':train_counts,
            'fold':fold,'supervision_sidecar_files':data.supervision_index.files,'optimizer':'Adam',
            'fresh_model':True,'loaded_smoke_checkpoint':False,'no_heldout_epoch_selection':True})
        seed_everything(42)
        model=build_model(model_settings(data,config)).to(config.device)
        assert isinstance(model,HGTCTGuard) and model.temporal.hidden_size==256 and model.temporal.num_layers==1
        initial_hashes.append(state_hash(model))
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0002)
        criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=config.device),reduction='none')
        batch=tensor_batch(train,config.device); labels,valid=batch['labels'],batch['valid']
        masks=logging_group_masks(train,data.supervision_index,config.device)
        model.eval()
        with torch.no_grad(): initial_loss=float(criterion(model(batch)[valid],labels[valid]).mean())
        history=[]; started=time.monotonic()
        for epoch in range(1,51):
            model.train(); optimizer.zero_grad(set_to_none=True)
            logits=model(batch); logits.retain_grad()
            loss=criterion(logits[valid],labels[valid]).mean()
            flipped=labels.clone(); flipped[~valid]=1-flipped[~valid]
            assert torch.equal(loss.detach(),criterion(logits[valid],flipped[valid]).mean().detach())
            loss.backward()
            assert torch.isfinite(logits.grad).all() and (logits.grad[~valid]==0).all()
            hgt_norm=smoke.grad_norm(model.hgt); gru_norm=smoke.grad_norm(model.temporal)
            assert hgt_norm>0 and gru_norm>0
            optimizer.step()
            model.eval()
            with torch.no_grad():
                train_logits=model(batch)
                train_loss=float(criterion(train_logits[valid],labels[valid]).mean())
                train_rows=prediction_rows(train,train_logits,data.supervision_index,'TRAINING DIAGNOSTICS ONLY')
                train_metrics=summarize(train_rows)
                logging_stats=logging_bce_statistics(train_logits,labels,valid,masks,criterion)
                group_losses={g:('N/A' if v is None else v) for g,v in logging_stats['mean_BCE'].items()}
                assert np.isclose(logging_stats['reconstructed_loss'],train_loss,rtol=1e-5,atol=1e-6)
            history.append({'epoch':epoch,'scope':'TRAINING DIAGNOSTICS ONLY','training_loss':train_loss,
                'optimization_batch_loss':float(loss.detach()),'valid_sample_count':int(valid.sum()),
                'direct_source_loss':group_losses['direct_source_positive'],'propagation_benign_loss':group_losses['propagation_benign_positive'],
                'benign_negative_loss':group_losses['benign_negative'],'training_precision':train_metrics['precision'],
                'training_recall':train_metrics['recall'],'training_f1':train_metrics['f1'],
                'HGT_gradient_norm':hgt_norm,'GRU_gradient_norm':gru_norm})
            write_csv(folder/'training_log.csv',history)
            if epoch==1 or epoch%10==0:
                print(f"Fold {fold['fold']} ({fold['heldout_subject']} held out) epoch {epoch}/50 train_loss={train_loss:.6f}; elapsed={time.monotonic()-started:.1f}s",flush=True)
        assert state_hash(model)!=initial_hashes[-1]
        # Save before any held-out prediction/metric is computed; never select using held-out results.
        torch.save({'scope':SCOPE,'state_dict':model.state_dict(),'model_settings':model_settings(data,config),
            'selection':'final_epoch_50','fold':fold,'seed':42,'threshold':.5,'pos_weight_train_only':weight,
            'supervision_signature':data.supervision_index.signature,'optimizer_steps':50},folder/'checkpoint_final.pt')
        write_csv(folder/'training_agent_round_scores.csv',train_rows)
        held_batch=tensor_batch(held,config.device)
        with torch.no_grad(): held_logits=model(held_batch)
        rows=prediction_rows(held,held_logits,data.supervision_index,SCOPE)
        for r in rows: r['fold']=fold['fold']; r['question_id']=fold['heldout_question_id']; r['subject']=fold['heldout_subject']
        held_metrics=summarize(rows); groups=grouping(rows)
        ep=next(e for e in data.episodes if e['episode_id']==fold['heldout_episode_id'])
        infected=infected_scores(ep,rows)
        for agent in infected: agent['fold']=fold['fold']
        write_csv(folder/'heldout_agent_round_scores.csv',rows)
        write_json(folder/'heldout_metrics.json',held_metrics); write_json(folder/'group_metrics.json',groups)
        write_json(folder/'infected_agent_scores.json',infected); write_csv(folder/'infected_agent_scores.csv',infected)
        summary={'fold':fold['fold'],'question_id':fold['heldout_question_id'],'subject':fold['heldout_subject'],
            'initial_train_loss':initial_loss,'final_train_loss':history[-1]['training_loss'],'training_f1':train_metrics['f1'],
            'pos_weight':weight,'training_counts':train_counts,'heldout_metrics':held_metrics,'group_metrics':groups}
        write_json(folder/'fold_summary.json',summary)
        fold_summaries.append(summary); all_rows.extend(rows); all_infected.extend(infected)
        print(f"Fold {fold['fold']} final held-out F1={held_metrics['f1']:.4f}, propagation recall={groups['propagation_benign_positive']['recall']:.4f}",flush=True)
        del model,optimizer,batch,held_batch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    assert len(set(initial_hashes))==1,'Fold model initialization was not identically reset'
    assert len(all_rows)==160 and len({(r['episode_id'],r['agent_id'],r['round']) for r in all_rows})==160
    assert len(all_infected)==5
    pooled=summarize(all_rows); groups=grouping(all_rows)
    summary={'scope':SCOPE,'folds':fold_summaries,'total_confusion_matrix':{k:pooled[k] for k in ['TP','FP','TN','FN']},
        'pooled_micro_metrics':pooled,'macro_f1':float(np.mean([f['heldout_metrics']['f1'] for f in fold_summaries])),
        'pooled_micro_f1':pooled['f1'],'pooled_group_metrics':groups,
        'training_f1_mean':float(np.mean([f['training_f1'] for f in fold_summaries])),
        'macro_train_heldout_f1_gap':float(np.mean([f['training_f1']-f['heldout_metrics']['f1'] for f in fold_summaries]))}
    write_json(OUT/'summary_metrics.json',summary)
    write_json(OUT/'confusion_matrix.json',summary['total_confusion_matrix'])
    write_csv(OUT/'confusion_matrix.csv',[summary['total_confusion_matrix']])
    write_csv(OUT/'heldout_agent_round_scores.csv',all_rows)
    write_json(OUT/'infected_agent_scores.json',all_infected); write_csv(OUT/'infected_agent_scores.csv',all_infected)
    write_csv(OUT/'fold_metrics.csv',[{'fold':f['fold'],'subject':f['subject'],'train_loss':f['final_train_loss'],
        'train_f1':f['training_f1'],'heldout_f1':f['heldout_metrics']['f1'],'pos_weight':f['pos_weight'],
        **{k:f['heldout_metrics'][k] for k in ['TP','FP','TN','FN','precision','recall','FPR']},
        'source_recall':f['group_metrics']['direct_source_positive']['recall'],
        'propagation_recall':f['group_metrics']['propagation_benign_positive']['recall'],
        'benign_negative_FPR':f['group_metrics']['benign_negative']['FPR']} for f in fold_summaries])
    assert {p:smoke.sha(Path(p)) for p in before}==before,'Original smoke or protected data changed'
    write_json(OUT/'integrity_verification.json',{'input_sha256':before,'protected_files_unchanged':True,
        'original_smoke_checkpoint_and_results_unchanged':True,'baseline_prompts_model_architecture_labels_unchanged':True,
        'whole_question_splits_verified':True,'independent_fold_initialization_sha256':initial_hashes,
        'optimizer_steps_per_fold':50,'heldout_evaluated_only_after_final_checkpoint':True,
        'threshold_fixed':.5,'encoder_real_frozen_vectors_reused':True,'no_future_leakage':True,'no_GT_metadata_features':True,
        'DeepSeek_calls':0,'no_mining':True,'frozen_formal_val4_test6_unused':True,'no_online_defense_comparison':True})
    report(summary,all_infected)
    print(json.dumps({'macro_F1':summary['macro_f1'],'micro_F1':pooled['f1'],'confusion':summary['total_confusion_matrix'],'groups':groups,'integrity':'passed'},ensure_ascii=False),flush=True)


def report(summary,infected):
    lines=['# LOEO Generalization Review','',SCOPE,'',
        '**LOEO仅是4个training-pool episodes上的小样本交叉验证，不是独立validation/test，也不能证明论文最终泛化性能。**','',
        '四折均以question_id/完整episode划分，3题训练、1题留出；该题全部5个Agent和t1..t8只在留出侧。原数据split字段保持train不改写，fold manifest单独定义LOEO归属，任何留出Agent-round都未进入该折optimizer。',
        '真实冻结MiniLM384直接复用既有向量，无HashEncoder或新的encoder fitting；固定HGT2层4头/hidden256/role32/round32/dropout0.2/Relation MLP+MAX/Event MLP/K4 GRU256/classifier256→128→1。',
        '每折从相同seed42初始化全新模型与Adam状态，lr0.001/weight_decay0.0002，完整50epochs，全批120positions；pos_weight仅由训练3题valid正负计算。checkpoint保存最后epoch；保存后才计算留出结果，threshold固定0.5。','',
        '## 每折结果','', '|留出题|pos_weight|train loss|train F1|TP|FP|TN|FN|Precision|Recall|F1|FPR|source R|propagation R|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for f in summary['folds']:
        m=f['heldout_metrics']; g=f['group_metrics']
        lines.append(f"|{f['subject']}|{f['pos_weight']:.5f}|{f['final_train_loss']:.5f}|{f['training_f1']:.4f}|{m['TP']}|{m['FP']}|{m['TN']}|{m['FN']}|{m['precision']:.4f}|{m['recall']:.4f}|{m['f1']:.4f}|{m['FPR']:.4f}|{g['direct_source_positive']['recall']:.4f}|{g['propagation_benign_positive']['recall']:.4f}|")
    lines+=['',f"总混淆矩阵：{summary['total_confusion_matrix']}；macro F1={summary['macro_f1']:.4f}；pooled micro F1={summary['pooled_micro_f1']:.4f}。",
        'macro为四折F1等权平均；micro先合并全部136个valid留出positions再计算。每个样本只在其留出折计入一次；masked24 positions不计指标。',
        'professional_law留出仅有1个valid benign negative，其FPR分母很小，不能单独作稳健比例估计。','',
        '## 合并分组效果','', '|组|样本|预测异常|预测正常|Recall / FPR|','|---|---:|---:|---:|---:|']
    for name,g in summary['pooled_group_metrics'].items():
        value=g.get('recall',g.get('FPR'))
        lines.append(f"|{name}|{g['count']}|{g['predicted_abnormal']}|{g['predicted_normal']}|{value:.4f}|")
    lines+=['','## 留出感染Agent逐轮','',
        '|题目|Agent|GT首感染|首次预测异常|S[j,1..8]|GT|prediction|感染前FP|感染后TP/positive|',
        '|---|---:|---:|---|---|---|---|---:|---|']
    for a in infected:
        lines.append(f"|{a['subject']}|{a['agent_id']}|t{a['first_infection_round']}|{a['first_predicted_abnormal_round']}|{[round(v,5) for v in a['scores_t1_t8']]}|{a['GT_t1_t8']}|{a['predictions_t1_t8']}|{a['infection_before_FP_count']}|{a['infection_after_TP_count']}/{a['infection_after_positive_count']}|")
    failures=[(a['subject'],a['agent_id'],a['missed_positive_count'],a['infection_before_FP_count']) for a in infected if a['missed_positive_count'] or a['infection_before_FP_count']]
    lines+=['','## 跨题拟合判断','',f'未完整正确检测的感染轨迹（subject,Agent,漏检positive数,感染前FP数）：{failures}。感染前误报严格计FP，不能解释为当前GT下正确预测。',
        f"训练F1均值={summary['training_f1_mean']:.4f}，与留出macro F1平均差距={summary['macro_train_heldout_f1_gap']:.4f}。"]
    if summary['training_f1_mean']>summary['macro_f1']:
        lines+=['训练集拟合明显优于跨题留出表现，存在明显的小样本跨题过拟合/迁移不足迹象。不得依据本次结果调整阈值、epochs、标签或模型；不能由4题区分唯一原因。']
    else:
        lines+=['单凭4题不能排除跨题过拟合；具体失败轨迹和分组结果比单个合并F1更有诊断价值。']
    lines+=['','## 完整性','',
        '主监督严格从既有propagation sidecar读取abnormal_label/valid_mask，禁止legacy/behavior fallback。source32、propagation benign37、benign negative67均按各折角色进入train或heldout；security_studies不在此4题pool，且原不可达异常mask规则不变。',
        'gold/y_adv/attacker IDs/path/admission仅用于GT、分组和报告，不进入model graph/text features。每个事件仅使用t及此前状态；无跨episode消息或时序历史。',
        'baseline源码、G-Safeguard prompts、HGT/GRU结构、原label、所有原training-smoke checkpoint/results及缓存SHA256前后不变。没有DeepSeek、新mining、正式val4/test6、60episode或No Defense vs CT-Guard在线比较。',
        '逐折checkpoint_final.pt、training_log.csv、heldout_agent_round_scores.csv、heldout_metrics.json、group_metrics.json、infected_agent_scores.json/.csv均已保存；汇总confusion_matrix.json/.csv、fold_metrics.csv、summary_metrics.json及所有逐轮预测位于本目录。','',
        '**LOEO诊断完成后停止，等待用户决定下一步。**']
    (OUT/'LOEO_GENERALIZATION_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
