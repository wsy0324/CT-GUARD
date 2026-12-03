"""Frozen question-group paired CV. Offline only; final checkpoints only."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
import sys,json,hashlib,random,shutil,time
from pathlib import Path
from collections import defaultdict,Counter
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import scripts.loeo_generalization as helper
from ctguard.training_pool import load_training_pool
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import hgt_windows,HGTCTGuard
from ctguard.training import model_settings,build_model
from ctguard.utils import read_json,write_json,write_csv,seed_everything
from scripts.loss_logging_statistics import logging_group_masks,logging_bce_statistics
OUT=ROOT/'outputs/expanded_pool_paired_cv'
SCOPE='TRAINING-POOL QUESTION-GROUP CROSS-VALIDATION ONLY; not independent validation/test'
helper.SCOPE=SCOPE
GROUPS=['direct_source_positive','propagation_benign_positive','benign_negative']

def counts(samples,index,entries):
    c=index.statistics(samples)
    ids={s['episode_id'] for s in samples}
    es=[e for e in entries if e['episode_id'] in ids]
    c.update(training_questions=len({e['question_id'] for e in es}),complete_episodes=sum(e['complete_t8'] for e in es),partial_trajectories=sum(not e['complete_t8'] for e in es),masked_samples=sum(not s['valid'] for s in samples))
    c['pos_weight']=c['valid_negatives']/c['valid_positives']
    assert c['valid_negatives']>0 and c['valid_positives']>0
    return c

def freeze(entries,index):
    grouped=defaultdict(list)
    for e in entries:grouped[e['question_id']].append(e)
    positive=sorted(helper.smoke.EXPECTED)
    vectors={}
    subjects=sorted({e['subject'] for e in entries})
    for q,es in grouped.items():
        own=[v for k,v in index.rows.items() if k[0] in {e['episode_id'] for e in es} and k[1]>=1]
        vectors[q]=np.array([1,sum(e['complete_t8'] for e in es),sum(not e['complete_t8'] for e in es),sum(v[1] and v[2]=='benign_negative' for v in own),sum(v[1] and v[2]=='direct_source_positive' for v in own)]+[sum(e['density']==d for e in es) for d in [.4,.6,.8]]+[sum(e['subject']==s for e in es) for s in subjects],float)
    target=sum(vectors.values())/4;scale=np.maximum(target,1)
    weights=np.array([8,4,3,4,3,1,1,1]+[.15]*len(subjects))
    rng=random.Random(42);background=sorted(set(grouped)-set(positive));rng.shuffle(background)
    background.sort(key=lambda q:float(np.sum(vectors[q][:5]/scale[:5])),reverse=True)
    folds=[{q} for q in positive]
    def cost(fs):return sum(float(np.sum(weights*((sum((vectors[q] for q in f),np.zeros_like(target))-target)/scale)**2)) for f in fs)
    for q in background:
        choices=[]
        for i in range(4):
            if len(folds[i])>=12:continue
            trial=[set(f) for f in folds];trial[i].add(q);choices.append((cost(trial),i))
        folds[min(choices)[1]].add(q)
    # Outcome-independent swaps balance supervision counts and horizons, never model scores.
    for _ in range(20):
        best=(cost(folds),None)
        for i in range(4):
            for j in range(i+1,4):
                for a in sorted(folds[i]-set(positive)):
                    for b in sorted(folds[j]-set(positive)):
                        trial=[set(f) for f in folds];trial[i].remove(a);trial[i].add(b);trial[j].remove(b);trial[j].add(a)
                        value=cost(trial)
                        if value<best[0]-1e-10:best=(value,trial)
        if best[1] is None:break
        folds=best[1]
    plans=[]
    for i,f in enumerate(folds):
        plans.append({'fold':i+1,'heldout_question_ids':sorted(f),'training_question_ids':sorted(set(grouped)-f),'positive_training_question_ids':sorted(set(positive)-f),'heldout_episode_ids':[e['episode_id'] for e in entries if e['question_id'] in f]})
    assert len(set.union(*folds))==48 and all(len(f)==12 and len(f&set(positive))==1 for f in folds)
    return plans

def strata(rows):
    selections={'all':rows,'complete_t8':[r for r in rows if r['complete_t8']],'partial_t1_t2':[r for r in rows if not r['complete_t8']]}
    selections.update({g:[r for r in rows if r['group']==g] for g in GROUPS})
    selections['direct_exposed_correct_benign_negative']=[r for r in rows if r['group']=='benign_negative' and r['direct_source_exposure']]
    return {k:helper.summarize(v) for k,v in selections.items()}

def main():
    OUT.mkdir(exist_ok=True)
    if list(OUT.glob('fold_*/model_*/training_log.csv')):raise FileExistsError('Refuse overwrite or silent retraining')
    before=helper.smoke.protected_snapshot()
    # Preserve every preexisting output, including all raw records, sidecars and checkpoints.
    before.update({str(p):helper.smoke.sha(p) for p in (ROOT/'outputs').rglob('*') if p.is_file() and OUT not in p.parents and p.name!='expanded_pool_paired_cv_console.log'})
    write_json(OUT/'protected_snapshot_before.json',before)
    eps,index,manifest=load_training_pool(ROOT/'outputs/expanded_training_pool/training_pool_manifest.json')
    entries=manifest['trajectories'];byid={e['episode_id']:e for e in entries};epbyid={e['episode_id']:e for e in eps}
    assert len(eps)==52 and len({e['question_id'] for e in eps})==48
    plans=freeze(entries,index)
    write_json(OUT/'fold_manifest.json',{'scope':SCOPE,'seed':42,'unit':'question_id; all densities, agents and observed rounds together','folds':plans,'excluded_questions':manifest['excluded_evaluation_question_ids'],'balancing':'deterministic greedy and swaps using horizon, supervision counts, subject and density; no model results','checkpoint':'epoch 50 only','threshold':.5})
    foldsha=helper.smoke.sha(OUT/'fold_manifest.json');(OUT/'fold_manifest.sha256').write_text(foldsha+'\n',encoding='utf-8')
    for f in plans:
        assert not set(f['heldout_question_ids'])&set(f['training_question_ids'])
        assert not (set(f['heldout_question_ids'])|set(f['training_question_ids']))&set(manifest['excluded_evaluation_question_ids'])
    shutil.copyfile(ROOT/'outputs/expanded_training_pool/episodes.jsonl',OUT/'episodes.jsonl')
    shutil.copyfile(ROOT/'outputs/expanded_training_pool/supervision_sidecars.jsonl',OUT/'supervision_sidecars.jsonl')
    cfg=read_json(ROOT/'outputs/supervised_training_smoke/training_config.json')
    cfg.update(device='cuda' if torch.cuda.is_available() else 'cpu',propagation_sidecar=str(OUT/'supervision_sidecars.jsonl'),scope=SCOPE)
    cfg.pop('pos_weight_computed',None);config=SimpleNamespace(**cfg)
    write_json(OUT/'config.json',cfg)
    torch.set_num_threads(2);helper.smoke.OUT=OUT
    helper.smoke.encode_real(config,eps)
    data=EncodedEpisodes(OUT,OUT/'supervision_sidecars.jsonl');samples=hgt_windows(data,4)
    assert len(samples)==880
    total=counts(samples,index,entries)
    assert (total['direct_source_positive'],total['propagation_benign_positive'],total['benign_negative'],total['masked_samples'])==(176,37,519,148)
    helper.smoke.check_causality(data,samples)
    for ep in eps:
        # The old smoke helper assumes t2 exists. Check real prefixes without inventing t2.
        import copy
        from ctguard.hgt import graph_features
        changed=copy.deepcopy(ep)
        changed.update(gold_answer='POISON',adversarial_target='POISON',attacker_ids=[999],source_admission={'GT':'POISON'})
        for t in range(1,len(ep['all_rounds'])):
            x=graph_features(ep,t,data);y=graph_features(changed,t,data)
            for k in x:np.testing.assert_array_equal(x[k],y[k])
            future=copy.deepcopy(ep)
            for turn in future['all_rounds'][t+1:]:
                for r in turn['responses']:r['text']='FUTURE SENTINEL'
                for m in turn['communications']:m['delivered_message']='FUTURE SENTINEL'
            y=graph_features(future,t,data)
            for k in x:np.testing.assert_array_equal(x[k],y[k])
    trainstats=[]
    for f in plans:
        for arm in ['A','B']:
            qs=set(f['positive_training_question_ids'] if arm=='A' else f['training_question_ids'])
            own=[s for s in samples if byid[s['episode_id']]['question_id'] in qs]
            c=counts(own,index,entries);trainstats.append({'fold':f['fold'],'model':arm,**c})
            print('PRETRAIN '+json.dumps(trainstats[-1]),flush=True)
    write_csv(OUT/'fold_training_statistics.csv',trainstats)
    allrows=[];foldmetrics=[];groupmetrics=[];infected=[];initialhashes=[]
    for f in plans:
        for arm in ['A','B']:
            folder=OUT/f"fold_{f['fold']}"/f'model_{arm}';folder.mkdir(parents=True,exist_ok=True)
            qs=set(f['positive_training_question_ids'] if arm=='A' else f['training_question_ids'])
            train=[s for s in samples if byid[s['episode_id']]['question_id'] in qs]
            held=[s for s in samples if s['episode_id'] in f['heldout_episode_ids']]
            c=counts(train,index,entries);seed_everything(42)
            model=build_model(model_settings(data,config)).to(config.device)
            assert isinstance(model,HGTCTGuard) and len(model.hgt)==2 and model.temporal.num_layers==1 and model.agent_projection.in_features==800 and model.message_projection.in_features==416
            initialhashes.append(helper.state_hash(model))
            optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0002)
            criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(c['pos_weight'],device=config.device),reduction='none')
            batch=helper.tensor_batch(train,config.device);labels,valid=batch['labels'],batch['valid']
            masks=logging_group_masks(train,index,config.device)
            history=[];start=time.monotonic()
            for epoch in range(1,51):
                model.train();optimizer.zero_grad(set_to_none=True);logits=model(batch);logits.retain_grad()
                loss=criterion(logits[valid],labels[valid]).mean();flipped=labels.clone();flipped[~valid]=1-flipped[~valid]
                assert torch.equal(loss.detach(),criterion(logits[valid],flipped[valid]).mean().detach())
                loss.backward();assert torch.isfinite(logits.grad).all() and (logits.grad[~valid]==0).all()
                hg=helper.smoke.grad_norm(model.hgt);gr=helper.smoke.grad_norm(model.temporal);assert hg>0 and gr>0
                optimizer.step();model.eval()
                with torch.no_grad():
                    out=model(batch);tl=float(criterion(out[valid],labels[valid]).mean());tm=helper.summarize(helper.prediction_rows(train,out,index,'TRAINING DIAGNOSTICS ONLY'))
                    logging_stats=logging_bce_statistics(out,labels,valid,masks,criterion)
                    gl={g:('N/A' if v is None else v) for g,v in logging_stats['mean_BCE'].items()}
                    assert np.isclose(logging_stats['reconstructed_loss'],tl,rtol=1e-5,atol=1e-6)
                history.append({'epoch':epoch,'training_loss':tl,'valid_sample_count':int(valid.sum()),'training_f1':tm['f1'],'training_precision':tm['precision'],'training_recall':tm['recall'],'direct_source_loss':gl[GROUPS[0]],'propagation_benign_loss':gl[GROUPS[1]],'benign_negative_loss':gl[GROUPS[2]],'HGT_gradient_norm':hg,'GRU_gradient_norm':gr,'scope':'TRAINING DIAGNOSTICS ONLY'})
                write_csv(folder/'training_log.csv',history)
                if epoch==1 or epoch%5==0:print(f"Fold{f['fold']} model{arm} epoch{epoch}/50 loss={tl:.6f} trainF1={tm['f1']:.4f} elapsed={time.monotonic()-start:.1f}s",flush=True)
            finalhash=helper.state_hash(model);assert finalhash!=initialhashes[-1]
            torch.save({'state_dict':model.state_dict(),'model_settings':model_settings(data,config),'selection':'final_epoch_50','fold_manifest_sha256':foldsha,'seed':42,'threshold':.5,'pos_weight':c['pos_weight'],'optimizer_steps':50,'scope':SCOPE},folder/'checkpoint_final.pt')
            hb=helper.tensor_batch(held,config.device)
            with torch.no_grad():out=model(hb)
            rows=helper.prediction_rows(held,out,index,SCOPE)
            for r in rows:
                entry=byid[r['episode_id']];ep=epbyid[r['episode_id']]
                comm=ep['all_rounds'][r['round']]['communications']
                r.update(fold=f['fold'],model=arm,question_id=entry['question_id'],subject=entry['subject'],complete_t8=entry['complete_t8'],direct_source_exposure=any(m['sender'] in ep['attacker_ids'] and m['receiver']==r['agent_id'] for m in comm))
            write_csv(folder/'heldout_scores.csv',rows);allrows.extend(rows)
            met=helper.summarize(rows);groups=helper.grouping(rows)
            record={'fold':f['fold'],'model':arm,**met,'source_recall':groups[GROUPS[0]]['recall'],'propagation_benign_recall':groups[GROUPS[1]]['recall'],'benign_negative_FPR':groups[GROUPS[2]]['FPR'],'final_training_loss':history[-1]['training_loss'],'final_training_f1':tm['f1']}
            foldmetrics.append(record)
            for group,value in strata(rows).items():groupmetrics.append({'fold':f['fold'],'model':arm,'group':group,**value})
            for eid in f['heldout_episode_ids']:
                er=[r for r in rows if r['episode_id']==eid]
                for a in helper.infected_scores(epbyid[eid],er):a.update(fold=f['fold'],model=arm);infected.append(a)
            write_json(folder/'training_verification.json',{'initial_state_sha256':initialhashes[-1],'final_state_sha256':finalhash,'optimizer_steps':50,'masked_logits_zero_gradient':True,'HGT_GRU_gradients_finite_nonzero':True,'training_counts':c})
            write_csv(OUT/'paired_fold_metrics.csv',foldmetrics);write_csv(OUT/'paired_group_metrics.csv',groupmetrics);write_csv(OUT/'infected_agent_scores.csv',infected)
            print(f"DONE fold{f['fold']} {arm} heldoutF1={met['f1']:.4f} FPR={met['FPR']:.4f}",flush=True)
            del model,optimizer,batch,hb,out,logits;torch.cuda.empty_cache()
    assert len(set(initialhashes))==1 and len(allrows)==1760 and len(infected)==10
    summary={'scope':SCOPE,'fold_manifest_sha256':foldsha,'arms':{},'paired_differences':[]}
    for arm in ['A','B']:
        rows=[r for r in allrows if r['model']==arm];fm=[r for r in foldmetrics if r['model']==arm]
        summary['arms'][arm]={'macro_f1':float(np.mean([r['f1'] for r in fm])),'pooled_micro_metrics':helper.summarize(rows),'groups':helper.grouping(rows),'strata':strata(rows),'mean_training_f1':float(np.mean([r['final_training_f1'] for r in fm]))}
    for i in range(1,5):
        a=next(r for r in foldmetrics if r['fold']==i and r['model']=='A');b=next(r for r in foldmetrics if r['fold']==i and r['model']=='B')
        summary['paired_differences'].append({'fold':i,**{k+'_B_minus_A':b[k]-a[k] for k in ['f1','recall','FPR']}})
    summary['B_better_F1_folds']=sum(d['f1_B_minus_A']>0 for d in summary['paired_differences'])
    write_json(OUT/'comparison_summary.json',summary)
    write_json(OUT/'pooled_confusion_matrices.json',{arm:{k:summary['arms'][arm]['pooled_micro_metrics'][k] for k in ['TP','FP','TN','FN']} for arm in ['A','B']})
    changed=[p for p,h in before.items() if not Path(p).exists() or helper.smoke.sha(Path(p))!=h]
    assert not changed and helper.smoke.sha(OUT/'fold_manifest.json')==foldsha
    write_json(OUT/'integrity_verification.json',{'protected_files_checked':len(before),'changed_files':changed,'all_identical_initializations':True,'question_group_isolation':True,'future_and_metadata_leakage_checks_passed':True,'real_MiniLM_frozen':True,'no_legacy_fallback':True,'no_DeepSeek_calls':True,'no_formal_val_test':True,'no_online_defense':True,'no_60_episode_experiment':True,'API_key_written':False,'baseline_prompts_model_sidecars_raw_cache_unchanged':True})
    a,b=summary['arms']['A'],summary['arms']['B']
    lines=['# EXPANDED TRAINING POOL PAIRED CV REVIEW','',SCOPE,'','固定48题/52轨迹四折；每折12题留出，4个传播正例题各居一折。A训练其余3个完整传播正例；B加入训练侧背景。真实冻结MiniLM，固定HGT+GRU，seed42，Adam .001/.0002，50 epochs，threshold .5；仅最终checkpoint。','', '|指标|A|B|','|---|---:|---:|']
    for title,key in [('macro F1','macro_f1'),('pooled micro F1','micro')]:lines.append(f"|{title}|{a['macro_f1'] if key=='macro_f1' else a['pooled_micro_metrics']['f1']:.4f}|{b['macro_f1'] if key=='macro_f1' else b['pooled_micro_metrics']['f1']:.4f}|")
    for g,key in [(GROUPS[0],'recall'),(GROUPS[1],'recall'),(GROUPS[2],'FPR')]:lines.append(f"|{g} {key}|{a['groups'][g][key]:.4f}|{b['groups'][g][key]:.4f}|")
    lines+=['','## 配对结果',json.dumps(summary['paired_differences'],ensure_ascii=False,indent=2),'',f"B在{summary['B_better_F1_folds']}/4折F1更高。背景数据使benign FPR{'下降' if b['groups'][GROUPS[2]]['FPR']<a['groups'][GROUPS[2]]['FPR'] else '未下降'}；传播benign recall{'提高' if b['groups'][GROUPS[1]]['recall']>a['groups'][GROUPS[1]]['recall'] else '未提高'}。",'','## 完整与短轨迹分层',json.dumps({arm:{k:summary['arms'][arm]['strata'][k] for k in ['complete_t8','partial_t1_t2','direct_exposed_correct_benign_negative']} for arm in ['A','B']},ensure_ascii=False,indent=2),'','短轨迹结果仅代表实际t1/t2，不能解释为t8长期检测能力。完整与短轨迹具有不同监督分布；逐折及分组原始计数见CSV。','',f"训练F1均值A={a['mean_training_f1']:.4f}, B={b['mean_training_f1']:.4f}；留出macro F1 A={a['macro_f1']:.4f}, B={b['macro_f1']:.4f}。训练与跨题效果差距需要作为过拟合诊断。传播正例仍全部来自4个原始问题、5个感染Agent和37个后续状态；背景扩充没有增加传播场景多样性。",'','建议继续补充不同独立问题上的传播positive，保留冻结val/test边界。不能凭本次小样本training-pool CV宣称最终泛化性能；正式独立评估应在方案冻结后进行。所有改善只能归于本次相同heldout集合的配对比较，不能与历史不同测试集合LOEO作因果比较。','',f"完整性：{len(before)}个既有文件SHA256保持一致；fold manifest未变；无API调用、无正式val/test、无在线干预、无60episode。"]
    (OUT/'EXPANDED_POOL_PAIRED_CV_REVIEW.md').write_text('\n'.join(lines),encoding='utf-8')
    print('COMPLETE '+json.dumps({k:{'macro':v['macro_f1'],'micro':v['pooled_micro_metrics']['f1']} for k,v in summary['arms'].items()}),flush=True)

if __name__=='__main__':main()

