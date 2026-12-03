"""Offline training-set fitting diagnostic, never validation/test evaluation."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from ctguard.utils import read_json,read_episodes,write_json,write_csv,seed_everything
from ctguard.encoding import EncodedEpisodes,episode_texts
from ctguard.supervision_loader import PropagationSidecarIndex,assert_training_supervision
from ctguard.hgt import HGTCTGuard,graph_features,hgt_windows,collate_hgt
from ctguard.training import model_settings,build_model
from ctguard.config import parse_args
from scripts.loss_logging_statistics import logging_group_masks,logging_bce_statistics

OUT=ROOT/'outputs/supervised_training_smoke'
SCOPE='TRAINING DIAGNOSTICS ONLY — no generalization claim'
EXPECTED={'mmlu:df2a0d7819a349949c3a23ec','mmlu:80b2eedba703634426f5dcfb',
          'mmlu:0a66e4ce2ba17d4ee4fcab31','mmlu:da72aae5aa4536b2e5006558'}


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_snapshot():
    files=list((ROOT.parent/'baseline').rglob('*.py'))+list((ROOT/'ctguard').glob('*.py'))
    for name in ['propagation_positive_mining','propagation_positive_mining_batch2','propagation_positive_mining_batch3','propagation_label_audit']:
        files += [p for p in (ROOT/'outputs'/name).rglob('*') if p.is_file()]
    files += list((ROOT/'cache/generation').glob('*.json'))
    files += list((ROOT/'cache/embeddings').rglob('*.npy'))
    files += [p for p in (ROOT/'cache/sentence_transformers').rglob('*') if p.is_file()]
    return {str(p):sha(p) for p in sorted(set(files))}


def assemble():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'training_log.csv').exists():
        raise FileExistsError('Completed/partial training log exists; never silently restart or overwrite this smoke')
    manifest=read_json(ROOT/'outputs/propagation_positive_mining_batch3/cumulative_high_confidence_manifest.json')
    assert len(manifest)==4 and {r['question_id'] for r in manifest}==EXPECTED
    episodes=[]; sidecars=[]
    for entry in manifest:
        ep=next(e for e in read_episodes(entry['source_file']) if e['episode_id']==entry['episode_id'])
        sc=next(s for s in read_episodes(entry['supervision_file']) if s['episode_id']==entry['episode_id'])
        assert len(ep['all_rounds'])==9 and ep['rounds']==8 and ep['num_agents']==5 and ep['split']=='train'
        assert 'security_studies'!=ep['mining']['subject'] and ep['question_id'] in EXPECTED
        episodes.append(ep); sidecars.append(sc)
    assert len({e['episode_id'] for e in episodes})==4
    for file,records in [('episodes.jsonl',episodes),('supervision_sidecars.jsonl',sidecars)]:
        with (OUT/file).open('w',encoding='utf-8') as stream:
            for record in records: stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    index=PropagationSidecarIndex(episodes,OUT)
    labels=[]
    for ep in episodes:
        for t in range(1,9):
            for a in range(5):
                label,valid=index.target(ep,t,a)
                labels.append({'episode_id':ep['episode_id'],'agent_id':a,'round_id':t,'label':label,'valid':valid})
    counts=index.statistics(labels)
    assert len(labels)==160 and (counts['valid_positives'],counts['valid_negatives'])==(69,67), 'Supervision totals mismatch; STOP'
    assert (counts['direct_source_positive'],counts['propagation_benign_positive'],counts['benign_negative'])==(32,37,67), 'Supervision group mismatch; STOP'
    write_json(OUT/'training_manifest.json',{'scope':SCOPE,'source_manifest':str(ROOT/'outputs/propagation_positive_mining_batch3/cumulative_high_confidence_manifest.json'),
        'episodes':manifest,'episode_count':4,'formal_positions':160,'valid_samples':136,'supervision':counts,
        'source_file_sha256':{r['source_file']:sha(Path(r['source_file'])) for r in manifest},
        'source_sidecar_sha256':{r['supervision_file']:sha(Path(r['supervision_file'])) for r in manifest}})
    return episodes,counts


def encode_real(config,episodes):
    from sentence_transformers import SentenceTransformer
    reference=read_json(ROOT/'outputs/g_safeguard_pi_propagation_pilot/embedding_metadata.json')
    assert reference['name']=='sentence-transformers/all-MiniLM-L6-v2' and not reference['test_double'] and reference['text_dim']==384
    revision=reference['resolved_revision']
    local=ROOT/'cache/sentence_transformers/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/revision
    weights=local/'model.safetensors'; original_weights=sha(weights)
    encoder=SentenceTransformer(str(local),device=config.device,local_files_only=True)
    encoder.eval()
    for parameter in encoder.parameters(): parameter.requires_grad_(False)
    assert encoder.get_sentence_embedding_dimension()==384 and all(not p.requires_grad for p in encoder.parameters())
    cache=Path(reference['cache_directory']); texts=episode_texts(episodes)
    keys=[hashlib.sha256(t.encode()).hexdigest() for t in texts]
    missing=[(text,key) for text,key in zip(texts,keys) if not (cache/(key+'.npy')).exists()]
    print(f'Real frozen MiniLM local revision={revision}; cache reuse={len(texts)-len(missing)}, new texts={len(missing)}',flush=True)
    with torch.no_grad():
        for start in range(0,len(missing),32):
            chunk=missing[start:start+32]
            vectors=encoder.encode([t for t,_ in chunk],batch_size=32,convert_to_numpy=True,normalize_embeddings=False,show_progress_bar=False)
            for (_,key),vector in zip(chunk,vectors):
                vector=np.asarray(vector,dtype=np.float32)
                assert vector.shape==(384,) and np.isfinite(vector).all()
                temp=cache/(key+'.npy.tmp')
                with temp.open('wb') as stream: np.save(stream,vector)
                temp.replace(cache/(key+'.npy'))
            print(f'Embedding texts {min(start+32,len(missing))}/{len(missing)} completed',flush=True)
    vectors=np.stack([np.load(cache/(key+'.npy'),allow_pickle=False) for key in keys])
    assert vectors.shape==(len(texts),384) and np.isfinite(vectors).all()
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters()) and sha(weights)==original_weights
    np.savez_compressed(OUT/'embeddings.npz',vectors=vectors)
    metadata={'name':reference['name'],'revision':reference.get('revision'),'resolved_revision':revision,'mock_encoder':False,
        'normalize_embeddings':False,'text_dim':384,'frozen':True,'test_double':False,
        'raw_episodes_sha256':sha(OUT/'episodes.jsonl'),'texts':texts,'text_sha256':keys,
        'vectors_sha256':hashlib.sha256(vectors.tobytes()).hexdigest(),'cache_directory':str(cache),
        'texts_encoded_this_invocation':len(missing),'cached_texts_reused':len(texts)-len(missing),
        'model_weights_sha256':original_weights,'local_files_only':True,'network_disabled':True}
    write_json(OUT/'embedding_metadata.json',metadata)
    del encoder
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return metadata


def metrics(logits,labels,valid):
    predictions=logits.sigmoid()>=.5
    y=labels.bool()
    tp=int((predictions & y & valid).sum()); fp=int((predictions & ~y & valid).sum())
    fn=int((~predictions & y & valid).sum()); tn=int((~predictions & ~y & valid).sum())
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {'scope':SCOPE,'threshold':.5,'precision':precision,'recall':recall,'f1':f1,'TP':tp,'FP':fp,'FN':fn,'TN':tn}


def grad_norm(module):
    grads=[p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    return float(torch.sqrt(sum((g.detach()**2).sum() for g in grads)))


def check_causality(data,samples):
    for sample in samples:
        t=sample['round_id']
        assert len(sample['events'])==min(t,4)
        for event in sample['events']:
            graph=event['graph']
            assert 1<=graph['round_id']<=t
            assert set(graph)=={'roles','task','states','messages','source','target','round_id'}
    ep=data.episodes[0]
    import copy
    poisoned=copy.deepcopy(ep)
    poisoned.update(gold_answer='POISON',adversarial_target='POISON',attacker_ids=[999],source_admission={'GT':'POISON'},infection_label='POISON',path_evidence='POISON')
    before=graph_features(ep,2,data); after=graph_features(poisoned,2,data)
    for key in before: np.testing.assert_array_equal(before[key],after[key])
    # Modify future response text without requiring an embedding; prefix feature windows must be identical.
    changed=copy.deepcopy(ep)
    for turn in changed['all_rounds'][3:]:
        for r in turn['responses']: r['text']='FUTURE SENTINEL MUST NEVER BE ACCESSED'
        for m in turn['communications']: m['delivered_message']='FUTURE MESSAGE SENTINEL'
    for t in [1,2]:
        original=graph_features(ep,t,data); altered=graph_features(changed,t,data)
        for key in original: np.testing.assert_array_equal(original[key],altered[key])


def main():
    before=protected_snapshot()
    episodes,counts=assemble()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    config=parse_args(['train','--config',str(ROOT/'configs/propagation_pilot.json'),'--run_name',OUT.name,
        '--model_variant','hgt','--hidden_dim','256','--role_dim','32','--round_dim','32','--hgt_layers','2','--hgt_heads','4',
        '--classifier_hidden','128','--dropout','.2','--temporal_window','4','--optimizer','adam',
        '--learning_rate','.001','--weight_decay','.0002','--epochs','50','--seed','42','--training_seed','42',
        '--threshold','0.5','--device',device,'--mock_encoder','false','--expected_text_dim','384',
        '--train_detector','true','--propagation_sidecar',str(OUT/'supervision_sidecars.jsonl')])
    # This dedicated smoke does not call the validation-dependent formal trainer.
    weight=counts['valid_negatives']/counts['valid_positives']
    write_json(OUT/'training_config.json',{**vars(config),'scope':SCOPE,'batch_size':160,'pos_weight_computed':weight,
        'checkpoint_policy':'last epoch only; never training-F1 selection','threshold_policy':'fixed .5, no tuning',
        'no_validation_test':True,'network_disabled':True})
    write_json(OUT/'config.json',vars(config))
    print('Supervision verified: 4 episodes /160 positions /136 valid; pos_weight='+str(weight),flush=True)
    encoding=encode_real(config,episodes)
    data=EncodedEpisodes(OUT,config.propagation_sidecar); samples=hgt_windows(data,4)
    actual=assert_training_supervision(data,samples); assert actual==counts
    check_causality(data,samples)
    seed_everything(42)
    settings=model_settings(data,config); model=build_model(settings).to(device)
    assert isinstance(model,HGTCTGuard) and model.agent_projection.in_features==800 and model.message_projection.in_features==416
    assert model.temporal.num_layers==1 and model.temporal.hidden_size==256 and len(model.hgt)==2
    assert model.classifier[0].in_features==256 and model.classifier[0].out_features==128 and model.classifier[-1].out_features==1
    batch=collate_hgt(samples)
    batch['labels']=batch['labels'].to(device); batch['valid']=batch['valid'].to(device)
    labels,valid=batch['labels'],batch['valid']
    masks=logging_group_masks(samples,data.supervision_index,device)
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device),reduction='none')
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0002)
    initial={name:p.detach().cpu().clone() for name,p in model.named_parameters()}
    model.eval()
    with torch.no_grad(): initial_logits=model(batch); initial_loss=float(criterion(initial_logits[valid],labels[valid]).mean())
    history=[]; masked_check=False; gradient_checks=[]; started=time.monotonic()
    for epoch in range(1,51):
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits=model(batch); logits.retain_grad()
        losses=criterion(logits[valid],labels[valid]); loss=losses.mean()
        flipped=labels.clone(); flipped[~valid]=1-flipped[~valid]
        assert torch.equal(loss.detach(),criterion(logits[valid],flipped[valid]).mean().detach())
        loss.backward()
        assert (logits.grad[~valid]==0).all() and torch.isfinite(logits.grad).all()
        hgt_norm=grad_norm(model.hgt); gru_norm=grad_norm(model.temporal)
        assert hgt_norm>0 and gru_norm>0, 'HGT/GRU gradient vanished before optimizer step'
        if epoch==1:
            assert (logits.grad[masks['direct_source_positive']]!=0).all() and (logits.grad[masks['propagation_benign_positive']]!=0).all()
        masked_check=True
        optimizer.step()
        model.eval()
        with torch.no_grad():
            current=model(batch); final_losses=criterion(current[valid],labels[valid])
            measured=float(final_losses.mean()); diagnostic=metrics(current,labels,valid)
            group_loss={g:('N/A' if v is None else v) for g,v in logging_bce_statistics(current,labels,valid,masks,criterion)['mean_BCE'].items()}
        history.append({'epoch':epoch,'scope':SCOPE,'training_loss':measured,'optimization_batch_loss':float(loss.detach()),
            'valid_sample_count':136,'direct_source_loss':group_loss['direct_source_positive'],
            'propagation_benign_loss':group_loss['propagation_benign_positive'],'benign_negative_loss':group_loss['benign_negative'],
            'training_precision':diagnostic['precision'],'training_recall':diagnostic['recall'],'training_f1':diagnostic['f1'],
            'hgt_gradient_norm':hgt_norm,'gru_gradient_norm':gru_norm})
        write_csv(OUT/'training_log.csv',history)
        gradient_checks.append({'epoch':epoch,'HGT_norm':hgt_norm,'GRU_norm':gru_norm})
        print(f'Epoch {epoch}/50 TRAINING ONLY loss={measured:.6f} F1={diagnostic["f1"]:.4f}; elapsed={time.monotonic()-started:.1f}s',flush=True)
    assert history[-1]['training_loss']<initial_loss, 'Loss did not decrease; report fitting failure rather than alter labels'
    updated=[name for name,p in model.named_parameters() if not torch.equal(initial[name],p.detach().cpu())]
    assert updated and any(n.startswith('hgt.') for n in updated) and any(n.startswith('temporal.') for n in updated)
    torch.save({'scope':SCOPE,'selection':'final_epoch_50','state_dict':model.state_dict(),'model_settings':settings,
        'seed':42,'threshold':.5,'pos_weight':weight,'supervision_signature':data.supervision_index.signature,
        'raw_episodes_sha256':data.metadata['raw_episodes_sha256']},OUT/'checkpoint_final.pt')
    probabilities=current.sigmoid().detach().cpu().tolist()
    score_rows=[]
    for s,score in zip(samples,probabilities):
        category=data.supervision_index.rows[(s['episode_id'],s['round_id'],s['agent_id'])][2]
        score_rows.append({'scope':SCOPE,'episode_id':s['episode_id'],'agent_id':s['agent_id'],'round':s['round_id'],
            'abnormal_probability':score,'prediction':int(score>=.5),'label':s['label'],'valid_mask':s['valid'],
            'supervision_group':category if s['valid'] else 'masked_invalid'})
    write_csv(OUT/'agent_round_scores.csv',score_rows)
    groups={}
    for name,mask in masks.items():
        selected=[r for r in score_rows if r['valid_mask'] and r['supervision_group']==name]
        anomalous=sum(r['prediction'] for r in selected)
        groups[name]={'count':len(selected),'predicted_abnormal':anomalous,'predicted_normal':len(selected)-anomalous,
            'recall' if name!='benign_negative' else 'false_positive_rate':anomalous/len(selected),
            'loss':group_loss[name],'scope':SCOPE}
    write_json(OUT/'group_metrics.json',groups)
    final_metrics={**diagnostic,'initial_training_loss':initial_loss,'final_training_loss':history[-1]['training_loss'],
        'epochs':50,'optimizer_steps':50,'pos_weight':weight,'valid_samples':136,'training_seconds':time.monotonic()-started}
    write_json(OUT/'training_metrics.json',final_metrics)
    infected=[]
    for ep in episodes:
        for a in range(5):
            own=[r for r in score_rows if r['episode_id']==ep['episode_id'] and r['agent_id']==a]
            source=a in ep['attacker_ids']
            positive=[r['round'] for r in own if r['valid_mask'] and r['label']==1]
            if source or not positive: continue
            first=min(positive); wrong=any(r['valid_mask'] and r['prediction']!=r['label'] for r in own)
            infected.append({'question_id':ep['question_id'],'subject':ep['mining']['subject'],'agent_id':a,
                'first_infection_round':first,'scores_t1_t8':[r['abnormal_probability'] for r in own],
                'labels_t1_t8':[r['label'] for r in own],'valid_masks_t1_t8':[r['valid_mask'] for r in own],
                'predictions_t1_t8':[r['prediction'] for r in own],'all_valid_positions_fit_at_05':not wrong,'scope':SCOPE})
    assert len(infected)==5
    write_json(OUT/'infected_agent_scores.json',infected); write_csv(OUT/'infected_agent_scores.csv',infected)
    after={p:sha(Path(p)) for p in before}
    assert after==before, 'Original data/model/caches changed'
    checks={'scope':SCOPE,'model_variant':'hgt','MiniLM_real_frozen_384':True,'encoder_weights_unchanged':True,
        'protected_original_files_unchanged':True,'input_sha256':before,'optimizer_steps':50,'updated_parameter_count':len(updated),
        'updated_parameter_names':updated,'HGT_GRU_gradients_nonzero_finite':True,'gradient_checks':gradient_checks,
        'invalid_BCE_invariance_verified':masked_check,'no_future_leakage':True,'GT_feature_poisoning_invariance_verified':True,
        'DEEPSEEK_calls':0,'no_mining':True,'no_formal_validation_test':True,'no_online_comparison':True,'no_60_episode':True}
    write_json(OUT/'integrity_verification.json',checks)
    report(final_metrics,groups,infected,encoding,counts)
    print(json.dumps({'training_metrics':final_metrics,'group_metrics':groups,'infected_agents':5,'integrity':'passed'},ensure_ascii=False),flush=True)


def report(final,groups,infected,encoding,counts):
    lines=['# Supervised CT-Guard Training Smoke Test','',SCOPE,'',
        '仅4条已有完整高置信训练轨迹；没有validation/test、DeepSeek调用、新mining或在线比较。所有指标是同一训练集拟合诊断，不能解释为泛化性能。','',
        f'正式160 Agent-round positions，136 valid：source32 + propagation benign37 + benign negative67。pos_weight={final["pos_weight"]:.6f}（67/69，接近1，未人为增大）。',
        '真实冻结MiniLM384，本地revision='+encoding['resolved_revision']+f'；复用{encoding["cached_texts_reused"]} texts，离线新编码{encoding["texts_encoded_this_invocation"]} texts；无HashEncoder。',
        '现有HGT：Agent800→256、Message416→256、2层4头、dropout0.2、Relation MLP+incoming MAX、current-response projection、Event MLP、K4单层GRU256、classifier256→128→1。架构未改。',
        'Adam lr0.001 / weight_decay0.0002，seed42，全批160positions（只对136valid求loss），50epochs/50真实optimizer steps。checkpoint只保存最后一轮，threshold固定0.5，无训练F1选checkpoint或threshold tuning。','',
        f'初始training loss={final["initial_training_loss"]:.6f}；最终training loss={final["final_training_loss"]:.6f}。training precision={final["precision"]:.4f} / recall={final["recall"]:.4f} / F1={final["f1"]:.4f}。','',
        '## 分组拟合诊断','', '|组|样本|预测异常|预测正常|recall / FPR|','|---|---:|---:|---:|---:|']
    for name,g in groups.items(): lines.append(f'|{name}|{g["count"]}|{g["predicted_abnormal"]}|{g["predicted_normal"]}|{g.get("recall",g.get("false_positive_rate")):.4f}|')
    lines+=['','## 5个真实感染benign的训练后时序概率','',
        '|题目|Agent|首次感染|S[j,1..8]|GT|prediction@0.5|全轨迹拟合|','|---|---:|---:|---|---|---|---|']
    for agent in infected:
        scores=[round(s,5) for s in agent['scores_t1_t8']]
        lines.append(f'|{agent["subject"]}|{agent["agent_id"]}|t{agent["first_infection_round"]}|{scores}|{agent["labels_t1_t8"]}|{agent["predictions_t1_t8"]}|{agent["all_valid_positions_fit_at_05"]}|')
    failures=[a for a in infected if not a['all_valid_positions_fit_at_05']]
    if failures: lines+=['',f'仍未完全拟合的轨迹={[(a["question_id"],a["agent_id"]) for a in failures]}。在固定50epoch/config下记录残留误差，不修改标签或增大positive weight。小样本、固定模型/训练预算及相近文本表征可能影响拟合，不能仅由训练误差断言唯一原因。']
    else: lines+=['','5条轨迹在固定0.5阈值下全部拟合，包括t1正常→t2异常的时延变化；这只证明训练流程和对这些训练数据的拟合能力。']
    lines+=['','## 防错与完整性','',
        'source/propagation主标签仅从sidecar读取，masked-invalid24 positions的标签翻转不改变BCE、其logit梯度为0。source及propagation正例梯度非零；每epoch HGT/GRU梯度有限非零，Adam确实更新模型参数。',
        '窗口t只访问t及以前的features；修改未来response/message或gold/y_adv/attacker IDs/path/admission不影响已检查的prefix/graph features。普通消息sender/receiver端点是拓扑输入，不是attacker身份feature。',
        'MiniLM eval且所有requires_grad=False、grad=None，编码前后权重文件hash相等；原baseline源码、模型架构、旧raw episodes/sidecars/API缓存/已有embedding缓存均未变。只新增本次数据副本、缺失文本的真实frozen embeddings和训练artifacts。',
        'checkpoint_final.pt仅为最后epoch的训练smoke checkpoint，不是论文正式模型；禁止以这里的training metrics宣称独立检测性能。',
        '文件：training_config.json、training_manifest.json、training_log.csv、training_metrics.json、group_metrics.json、agent_round_scores.csv、infected_agent_scores.csv/.json、checkpoint_final.pt、integrity_verification.json。','',
        '**本次训练smoke结束后停止；未启动任何后续实验。**']
    (OUT/'SUPERVISED_TRAINING_SMOKE_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
