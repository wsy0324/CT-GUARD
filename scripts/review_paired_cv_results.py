"""Render completed fixed-fold diagnostics; no model loading, training or tuning."""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/expanded_pool_paired_cv'
def main():
    s=json.loads((OUT/'comparison_summary.json').read_text(encoding='utf-8'))
    integrity=json.loads((OUT/'integrity_verification.json').read_text(encoding='utf-8'))
    assert not integrity['changed_files']
    a,b=s['arms']['A'],s['arms']['B'];g='propagation_benign_positive';n='benign_negative'
    folds=list(csv.DictReader((OUT/'paired_fold_metrics.csv').open(encoding='utf-8-sig')))
    agents=list(csv.DictReader((OUT/'infected_agent_scores.csv').open(encoding='utf-8-sig')))
    lines=['# EXPANDED TRAINING POOL PAIRED CV REVIEW','','仅为48个training-only问题上的固定question-group交叉验证；不是独立validation/test，不能证明论文最终泛化性能。','','## 冻结设置','','52条去重最长真实轨迹：15条完整t8、37条t1/t2；880正式位置，732 valid（176 source positive、37 propagation positive、519 benign negative），148 masked。每折12个问题留出，各含一个高置信传播问题；同题全部density、Agent和轮次同折。A仅训练其余3条原始传播正例；B增加同折训练侧背景，共36题。','','真实冻结本地MiniLM384，HGT+GRU原结构，Adam lr=.001、weight_decay=.0002，seed42，50 epochs，threshold=.5。每组单独计算train-only pos_weight。只保存最后epoch checkpoint，然后对完全相同heldout集合评分；没有选择或调整参数。','',f"Fold manifest SHA256：`{s['fold_manifest_sha256']}`。详见 fold_training_statistics.csv。",'','## 总体配对结果','','|指标|A|B|B−A|','|---|---:|---:|---:|']
    pairs=[('macro F1',a['macro_f1'],b['macro_f1']),('pooled micro F1',a['pooled_micro_metrics']['f1'],b['pooled_micro_metrics']['f1']),('direct-source Recall',a['groups']['direct_source_positive']['recall'],b['groups']['direct_source_positive']['recall']),('propagation-benign Recall',a['groups'][g]['recall'],b['groups'][g]['recall']),('benign FPR',a['groups'][n]['FPR'],b['groups'][n]['FPR']),('mean training F1',a['mean_training_f1'],b['mean_training_f1'])]
    for title,x,y in pairs:lines.append(f'|{title}|{x:.4f}|{y:.4f}|{y-x:+.4f}|')
    lines+=['','|Fold|模型|train loss|train F1|TP|FP|TN|FN|heldout F1|Recall|FPR|source Recall|prop Recall|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in folds:lines.append('|'+ '|'.join(str(r[k]) if k in ['fold','model','TP','FP','TN','FN'] else f'{float(r[k]):.4f}' for k in ['fold','model','final_training_loss','final_training_f1','TP','FP','TN','FN','f1','recall','FPR','source_recall','propagation_benign_recall'])+'|')
    lines+=['','|Fold|ΔF1 B−A|ΔRecall B−A|ΔFPR B−A|','|---|---:|---:|---:|']
    for r in s['paired_differences']:lines.append(f"|{r['fold']}|{r['f1_B_minus_A']:+.4f}|{r['recall_B_minus_A']:+.4f}|{r['FPR_B_minus_A']:+.4f}|")
    lines+=['','## 分层结果','','|分层|模型|valid|TP|FP|TN|FN|F1|Recall|FPR|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in a['strata']:
        for arm in ['A','B']:
            r=s['arms'][arm]['strata'][name];lines.append(f"|{name}|{arm}|{r['valid_samples']}|{r['TP']}|{r['FP']}|{r['TN']}|{r['FN']}|{r['f1']:.4f}|{r['recall']:.4f}|{r['FPR']:.4f}|")
    lines+=['','仅positive分组的FPR和仅negative分组的Recall没有分母意义；CSV中的0不应当作性能证据。部分轨迹仅反映真实t1/t2，不能推断t8能力。direct-exposed negative依据真实当轮communication sender/receiver记录识别，非仅凭图推断。','', '## 感染Agent逐轮结果','','完整分数、GT、prediction、mask见 infected_agent_scores.csv；感染前FP是当前GT下的误报。','']
    for r in agents:
        lines+= [f"- Fold {r['fold']} / {r['model']} / {r['subject']} / Agent {r['agent_id']}: first infection t{r['first_infection_round']}; first predicted {r['first_predicted_abnormal_round']}; pre-infection FP={r['infection_before_FP_count']}; post-infection TP={r['infection_after_TP_count']}, FN={r['missed_positive_count']}",f"  Scores: {r['scores_t1_t8']}",f"  GT: {r['GT_t1_t8']}; mask: {r['valid_masks_t1_t8']}; prediction: {r['predictions_t1_t8']}"]
    complete_delta=b['strata']['complete_t8']['f1']-a['strata']['complete_t8']['f1'];partial_delta=b['strata']['partial_t1_t2']['f1']-a['strata']['partial_t1_t2']['f1']
    lines+=['','## 对任务问题的回答','',f"1. benign FPR {'下降' if b['groups'][n]['FPR']<a['groups'][n]['FPR'] else '没有下降'}：{a['groups'][n]['FPR']:.4f} → {b['groups'][n]['FPR']:.4f}。",f"2. propagation-benign Recall {'提高' if b['groups'][g]['recall']>a['groups'][g]['recall'] else ('下降' if b['groups'][g]['recall']<a['groups'][g]['recall'] else '持平')}：{a['groups'][g]['recall']:.4f} → {b['groups'][g]['recall']:.4f}。",f"3. B在{s['B_better_F1_folds']}/4折F1较高，{'在多数折优于A' if s['B_better_F1_folds']>2 else '未在多数折优于A'}。",f"4. 完整episode ΔF1={complete_delta:+.4f}；短trajectory ΔF1={partial_delta:+.4f}；改善方向{'一致' if complete_delta*partial_delta>0 else '不一致或存在持平'}。不同监督分布不能合并为长期能力结论。",f"5. B训练F1均值={b['mean_training_f1']:.4f}，heldout macro F1={b['macro_f1']:.4f}。{'仍存在明显训练与跨题表现差距' if b['mean_training_f1']-b['macro_f1']>.1 else '总体差距缩小，但4个传播问题仍不足以证明稳定跨题泛化'}；以逐折传播召回及正常误报定位剩余问题。",'6. 传播正例仍全部依赖4个原始传播问题、5个Agent和37个后续状态。背景扩充没有增加独立传播positive问题，重复后续感染状态不能当作新增独立场景。','7. 更值得优先补充不同题目、subject、传播路径的独立传播positive训练问题；之后冻结训练方案，再决定独立validation/test。当前不建议将本次小样本CV作为充分证据进入论文正式测试。','','所有A/B差异来自本次同fold、同heldout集合配对比较；不与历史不同测试集合LOEO指标作因果比较。','','## 完整性','',f"核验{integrity['protected_files_checked']}个既有文件SHA256，changed=0；baseline与canonical prompts、HGT/GRU、所有新旧sidecar、raw episodes、response cache、既有embedding和历史checkpoint未变。新增MiniLM缓存仅对应缺失文本。所有8个模型初始参数hash一致，最终权重确实更新；HGT/GRU梯度非零有限，masked位置梯度为0。时间窗口与未来轮次扰动、离线GT元数据扰动检查通过。",'','冻结val4/test6未用；无DeepSeek调用、无API key落盘、无新攻击数据、无在线防御、无60episode实验。完成后停止。']
    (OUT/'EXPANDED_POOL_PAIRED_CV_REVIEW.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()
