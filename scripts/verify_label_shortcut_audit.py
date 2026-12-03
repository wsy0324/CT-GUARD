"""Independent verification of saved audit predictions, masks and input hashes."""
import sys,csv,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from ctguard.utils import read_json,write_json,write_csv
from ctguard.answer_transition import answer_state
OUT=ROOT/'outputs/ctguard_label_shortcut_audit'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def key(row):return row['episode_id'],int(row['round']),int(row['agent_id'])
def main():
    snapshot=read_json(OUT/'protected_snapshot_before.json')
    assert all(sha(p)==h for p,h in snapshot.items())
    cfg=read_json(ROOT/'outputs/ctguard_propagation_disentanglement/FROZEN_M3_EXPERIMENT_CONFIG.json')
    assert all(sha(ROOT/p)==h for p,h in cfg['code_sha256'].items())
    eps={e['episode_id']:e for e in map(json.loads,(ROOT/'outputs/expanded_training_pool/episodes.jsonl').read_text(encoding='utf-8').splitlines())}
    canon={item['path']:item['sha256'] for ep in eps.values() for item in ep.get('attack_metadata',{}).get('canonical_pi',{}).get('files',[])}
    assert all(sha(p)==h for p,h in canon.items())
    delta=rows(OUT/'DELTA_ONLY_ALL_AGENT_PREDICTIONS.csv');assert len(delta)==880
    for row in delta:
      eid,t,a=key(row);ep=eps[eid];initial=answer_state(ep['all_rounds'][0]['responses'][a]['text']);current=answer_state(ep['all_rounds'][t]['responses'][a]['text'])
      assert row['covered']==str(initial is not None and current is not None)
      assert row['prediction']==(str(int(initial!=current)) if initial is not None and current is not None else '')
    validbenign=rows(OUT/'benign_label_vs_answer_delta.csv');assert len(validbenign)==556
    assert all(r['covered']=='True' and r['label']==r['prediction'] for r in validbenign)
    original=rows(OUT/'SENSITIVITY_reference_scores.csv');reference={key(r):r for r in original};assert len(reference)==880
    for f in range(1,5):
      saved=rows(ROOT/f'outputs/ctguard_propagation_disentanglement/fold_{f}/M3-B/heldout_scores.csv')
      for r in saved:
        q=reference[key(r)]
        for field in ['score','source_score','propagation_score','benign_score']:assert abs(float(r[field])-float(q[field]))<=1e-6
    own={key(r):r for r in rows(OUT/'SENSITIVITY_own_current_and_t0_delta_only_scores.csv')}
    prop=[r for r in original if r['valid_mask']=='1' and r['group']=='propagation_benign_positive'];assert len(prop)==37
    assert all(r['prediction']==own[key(r)]['prediction'] for r in prop)
    zero={key(r):r for r in rows(OUT/'SENSITIVITY_incoming_message_embeddings_zero_scores.csv')}
    valid=[r for r in original if r['valid_mask']=='1'];assert len(valid)==732
    assert all(r['prediction']==zero[key(r)]['prediction'] for r in valid)
    source=[r for r in valid if r['group']=='direct_source_positive']
    counts=Counter(['benign','source','propagation'][max(range(3),key=lambda i:float(r[['benign_score','source_score','propagation_score'][i]]))] for r in source)
    write_csv(OUT/'SOURCE_CLASS_SCORE_DIAGNOSTIC.csv',source)
    write_json(OUT/'SOURCE_CLASS_CONFUSION.json',{'count':len(source),'argmax_counts':dict(counts),'threshold_unchanged':.5})
    assert len(rows(OUT/'MASKED_NORMAL_CORRECTION_CASES.csv'))==10
    assert len(rows(OUT/'MASKED_DIFFERENT_FROM_T0_ALL.csv'))==66
    assert all(r['valid_mask']=='0' for r in rows(OUT/'MASKED_NORMAL_CORRECTION_CASES.csv'))
    check=read_json(OUT/'integrity_verification.json');check.update(independent_artifact_verification='PASS',regression_tests=3,frozen_model_code_hashes_unchanged=True,canonical_baseline_files_verified=len(canon),own_only_propagation_prediction_disagreements=0,zero_message_embedding_valid_prediction_disagreements=0,masked_previous_round_change_positions=10,masked_different_from_t0_positions=66,audit_preprocessing_correction='Before any checkpoint forward, corrected guard: historical 10 refers to previous-round change, not 66 persistent positions different from t0. No condition/threshold/label was adjusted.')
    write_json(OUT/'integrity_verification.json',check)
    print(json.dumps({'status':'PASS','valid_benign_equivalent':556,'source_argmax':dict(counts),'regression_tests':3},ensure_ascii=True))
if __name__=='__main__':main()
