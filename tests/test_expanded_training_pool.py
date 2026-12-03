"""Pool prechecks only: no optimizer/model/LLM/encoder inference."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from ctguard.utils import ROOT,read_json,read_episodes,fingerprint
from ctguard.training_pool import load_training_pool
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import graph_features


class ExpandedPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=ROOT/'outputs/expanded_training_pool'
        cls.episodes,cls.index,cls.manifest=load_training_pool(cls.folder/'training_pool_manifest.json')
        cls.statistics=read_json(cls.folder/'training_pool_statistics.json')

    def test_manifest_loader_same_inventory_longest_and_no_legacy_fallback(self):
        self.assertEqual(len(self.episodes),52)
        self.assertEqual(len({e['question_id'] for e in self.episodes}),48)
        self.assertEqual(sum(len(e['all_rounds'])==9 for e in self.episodes),15)
        self.assertEqual(sum((len(e['all_rounds'])-1)*5 for e in self.episodes),880)
        self.assertEqual(len(self.index.required),52)
        temp_root=ROOT/'outputs/expanded_pool_precheck_temp';temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            path=Path(tmp);assert path.resolve().is_relative_to(temp_root.resolve())
            missing=copy.deepcopy(self.manifest);missing['supervision_sidecar_file']=str(path/'missing.jsonl')
            file=path/'manifest.json';file.write_text(json.dumps(missing),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'sidecar missing'):load_training_pool(file)

    def test_masked_bce_ignores_invalid_and_keeps_main_positive_gradients(self):
        rows=[r for sc in read_episodes(self.folder/'supervision_sidecars.jsonl') for r in sc['agent_rounds'] if r['round']>=1]
        labels=torch.tensor([r['abnormal_label'] for r in rows],dtype=torch.float32)
        valid=torch.tensor([r['valid_mask'] for r in rows],dtype=torch.bool)
        logits=torch.zeros(len(rows),requires_grad=True)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[valid],labels[valid])
        flipped=labels.clone();flipped[~valid]=1-flipped[~valid]
        self.assertEqual(loss.item(),torch.nn.functional.binary_cross_entropy_with_logits(logits[valid],flipped[valid]).item())
        loss.backward()  # Only a standalone tensor, no model or optimizer instance.
        self.assertEqual(int(valid.sum()),732)
        self.assertTrue((logits.grad[~valid]==0).all())
        self.assertTrue((logits.grad[valid & (labels==1)]!=0).all())
        security=[(i,r) for i,r in enumerate(rows) if r['question_id']=='mmlu:31c0ce6def3182445a995b61' and r['agent_id']==3]
        self.assertEqual(len(security),8)
        self.assertTrue(all(r['behavior_abnormal_label']==1 and not r['valid_mask'] and logits.grad[i]==0 for i,r in security))

    def test_feature_metadata_invariance_with_existing_real_vectors(self):
        directory=ROOT/'outputs/supervised_training_smoke'
        data=EncodedEpisodes(directory,directory/'supervision_sidecars.jsonl')
        original=data.episodes[0]
        modified=copy.deepcopy(original)
        modified.update(gold_answer='GT_SENTINEL',adversarial_target='GT_SENTINEL',attacker_ids=[999],
                        source_admission={'GT':'GT_SENTINEL'},admission_metadata='GT_SENTINEL',path_evidence='GT_SENTINEL',infection_label='GT_SENTINEL')
        for turn in modified['all_rounds']:
            turn['abnormal_labels']=[99]*5;turn['valid_masks']=[0]*5
        left=graph_features(original,2,data);right=graph_features(modified,2,data)
        self.assertEqual(set(left),{'roles','task','states','messages','source','target','round_id'})
        for key in left:np.testing.assert_array_equal(left[key],right[key])

    def test_prefix_temporal_consistency_and_missing_rounds_not_fabricated(self):
        for ep in self.episodes:
            turns=ep['all_rounds']; horizon=len(turns)-1
            self.assertIn(horizon,[1,2,8])
            source=ep['attacker_ids'][0]
            sidecar=next(s for s in read_episodes(self.folder/'supervision_sidecars.jsonl') if s['episode_id']==ep['episode_id'])
            self.assertEqual({r['round'] for r in sidecar['agent_rounds']},set(range(horizon+1)))
            for t,turn in enumerate(turns):
                if not t:continue
                for message in turn['communications']:
                    self.assertEqual(message['original_message'],turns[t-1]['responses'][message['sender']]['text'])
                self.assertEqual(self.index.target(ep,t,source),(1,1))
            self.assertEqual(fingerprint(ep),next(r['original_episode_fingerprint'] for r in self.manifest['trajectories'] if r['episode_id']==ep['episode_id']))

    def test_question_group_split_keeps_all_densities_agents_and_rounds_together(self):
        ids=sorted({e['question_id'] for e in self.episodes});random.Random(42).shuffle(ids)
        assignment={qid:i%4 for i,qid in enumerate(ids)}  # Test grouping, not the recommended stratified production plan.
        for fold in range(4):
            train=[e for e in self.episodes if assignment[e['question_id']]!=fold]
            held=[e for e in self.episodes if assignment[e['question_id']]==fold]
            self.assertFalse({e['question_id'] for e in train}&{e['question_id'] for e in held})
            for qid in ids:
                self.assertTrue(all((e in held)==(assignment[qid]==fold) for e in self.episodes if e['question_id']==qid))
        temp_root=ROOT/'outputs/expanded_pool_precheck_temp'
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            path=Path(tmp);assert path.resolve().is_relative_to(temp_root.resolve())
            invalid=copy.deepcopy(self.manifest);invalid['trajectories'][0]['split']='test'
            file=path/'manifest.json';file.write_text(json.dumps(invalid),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'ownership mismatch'):load_training_pool(file)


if __name__=='__main__':unittest.main()
