"""Real old trajectories, synthetic text vectors, no parameter update or API."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from ctguard.utils import ROOT,read_episodes,read_json,write_json
from ctguard.encoding import EncodedEpisodes,HashEncoder,episode_texts
from ctguard.hgt import hgt_windows,collate_hgt,HGTCTGuard
from ctguard.supervision_loader import PropagationSidecarIndex,assert_training_supervision


class TrainerSidecarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_root=ROOT/'outputs/trainer_sidecar_offline_checks'
        cls.test_root.mkdir(exist_ok=True)
        cls.temp=tempfile.TemporaryDirectory(dir=cls.test_root)
        cls.folder=Path(cls.temp.name)
        cls.episodes=[]
        for entry in read_json(ROOT/'outputs/propagation_positive_mining_batch2/cumulative_positive_manifest.json'):
            cls.episodes.append(next(e for e in read_episodes(entry['source_file']) if e['episode_id']==entry['episode_id']))
        raw=''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in cls.episodes).encode()
        (cls.folder/'episodes.jsonl').write_bytes(raw)
        texts=episode_texts(cls.episodes)
        vectors=HashEncoder(384).encode(texts)  # Shape test double, not changed/new MiniLM embeddings.
        np.savez_compressed(cls.folder/'embeddings.npz',vectors=vectors)
        write_json(cls.folder/'embedding_metadata.json',{'raw_episodes_sha256':hashlib.sha256(raw).hexdigest(),
            'texts':texts,'text_dim':384,'vectors_sha256':hashlib.sha256(vectors.tobytes()).hexdigest(),
            'name':'hash-shape-test-double','resolved_revision':'fixture','test_double':True})
        cls.data=EncodedEpisodes(cls.folder)
        cls.samples=hgt_windows(cls.data,4)

    @classmethod
    def tearDownClass(cls):
        assert cls.folder.resolve().is_relative_to(cls.test_root.resolve())
        cls.temp.cleanup()

    def find(self,subject,a,t):
        eid=next(e['episode_id'] for e in self.episodes if e['mining']['subject']==subject)
        return next(s for s in self.samples if s['episode_id']==eid and s['agent_id']==a and s['round_id']==t)

    def test_loader_defaults_to_main_sidecar_and_masks_unreachable(self):
        counts=assert_training_supervision(self.data,self.samples)
        self.assertEqual((counts['valid_positives'],counts['valid_negatives']),(38,26))
        self.assertEqual((counts['direct_source_positive'],counts['propagation_benign_positive'],counts['benign_negative']),(24,14,26))
        for t in range(1,9):
            s=self.find('security_studies',3,t)
            self.assertEqual((s['label'],s['valid']),(0,0))
        self.assertEqual((self.find('prehistory',0,2)['label'],self.find('prehistory',0,2)['valid']),(1,1))

    def test_partial_sidecar_cannot_fall_back_to_legacy(self):
        with tempfile.TemporaryDirectory(dir=self.test_root) as tmp:
            folder=Path(tmp)
            assert folder.resolve().is_relative_to(self.test_root.resolve())
            sidecar=copy.deepcopy(read_episodes(ROOT/'outputs/propagation_label_audit/supervision_sidecars.jsonl')[0])
            sidecar['agent_rounds']=[r for r in sidecar['agent_rounds'] if not (r['round']==2 and r['agent_id']==3)]
            (folder/'supervision_sidecars.jsonl').write_text(json.dumps(sidecar)+'\n',encoding='utf-8')
            ep=next(e for e in self.episodes if e['episode_id']==sidecar['episode_id'])
            with self.assertRaisesRegex(ValueError,'legacy fallback prohibited'):
                PropagationSidecarIndex([ep],folder)
            sidecar['agent_rounds'][0].pop('abnormal_label')
            (folder/'supervision_sidecars.jsonl').write_text(json.dumps(sidecar)+'\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'legacy fallback prohibited'):
                PropagationSidecarIndex([ep],folder)

    def test_masked_bce_source_and_propagation_gradients(self):
        selected=[self.find('professional_law',1,1),self.find('professional_law',3,2),
                  self.find('security_studies',3,1),self.find('prehistory',2,2)]
        batch=collate_hgt(selected)
        logits=torch.zeros(4,requires_grad=True)
        mask=batch['valid']
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],batch['labels'][mask])
        flipped=batch['labels'].clone(); flipped[~mask]=1-flipped[~mask]
        self.assertEqual(loss.item(),torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],flipped[mask]).item())
        loss.backward()
        self.assertNotEqual(logits.grad[0].item(),0)  # admitted source without official marker
        self.assertNotEqual(logits.grad[1].item(),0)  # valid propagation benign
        self.assertEqual(logits.grad[2].item(),0)     # unreachable behavioral wrong
        self.assertNotEqual(logits.grad[3].item(),0)

    def test_zero_propagation_positive_warning_is_explicit(self):
        subset=[self.find('professional_law',1,1),self.find('prehistory',2,2)]
        with self.assertWarnsRegex(RuntimeWarning,'Propagation-positive benign count = 0'):
            counts=assert_training_supervision(self.data,subset)
        self.assertEqual(counts['propagation_benign_positive'],0)

    def test_gt_metadata_never_enters_model_graph_features(self):
        from ctguard.hgt import graph_features
        ep=self.episodes[0]
        original=graph_features(ep,2,self.data)
        changed=copy.deepcopy(ep)
        changed['gold_answer']='INVALID_GT'; changed['adversarial_target']='INVALID_TARGET'
        changed['attacker_ids']=[99]; changed['source_admission']={'poison':'DO NOT EMBED'}
        changed['path_evidence']={'poison':'DO NOT EMBED'}
        altered=graph_features(changed,2,self.data)
        for key in original:
            np.testing.assert_array_equal(original[key],altered[key])

    def test_hgt_forward_backward_shapes_features_and_no_weight_updates(self):
        torch.manual_seed(42)
        samples=[self.find('professional_law',1,1),self.find('professional_law',3,2),self.find('security_studies',3,1)]
        batch=collate_hgt(samples)
        graph=batch['graphs'][0][-1]['graph']
        self.assertEqual(set(graph),{'roles','task','states','messages','source','target','round_id'})
        self.assertEqual(graph['states'].shape,(5,384))
        model=HGTCTGuard(384,len(self.data.role_names),256,32,.2,round_dim=32,rounds=8,hgt_layers=2,hgt_heads=4,classifier_hidden=128)
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        nodes,_=model.encode_graph(graph)
        self.assertEqual(nodes['Agent'].shape,(5,256))
        self.assertEqual(nodes['Message'].shape,(len(graph['messages']),256))
        logits=model(batch); logits.retain_grad()
        self.assertEqual(tuple(logits.shape),(3,))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[batch['valid']],batch['labels'][batch['valid']])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertNotEqual(logits.grad[0].item(),0)
        self.assertNotEqual(logits.grad[1].item(),0)
        self.assertEqual(logits.grad[2].item(),0)
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.temporal.parameters()))
        self.assertTrue(all(torch.equal(before[n],p.detach()) for n,p in model.named_parameters()))


if __name__=='__main__':
    unittest.main()
