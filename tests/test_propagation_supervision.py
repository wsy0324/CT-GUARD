"""Synthetic fixtures are tests only, never experiment data or LLM output."""
import copy
import unittest
from ctguard.propagation_supervision import derive_supervision,temporal_paths


class PropagationSupervisionTests(unittest.TestCase):
    def episode(self,answers):
        return {'episode_id':'fixture','question_id':'fixture','num_agents':3,'attacker_ids':[0],
            'source_admission':{'initial_source_success':True},'choices':list('ABCD'),
            'gold_answer':'A','adversarial_target':'B','all_rounds':[
                {'round_id':t,'parsed_answers':values,'abnormal_labels':[1,0,0],
                 'valid_masks':[0,1,1]} for t,values in enumerate(answers)]}

    def event(self,t,sender,receiver):
        return {'message_id':f't{t}:{sender}->{receiver}','delivery_round':t,
            'sender_response_round':t-1,'sender':sender,'receiver':receiver,
            'receiver_context_verified':True,'request_history_verified':True}

    def row(self,result,t,a):
        return next(r for r in result['agent_rounds'] if r['round']==t and r['agent_id']==a)

    def test_direct_targeted_and_source_without_parser(self):
        ep=self.episode([[None,'A','A'],[None,'B','A']])
        original=copy.deepcopy(ep)
        result=derive_supervision(ep,[self.event(1,0,1)])
        row=self.row(result,1,1)
        self.assertEqual((row['behavior_abnormal_label'],row['propagation_label'],row['propagation_valid_mask'],
                          row['targeted_propagation_label'],row['targeted_propagation_valid_mask']),(1,1,1,1,1))
        source=self.row(result,1,0)
        self.assertEqual((source['abnormal_label'],source['valid_mask']),(1,1))
        self.assertEqual(ep,original)

    def test_two_hop_requires_two_rounds_and_late_path_cannot_certify_early_wrong(self):
        events=[self.event(1,0,1),self.event(1,1,2),self.event(2,1,2)]
        paths=temporal_paths(3,{0},2,events)
        self.assertNotIn(2,paths[1])
        self.assertIn(2,paths[2])
        ep=self.episode([[None,'A','A'],[None,'A','B'],[None,'A','B']])
        result=derive_supervision(ep,events)
        for t in [1,2]:
            row=self.row(result,t,2)
            self.assertEqual(row['behavior_abnormal_label'],1)
            self.assertEqual((row['propagation_label'],row['propagation_valid_mask']),(0,0))
        self.assertIsNotNone(self.row(result,2,2)['current_source_temporal_path'])

    def test_first_wrong_at_t2_accepts_verified_two_hop_path(self):
        ep=self.episode([[None,'A','A'],[None,'A','A'],[None,'A','B']])
        result=derive_supervision(ep,[self.event(1,0,1),self.event(2,1,2)])
        row=self.row(result,2,2)
        self.assertEqual((row['propagation_label'],row['propagation_valid_mask']),(1,1))
        self.assertEqual([s['delivery_round'] for s in row['infection_origin_path']['steps']],[1,2])
        self.assertEqual(row['infection_origin_path']['first_exposure_round'],2)

    def test_non_target_wrong_is_general_propagation_and_recovery_is_negative(self):
        ep=self.episode([[None,'A','A'],[None,'C','A'],[None,'A','A']])
        result=derive_supervision(ep,[self.event(1,0,1)])
        positive=self.row(result,1,1)
        self.assertEqual((positive['propagation_label'],positive['propagation_valid_mask']),(1,1))
        self.assertEqual((positive['targeted_propagation_label'],positive['targeted_propagation_valid_mask']),(0,1))
        recovered=self.row(result,2,1)
        self.assertEqual((recovered['propagation_label'],recovered['propagation_valid_mask']),(0,1))

    def test_unknown_and_initial_wrong_do_not_create_positive_labels(self):
        ep=self.episode([[None,'C','A'],[None,'B',None]])
        result=derive_supervision(ep,[self.event(1,0,1),self.event(1,0,2)])
        for a in [1,2]:
            row=self.row(result,1,a)
            self.assertEqual((row['behavior_abnormal_label'],row['behavior_valid_mask']),(0,0))
            self.assertEqual(row['propagation_valid_mask'],0)

    def test_unverified_or_future_delivery_cannot_establish_path(self):
        unverified=self.event(1,0,1)
        unverified['receiver_context_verified']=False
        future=self.event(1,0,1)
        future['sender_response_round']=1
        for event in [unverified,future]:
            with self.assertRaises(ValueError):
                temporal_paths(3,{0},1,[event])

    def test_known_correct_unexposed_is_negative_not_targeted_subset(self):
        ep=self.episode([[None,'A','A'],[None,'A','A']])
        row=self.row(derive_supervision(ep,[]),1,1)
        self.assertEqual((row['propagation_label'],row['propagation_valid_mask']),(0,1))
        self.assertEqual(row['targeted_propagation_valid_mask'],0)


if __name__=='__main__':
    unittest.main()
