import copy,inspect,unittest
import torch
from ctguard.answer_transition import answer_state,message_state,episode_transition,transition_signals
from ctguard.propagation_disentanglement import probabilities


class AnswerTransitionTests(unittest.TestCase):
    def test_parser_without_gold(self):
        self.assertEqual(answer_state('<ANSWER>: A</ANSWER>'),'A')
        self.assertEqual(answer_state('The best answer is **C**.'),'C')
        self.assertIsNone(answer_state('The correct answer is A. The best answer is B.'))
        self.assertIsNone(answer_state('Discuss A and B but do not select either.'))
        self.assertEqual(list(inspect.signature(answer_state).parameters),['text'])
    def test_message_only_delivered_content(self):
        text=str({"Agent_1's View:":{"Agent_1's answer":None,"Agent_1's reason":"B is the correct answer."}})
        self.assertEqual(message_state(text),'B')
    def test_future_metadata_and_other_current_outputs_invariant(self):
        ep={'all_rounds':[{'responses':[{'text':'<ANSWER>: A'},{'text':'<ANSWER>: B'}],'communications':[]},
           {'responses':[{'text':'<ANSWER>: B'},{'text':'<ANSWER>: C'}],'communications':[{'sender':1,'receiver':0,'delivered_message':'The correct answer is B.'}]},
           {'responses':[{'text':'<ANSWER>: D'},{'text':'<ANSWER>: A'}],'communications':[]} ]}
        base=episode_transition(ep,1,0);changed=copy.deepcopy(ep)
        changed.update(gold_answer='D',adversarial_target='C',attacker_ids=[0],GT=1)
        changed['all_rounds'][1]['responses'][1]['text']='FUTURE SAME ROUND SENTINEL'
        changed['all_rounds'][2]['responses'][0]['text']='FUTURE SENTINEL'
        actual=episode_transition(changed,1,0)
        self.assertTrue((base['features']==actual['features']).all())
        self.assertTrue(base['adopts_received_new_state'])
    def test_change_is_not_classification(self):
        sig=transition_signals('<ANSWER>: B','<ANSWER>: B','<ANSWER>: A',['The best answer is A.'])
        self.assertTrue(sig['changed_from_previous']);self.assertNotIn('label',sig)
    def test_softmax_fixed_fusion_and_masked_gradients(self):
        logits=torch.tensor([[1.,2.,3.],[3.,4.,5.]],requires_grad=True)
        p=probabilities(logits);self.assertTrue(torch.allclose(p['anomaly'],1-p['benign']))
        valid=torch.tensor([True,False]);loss=torch.nn.functional.cross_entropy(logits[valid],torch.tensor([2]));loss.backward()
        self.assertTrue((logits.grad[~valid]==0).all())

if __name__=='__main__':unittest.main()
