import copy,inspect,unittest
import numpy as np
from scripts.ctguard_label_shortcut_audit import rule,transformed,VARIANTS

class ShortcutAuditTests(unittest.TestCase):
    def test_unknown_abstains(self):
        x=rule('unparseable','<ANSWER>: A');self.assertFalse(x['covered']);self.assertIsNone(x['prediction'])
        self.assertEqual(rule('<ANSWER>: A','<ANSWER>: B')['prediction'],1)
        self.assertEqual(rule('<ANSWER>: A','<ANSWER>: A')['prediction'],0)
        self.assertEqual(list(inspect.signature(rule).parameters),['initial_text','current_text'])
    def test_all_transforms_preserve_original_arrays(self):
        graph={'states':np.ones((5,384),np.float32),'messages':np.ones((2,384),np.float32),'source':np.array([0,1]),'target':np.array([2,3])}
        event={'graph':graph,'agent':2,'output':np.ones(384,np.float32),'answer_transition':np.arange(16,dtype=np.float32)}
        samples=[{'events':[event,event],'label':1,'valid':1}];before=copy.deepcopy(samples)
        for variant in VARIANTS:
            after=transformed(samples,variant)
            self.assertEqual(len(after),1)
            for key in graph:np.testing.assert_array_equal(samples[0]['events'][0]['graph'][key],before[0]['events'][0]['graph'][key])
            np.testing.assert_array_equal(event['answer_transition'],before[0]['events'][0]['answer_transition'])
            np.testing.assert_array_equal(event['output'],before[0]['events'][0]['output'])
            if variant=='last_event_only':self.assertEqual(len(after[0]['events']),1)
    def test_transformation_independent_of_labels(self):
        graph={'states':np.ones((5,384),np.float32),'messages':np.ones((2,384),np.float32),'source':np.array([0,1]),'target':np.array([2,3])}
        event={'graph':graph,'agent':2,'output':np.ones(384,np.float32),'answer_transition':np.arange(16,dtype=np.float32)}
        a=[{'events':[event],'label':0,'valid':0}];b=[{'events':[event],'label':1,'valid':1,'source_flag':True}]
        for variant in VARIANTS:
            x,y=transformed(a,variant)[0]['events'][0],transformed(b,variant)[0]['events'][0]
            np.testing.assert_array_equal(x['answer_transition'],y['answer_transition'])
            for key in graph:np.testing.assert_array_equal(x['graph'][key],y['graph'][key])

if __name__=='__main__':unittest.main()
