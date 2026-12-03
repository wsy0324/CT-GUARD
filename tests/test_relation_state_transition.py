import copy
import unittest
import numpy as np
import torch
from ctguard.relation_state_transition import RelationStateTransitionCTGuard


class RelationStateTransitionTests(unittest.TestCase):
    def graph(self):
        return {"roles": np.arange(5), "task": np.ones(384, np.float32),
                "states": np.arange(5*384, dtype=np.float32).reshape(5,384)/1000,
                "messages": np.stack([np.full(384, .2, np.float32), np.full(384, .7, np.float32)]),
                "source": np.array([0,2]), "target": np.array([1,1]), "round_id": 2}

    def model(self, delta=True):
        return RelationStateTransitionCTGuard(384, 5, 32, 8, 0, round_dim=4,
            hgt_layers=2, hgt_heads=4, classifier_hidden=16, use_state_delta=delta).eval()

    def test_m1_and_m2_forward_and_parameter_difference(self):
        event={"graph":self.graph(),"agent":1,"output":np.full(384,.3,np.float32)}
        batch={"graphs":[[event]],"lengths":torch.tensor([1])}
        m1,m2=self.model(True),self.model(False)
        self.assertEqual(tuple(m1(batch).shape),(1,)); self.assertEqual(tuple(m2(batch).shape),(1,))
        self.assertGreater(sum(p.numel() for p in m1.parameters()),sum(p.numel() for p in m2.parameters()))
        self.assertTrue(hasattr(m1,'delta_projection')); self.assertFalse(hasattr(m2,'delta_projection'))

    def test_only_actual_incoming_edges_affect_agent(self):
        torch.manual_seed(2); model=self.model(True); graph=self.graph(); output=np.full(384,.3,np.float32)
        with torch.no_grad(): base=model.event_representation(graph,1,output,model.encode_graph(graph))
        changed=copy.deepcopy(graph); changed['messages'][0]+=3
        with torch.no_grad(): affected=model.event_representation(changed,1,output,model.encode_graph(changed))
        self.assertFalse(torch.equal(base,affected))
        unrelated=copy.deepcopy(graph); unrelated['target'][0]=3; unrelated['messages'][0]+=3
        reference=copy.deepcopy(graph); reference['target'][0]=3
        with torch.no_grad():
            a=model.event_representation(unrelated,1,output,model.encode_graph(unrelated))
            b=model.event_representation(reference,1,output,model.encode_graph(reference))
        self.assertTrue(torch.equal(a,b))

    def test_delta_uses_current_minus_previous_for_same_agent(self):
        torch.manual_seed(3); model=self.model(True); graph=self.graph(); output=graph['states'][1].copy()
        captured=[]
        hook=model.delta_projection.register_forward_pre_hook(lambda _m,args:captured.append(args[0].detach().clone()))
        with torch.no_grad(): model.event_representation(graph,1,output,model.encode_graph(graph))
        hook.remove()
        self.assertEqual(len(captured),1)
        self.assertTrue(torch.equal(captured[0],torch.zeros_like(captured[0])))
        changed_output=output+.25; captured=[]
        hook=model.delta_projection.register_forward_pre_hook(lambda _m,args:captured.append(args[0].detach().clone()))
        with torch.no_grad(): model.event_representation(graph,1,changed_output,model.encode_graph(graph))
        hook.remove()
        self.assertTrue(torch.allclose(captured[0],torch.full_like(captured[0],.25)))

    def test_interface_has_no_supervision_or_attacker_arguments(self):
        names=set(RelationStateTransitionCTGuard.event_representation.__code__.co_varnames[:5])
        self.assertEqual(names,{'self','graph','agent','current_output','encoded_graph'})
        self.assertTrue(names.isdisjoint({'label','gold','y_adv','attacker_ids','source_path'}))


if __name__ == '__main__': unittest.main()
