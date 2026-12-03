"""M3 ablation: source/propagation softmax with optional answer transition."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from .hgt import HGTCTGuard
from .model import mlp
from .answer_transition import ANSWER_TRANSITION_DIM


class DisentangledCTGuard(HGTCTGuard):
    def __init__(self,use_answer_transition=False,**kwargs):
        super().__init__(**kwargs)
        h=self.hidden_dim;dropout=kwargs['dropout'];self.use_answer_transition=use_answer_transition
        self.classifier=mlp(h,3,kwargs.get('classifier_hidden',128),dropout)
        if use_answer_transition:
            self.answer_projection=mlp(ANSWER_TRANSITION_DIM,h,h,dropout)
            self.answer_gate=nn.Linear(3*h,h)
            self.event=mlp(4*h,h,h,dropout)

    def forward(self,batch):
        graph_cache,event_cache,sequences={},{},[]
        for events in batch['graphs']:
            sequence=[]
            for event in events:
                graph_key,agent=id(event['graph']),event['agent']
                if graph_key not in graph_cache:graph_cache[graph_key]=self.encode_graph(event['graph'])
                key=graph_key,agent
                if key not in event_cache:
                    nodes,pooled=graph_cache[graph_key]
                    output=torch.as_tensor(event['output'],dtype=torch.float32,device=nodes['Agent'].device)
                    own=self.output_projection(output)
                    pieces=[nodes['Agent'][agent],pooled[agent],own]
                    if self.use_answer_transition:
                        signals=torch.as_tensor(event['answer_transition'],dtype=torch.float32,device=own.device)
                        transition=self.answer_projection(signals)
                        gate=torch.sigmoid(self.answer_gate(torch.cat(pieces)))
                        pieces.append(gate*transition)
                    event_cache[key]=self.event(torch.cat(pieces))
                sequence.append(event_cache[key])
            sequences.append(torch.stack(sequence))
        padded=nn.utils.rnn.pad_sequence(sequences,batch_first=True)
        packed=pack_padded_sequence(padded,batch['lengths'].cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.temporal(packed)
        return self.classifier(hidden[0])


def probabilities(logits):
    probs=logits.softmax(-1)
    # Frozen decision rule: mutually exclusive three-class model; abnormal is
    # source OR propagation probability. No learned fusion or heldout tuning.
    return {'benign':probs[:,0],'source':probs[:,1],'propagation':probs[:,2],
            'anomaly':probs[:,1]+probs[:,2]}
