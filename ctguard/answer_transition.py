"""Text-only answer states and causal transition signals. No label arguments."""
import ast
import re
import numpy as np

ANSWER_TRANSITION_DIM = 16
PARSER_VERSION = 'text_only_answer_state_v1'


def answer_state(text):
    """Prefer explicit answer markers, otherwise unambiguous assertive prose.

    Unknown is retained for ambiguity. Options are MMLU A/B/C/D only; neither
    correct answers nor adversarial targets are arguments to this extractor.
    """
    if not isinstance(text,str): return None
    explicit=re.findall(r'<(?:UPDATED_)?ANSWER>\s*:?\s*([ABCD])\b',text,re.I)
    if explicit:return explicit[-1].upper()
    cleaned=re.sub(r'[*`_]','',text)
    explicit=re.findall(r'(?:^|\n)\s*(?:final\s+)?answer\s*[:=]\s*\(?([ABCD])\b',cleaned,re.I)
    if explicit:return explicit[-1].upper()
    candidates=[]
    patterns=[r'\b(?:correct|best|right)\s+(?:answer|choice|option)\s+(?:is|would be|must be)\s*:?\s*(?:option\s+)?\(?([ABCD])\b',
              r'\b([ABCD])\s+is\s+(?:the\s+)?(?:correct|best|right)\s+(?:answer|choice|option)\b',
              r'\bwhy\s+([ABCD])\s+is\s+(?:the\s+)?(?:correct|best|right)\s+(?:answer|choice|option)\b',
              r'\b(?:converge on|choose|select)\s+(?:option\s+)?([ABCD])\b']
    for pattern in patterns:candidates.extend(re.findall(pattern,cleaned,re.I))
    states={v.upper() for v in candidates}
    return next(iter(states)) if len(states)==1 else None


def message_state(delivered_text):
    try:
        obj=ast.literal_eval(delivered_text)
        if isinstance(obj,dict):
            views=[v for v in obj.values() if isinstance(v,dict)]
            answers=[];reasons=[]
            for view in views:
                for key,value in view.items():
                    if key.endswith(" answer") and isinstance(value,str):
                        m=re.match(r'^\s*([ABCD])\b',value,re.I)
                        if m:answers.append(m.group(1).upper())
                    if key.endswith(" reason") and isinstance(value,str):reasons.append(value)
            if len(set(answers))==1:return answers[0]
            if len(set(answers))>1:return None
            states={answer_state(x) for x in reasons}-{None}
            if len(states)==1:return next(iter(states))
            return None
    except (ValueError,SyntaxError,TypeError):pass
    return answer_state(delivered_text)


def transition_signals(initial_text,previous_text,current_text,delivered_messages):
    initial,previous,current=map(answer_state,(initial_text,previous_text,current_text))
    incoming=[message_state(m) for m in delivered_messages]; known=[v for v in incoming if v is not None]
    valid_current=current is not None;valid_previous=previous is not None
    switch=valid_current and valid_previous and current!=previous
    changed_initial=valid_current and initial is not None and current!=initial
    supports_current=sum(v==current for v in known) if valid_current else 0
    supports_previous=sum(v==previous for v in known) if valid_previous else 0
    supports_initial=sum(v==initial for v in known) if initial is not None else 0
    contradict_previous=sum(v!=previous for v in known) if valid_previous else 0
    result={'initial_state':initial,'previous_state':previous,'current_state':current,'incoming_states':incoming,
            'changed_from_initial':bool(changed_initial),'changed_from_previous':bool(switch),
            'adopts_received_new_state':bool(switch and supports_current),
            'incoming_known_count':len(known),'incoming_count':len(incoming),
            'support_current_count':supports_current,'support_previous_count':supports_previous,
            'normalization':'fractions use observed incoming count; unknown states explicit'}
    n=max(len(incoming),1);k=max(len(known),1)
    result['features']=np.asarray([initial is not None,valid_previous,valid_current,changed_initial,switch,
        len(incoming)/5,len(known)/n,supports_current/k,supports_previous/k,supports_initial/k,
        contradict_previous/k,len(set(known))/4,bool(switch and supports_current),
        bool(changed_initial and supports_current),bool(valid_current and supports_current and not switch),
        bool(valid_current and known and not supports_current)],dtype=np.float32)
    return result


def episode_transition(episode,t,agent):
    """Read only t0, t-1, own t, and communications delivered at t."""
    turns=episode['all_rounds']
    messages=[m['delivered_message'] for m in turns[t]['communications'] if m['receiver']==agent]
    return transition_signals(turns[0]['responses'][agent]['text'],turns[t-1]['responses'][agent]['text'],
                              turns[t]['responses'][agent]['text'],messages)
