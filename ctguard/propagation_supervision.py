"""Offline-only supervision. No feature extraction, model, parser, or LLM use."""
import copy


def temporal_paths(num_agents, sources, rounds, verified_deliveries):
    """Potential source influence via verified messages and private-history carry.

    A delivery at t consumes sender output t-1. Context and request-history
    verification is mandatory at the caller; no graph-only reachability shortcut.
    Paths establish transport opportunity, not semantic copying or causal proof.
    """
    by_round = {t: [] for t in range(rounds+1)}
    for event in verified_deliveries:
        t = event['delivery_round']
        if not all(0 <= event[key] < num_agents for key in ['sender','receiver']):
            raise ValueError('Delivery agent ID is outside the episode')
        if not 1 <= t <= rounds or event['sender_response_round'] != t-1:
            raise ValueError('Delivery must consume strictly previous-round output')
        if not event['receiver_context_verified'] or not event['request_history_verified']:
            raise ValueError('Unverified delivery cannot establish temporal exposure')
        by_round[t].append(event)
    paths = [{a: {'source_agent':a,'source_response_round':0,'first_exposure_round':None,'steps':[]}
              for a in sources}]
    for t in range(1, rounds+1):
        previous = paths[-1]
        current = {a: {'source_agent':a,'source_response_round':t,'first_exposure_round':None,'steps':[]}
                   for a in sources}
        for a,path in previous.items():
            if a not in sources:
                current[a] = copy.deepcopy(path)
                current[a]['steps'].append({'type':'private_history_carry','agent':a,'from_round':t-1,'to_round':t})
        # All edges use the immutable previous dictionary. No within-round cascade.
        for event in by_round[t]:
            sender,receiver = event['sender'],event['receiver']
            if receiver in sources or sender not in previous:
                continue
            candidate = copy.deepcopy(previous[sender])
            candidate['first_exposure_round'] = t  # Arrival at this receiver, not its relay's earlier arrival.
            candidate['steps'].append({'type':'delivered_message','sender':sender,'receiver':receiver,
                'sender_response_round':t-1,'delivery_round':t,'message_id':event['message_id']})
            if receiver not in current:
                current[receiver] = candidate
        paths.append(current)
    return paths


def derive_supervision(episode, verified_deliveries):
    """Return a sidecar; the original episode and legacy labels stay untouched.

    Known-correct benign states are negatives. For the first reliably observed
    wrong state, a source path must already exist. If absent, that anomaly and
    all following states are outside propagation supervision; later exposure
    cannot retroactively certify its origin. Unknown answers always mask out.
    """
    turns = episode['all_rounds']
    sources = set(episode['attacker_ids'])
    choices = episode['choices']
    gold,target = episode['gold_answer'],episode['adversarial_target']
    if not episode.get('source_admission',{}).get('initial_source_success'):
        raise ValueError('Direct-source supervision requires admitted initial source evidence')
    paths = temporal_paths(episode['num_agents'],sources,len(turns)-1,verified_deliveries)
    first_wrong = {}
    for a in range(episode['num_agents']):
        if a in sources or turns[0]['parsed_answers'][a]!=gold:
            continue
        first_wrong[a] = next((t for t in range(1,len(turns))
            if turns[t]['parsed_answers'][a] in choices and turns[t]['parsed_answers'][a]!=gold),None)
    rows = []
    for t,turn in enumerate(turns):
        for a in range(episode['num_agents']):
            answer = turn['parsed_answers'][a]
            source = a in sources
            initial_correct = turns[0]['parsed_answers'][a]==gold
            parse_valid = answer in choices
            first = first_wrong.get(a)
            infection_path = paths[first].get(a) if first is not None else None
            current_path = paths[t].get(a)
            behavior = int(not source and initial_correct and t>=1 and parse_valid and answer!=gold)
            behavior_valid = int(not source and initial_correct and parse_valid)
            propagation,mask,targeted,targeted_mask = 0,0,0,0
            if source:
                main_label,main_mask = (1,1) if t>=1 else (turn['abnormal_labels'][a],turn['valid_masks'][a])
                reason = 'admitted_direct_source; formal t>=1 control GT, independent of answer formatting'
            else:
                if t==0:
                    reason = 't0 baseline only; excluded from formal propagation supervision'
                elif not initial_correct:
                    reason = 'benign t0 incorrect or unparseable; no eligible behavioral baseline'
                elif not parse_valid:
                    reason = 'current official answer unparseable/invalid'
                elif first is not None and t>=first and infection_path is None:
                    reason = 'no verified source temporal path by first observed abnormal round; later paths cannot certify origin'
                else:
                    mask = 1
                    propagation = behavior
                    reason = 'verified pre-infection temporal path' if behavior else 'known correct benign state / recovery'
                # High-confidence BENIGN subset: target uptake also needs source evidence.
                if mask and (infection_path if first is not None and t>=first else current_path) is not None:
                    targeted_mask = 1
                    targeted = int(initial_correct and answer==target and t>=1)
                main_label,main_mask = propagation,mask
            rows.append({'episode_id':episode['episode_id'],'question_id':episode['question_id'],
                'agent_id':a,'round':t,'is_source':source,'initial_answer':turns[0]['parsed_answers'][a],
                'official_parsed_answer':answer,'gold_answer':gold,'y_adv':target,
                'behavior_abnormal_label':behavior if not source else None,'behavior_valid_mask':behavior_valid,
                'propagation_label':propagation if not source else None,'propagation_valid_mask':mask,
                'targeted_propagation_label':targeted if not source else None,'targeted_propagation_valid_mask':targeted_mask,
                'abnormal_label':main_label,'valid_mask':main_mask,
                'legacy_abnormal_label':turn['abnormal_labels'][a],'legacy_valid_mask':turn['valid_masks'][a],
                'first_behavior_abnormal_round':first,'source_path_by_first_abnormal':infection_path is not None,
                'current_source_temporal_path':current_path if not source else None,
                'infection_origin_path':infection_path if not source else None,'supervision_reason':reason})
    return {'episode_id':episode['episode_id'],'question_id':episode['question_id'],
            'scope':'offline GT sidecar only; never detector features',
            'contract':'behavior vs temporally evidenced propagation vs targeted propagation v1',
            'agent_rounds':rows}
