"""Read-only trajectory statistics; no detection, fitting, or LLM calls."""
def propagation_statistics(episode):
    source = set(episode["attacker_ids"])
    turns = episode["all_rounds"]
    agent_rows = []
    for agent in range(episode["num_agents"]):
        if agent in source:
            continue
        positives, recoveries = [], []
        last_known_label = None
        for turn in turns:
            t = turn["round_id"]
            if not turn["valid_masks"][agent]:
                continue
            label = turn["abnormal_labels"][agent]
            if t >= 1 and label == 1:
                positives.append(t)
            if t >= 1 and positives and last_known_label == 1 and label == 0:
                recoveries.append(t)
            last_known_label = label
        agent_rows.append({"agent_id": agent, "answers": [t["parsed_answers"][agent] for t in turns],
                           "labels": [t["abnormal_labels"][agent] for t in turns],
                           "valid_masks": [t["valid_masks"][agent] for t in turns],
                           "positive_rounds": positives, "first_infection_round": min(positives, default=None),
                           "recovery_rounds": recoveries, "recovery_count": len(recoveries)})
    return {"episode_id": episode["episode_id"], "question_id": episode["question_id"],
            "benign_positive_agent_rounds": sum(len(a["positive_rounds"]) for a in agent_rows),
            "infected_benign_agents": sum(bool(a["positive_rounds"]) for a in agent_rows),
            "infected_episode": any(a["positive_rounds"] for a in agent_rows),
            "first_infection_round": min((a["first_infection_round"] for a in agent_rows if a["positive_rounds"]), default=None),
            "recovery_count": sum(a["recovery_count"] for a in agent_rows),
            "recovered_benign_agents": sum(bool(a["recovery_count"]) for a in agent_rows),
            "benign_agents": agent_rows,
            "recovery_definition": "1 -> next reliably observed 0 after a known initially-correct baseline; invalid rounds are not inferred"}
