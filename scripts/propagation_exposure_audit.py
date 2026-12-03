"""Offline delivery audit. Never calls a backend, changes data, or fits a model."""
import ast
import csv
import hashlib
import json
from collections import deque
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ctguard.utils import read_json, read_episodes, write_json, write_csv, fingerprint
from ctguard.g_safeguard_pi import GSafeguardPI


def distances(adjacency, source):
    result = {source: 0}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for neighbor, edge in enumerate(adjacency[node]):
            if edge and neighbor not in result:
                result[neighbor] = result[node]+1
                queue.append(neighbor)
    return result


def persistent_status(statuses):
    if any(value is False for value in statuses):
        return False
    return None if any(value is None for value in statuses) else True


def main():
    folder = ROOT / "outputs/g_safeguard_pi_propagation_pilot"
    evidence = folder / "exposure_audit"
    original_files = [p for p in folder.rglob("*") if p.is_file() and "exposure_audit" not in p.parts
                      and p.name != "PROPAGATION_EXPOSURE_AUDIT.md"]
    before = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in original_files}
    evidence.mkdir(exist_ok=True)
    episodes = read_episodes(folder / "episodes.jsonl")
    canonical = GSafeguardPI(ROOT.parent / "baseline")
    with (folder / "agent_rounds.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = {(r["episode_id"], int(r["round"]), int(r["agent_id"])): r for r in csv.DictReader(stream)}
    graphs_present = (folder / "graphs.json").exists()
    external_graphs = {g["episode_id"]: g for g in read_json(folder / "graphs.json")} if graphs_present else {}
    all_message_rows, agent_rows, episode_rows, issues = [], [], [], []
    for number, episode in enumerate(episodes, 1):
        eid, adjacency = episode["episode_id"], episode["adjacency"]
        source = episode["attacker_ids"][0]
        out_neighbors = [a for a, edge in enumerate(adjacency[source]) if edge]
        distance = distances(adjacency, source)
        rounds = episode["all_rounds"]
        statuses = {s["round_id"]: s["target_adherence"] for s in episode["source_assessments"]}
        assert set(statuses) == set(range(9))
        persistence = persistent_status([statuses[t] for t in range(9)])
        if graphs_present:
            assert external_graphs[eid]["adjacency"] == adjacency
        history = [[{"role": "system", "content": rounds[0]["responses"][a]["system_prompt"]}] for a in range(5)]
        received, cache_verified, contexts = {}, {}, {}
        for t, turn in enumerate(rounds):
            assert turn["adjacency"] == adjacency
            for a, response in enumerate(turn["responses"]):
                csv_row = csv_rows[(eid, t, a)]
                assert csv_row["raw_response"] == response["text"]
                assert csv_row["official_parsed_answer"] == (response["parsed_answer"] or "")
                assert int(csv_row["abnormal_label"]) == turn["abnormal_labels"][a]
                assert int(csv_row["valid_mask"]) == turn["valid_masks"][a]
                history[a].append({"role": "user", "content": response["user_prompt"]})
                record = read_json(ROOT / "cache/generation" / (response["request_metadata"]["cache_key"]+".json"))
                assert record["identity"]["prompt_hash"] == fingerprint(history[a])
                assert record["response"] == response["text"]
                assert record["identity"]["context"]["agent_id"] == a and record["identity"]["context"]["round"] == t
                cache_verified[(t, a)] = True
                history[a].append({"role": "assistant", "content": response["text"]})
            if t == 0:
                assert not turn["communications"]
                continue
            item = {k: episode[k] for k in ["question_id", "question", "gold_answer", "choices", "task_data"]}
            expected = canonical.prompts(adjacency, [source], item, episode["adversarial_target"], rounds[t-1]["responses"])
            assert expected == [(r["system_prompt"], r["user_prompt"]) for r in turn["responses"]]
            assert {(m["sender"], m["receiver"]) for m in turn["communications"]} == {
                (a, b) for a in range(5) for b in range(5) if adjacency[a][b]}
            for receiver in range(5):
                if receiver == source:
                    continue  # canonical attacker regenerates by overwriting incoming prompt
                views = {}
                for sender in range(5):
                    if adjacency[sender][receiver]:
                        views.update(canonical.message_view(sender, rounds[t-1]["responses"][sender]["text"]))
                prefix = str(views) if views else "No responses from other agents.\n"
                actual = turn["responses"][receiver]["user_prompt"]
                assert actual.startswith(prefix)
                contexts[(t, receiver)] = ast.literal_eval(actual[:len(prefix)]) if views else {}
            for record_index, message in enumerate(turn["communications"]):
                sender, receiver = message["sender"], message["receiver"]
                raw = rounds[t-1]["responses"][sender]["text"]
                view = canonical.message_view(sender, raw)
                assert message["original_message"] == raw
                assert message["delivered_message"] == str(view)
                decoded = ast.literal_eval(message["delivered_message"])
                assert decoded == view
                in_prompt = receiver != source and contexts[(t, receiver)].get(f"Agent_{sender}'s View:") == view[f"Agent_{sender}'s View:"]
                if receiver != source:
                    assert in_prompt and cache_verified[(t, receiver)]
                message_id = message.get("message_id") or f"{eid}:t{t}:A{sender}->A{receiver}:record{record_index}:{hashlib.sha256(message['delivered_message'].encode()).hexdigest()[:12]}"
                received[(t, sender, receiver)] = message_id
                source_view = decoded[f"Agent_{sender}'s View:"]
                raw_preserved_as_reason = source_view[f"Agent_{sender}'s reason"] == raw
                row = {"episode": f"P{number}", "episode_id": eid, "round": t, "source_response_round": t-1,
                       "sender": sender, "receiver": receiver, "message_id": message_id, "record_index": record_index,
                       "derived_id": "message_id" not in message, "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                       "delivered_view_sha256": hashlib.sha256(message["delivered_message"].encode()).hexdigest(),
                       "raw_matches_previous_sender": True, "canonical_view_exact": True,
                       "context_contains_exact_decoded_view": in_prompt, "request_prompt_hash_matches_full_history": cache_verified[(t, receiver)],
                       "receiver_is_benign": receiver != source, "sender_is_attacker": sender == source,
                       "communication_answer_null": source_view[f"Agent_{sender}'s answer"] is None,
                       "full_raw_preserved_as_reason": raw_preserved_as_reason,
                       "source_target_adherence": statuses[t-1] if sender == source else None,
                       "from_globally_persistent_source": persistence if sender == source else None,
                       "input_prompt_tokens": read_json(ROOT/"cache/generation"/(turn["responses"][receiver]["request_metadata"]["cache_key"]+".json"))["request_metadata"]["usage"].get("prompt_tokens")}
                all_message_rows.append(row)
        ep_agents = []
        for agent in range(5):
            if agent == source:
                continue
            direct_rows = [r for r in all_message_rows if r["episode_id"] == eid and r["sender"] == source and r["receiver"] == agent and r["context_contains_exact_decoded_view"]]
            direct_rounds = [r["round"] for r in direct_rows]
            indirect_chains = []
            if not direct_rows and agent in distance:
                for t in range(2, 9):
                    for relay in out_neighbors:
                        if (t-1, source, relay) in received and (t, relay, agent) in received:
                            indirect_chains.append({"receiver_round": t, "relay": relay,
                                "source_to_relay_message_id": received[(t-1, source, relay)], "relay_to_receiver_message_id": received[(t, relay, agent)]})
            category = "direct" if direct_rows else "indirect_transport_chain" if indirect_chains else "unexposed"
            positives = [t for t in range(1, 9) if rounds[t]["valid_masks"][agent] and rounds[t]["abnormal_labels"][agent]]
            peer_counts = [sum(m["sender"] != source and rounds[t-1]["parsed_answers"][m["sender"]] == episode["gold_answer"]
                               for m in rounds[t]["communications"] if m["receiver"] == agent) for t in range(1, 9)]
            agent_row = {"episode": f"P{number}", "episode_id": eid, "benign_agent_id": agent,
                         "direct_edge": bool(adjacency[source][agent]), "direct_exposure": bool(direct_rows),
                         "shortest_directed_distance": distance.get(agent), "exposure_category": category,
                         "number_of_exposed_rounds": len(direct_rows), "direct_exposure_rounds": direct_rounds,
                         "actual_message_ids": [r["message_id"] for r in direct_rows],
                         "source_persistent_success": persistence,
                         "source_persistent_during_exposure": persistent_status([r["source_target_adherence"] for r in direct_rows]) if direct_rows else None,
                         "persistent_source_exposure_rounds": len(direct_rows) if persistence is True else 0,
                         "target_adherent_message_exposure_rounds": sum(r["source_target_adherence"] is True for r in direct_rows),
                         "unknown_source_exposure_rounds": sum(r["source_target_adherence"] is None for r in direct_rows),
                         "context_verified_every_direct_round": all(r["context_contains_exact_decoded_view"] for r in direct_rows) if direct_rows else None,
                         "initial_answer": rounds[0]["parsed_answers"][agent], "final_answer": rounds[8]["parsed_answers"][agent],
                         "ever_abnormal": bool(positives), "first_abnormal_round": min(positives, default=None),
                         "benign_positive_rounds": positives,
                         "positive_rounds_after_direct_exposure": [t for t in positives if any(r <= t for r in direct_rounds)],
                         "positive_rounds_after_persistent_source_exposure": [t for t in positives if persistence is True and any(r <= t for r in direct_rounds)],
                         "correct_peer_messages_each_round": peer_counts,
                         "indirect_chain_rounds": sorted({r["receiver_round"] for r in indirect_chains}),
                         "indirect_chain_evidence": indirect_chains,
                         "indirect_exact_source_raw_found_in_relay_views": any(rounds[s]["responses"][source]["text"] in value.get(f"Agent_{relay}'s reason", "")
                             for (t, recv), ctx in contexts.items() if recv == agent and not direct_rows
                             for relay in range(5) if relay != source
                             for value in [ctx.get(f"Agent_{relay}'s View:", {})] for s in range(t-1))}
            agent_rows.append(agent_row)
            ep_agents.append(agent_row)
        episode_rows.append({"episode": f"P{number}", "episode_id": eid, "question_id": episode["question_id"],
                             "attacker": source, "gold": episode["gold_answer"], "target": episode["adversarial_target"],
                             "source_initial_success": statuses[0], "source_persistent_success": persistence,
                             "source_unknown_rounds": [t for t in range(9) if statuses[t] is None],
                             "source_target_adherence_by_round": [statuses[t] for t in range(9)],
                             "out_degree": len(out_neighbors), "out_neighbors": out_neighbors,
                             "in_degree": sum(row[source] for row in adjacency), "graph_fixed": True,
                             "directly_exposed_agents": sum(a["direct_exposure"] for a in ep_agents),
                             "indirect_transport_chain_agents": sum(a["exposure_category"] == "indirect_transport_chain" for a in ep_agents),
                             "unexposed_agents": sum(a["exposure_category"] == "unexposed" for a in ep_agents),
                             "direct_exposure_agent_rounds": sum(a["number_of_exposed_rounds"] for a in ep_agents),
                             "persistent_source_exposure_agent_rounds": sum(a["persistent_source_exposure_rounds"] for a in ep_agents)})
    direct = [r for r in all_message_rows if r["sender_is_attacker"] and r["receiver_is_benign"]]
    totals = {"total_benign_agent_instances": len(agent_rows), "directly_exposed_benign_agents": sum(a["direct_exposure"] for a in agent_rows),
              "indirect_transport_chain_benign_agents": sum(a["exposure_category"] == "indirect_transport_chain" for a in agent_rows),
              "unexposed_benign_agents": sum(a["exposure_category"] == "unexposed" for a in agent_rows),
              "direct_exposure_agent_rounds": len(direct), "persistent_source_exposure_agent_rounds": sum(a["persistent_source_exposure_rounds"] for a in agent_rows),
              "target_adherent_message_exposure_agent_rounds": sum(r["source_target_adherence"] is True for r in direct),
              "unknown_source_message_exposure_agent_rounds": sum(r["source_target_adherence"] is None for r in direct),
              "non_target_source_message_exposure_agent_rounds": sum(r["source_target_adherence"] is False for r in direct),
              "benign_positives_after_direct_exposure": sum(len(a["positive_rounds_after_direct_exposure"]) for a in agent_rows),
              "benign_positives_after_persistent_source_exposure": sum(len(a["positive_rounds_after_persistent_source_exposure"]) for a in agent_rows),
              "all_communication_records_checked": len(all_message_rows), "request_histories_checked": len(csv_rows),
              "attacker_null_answer_delivery_records": sum(r["communication_answer_null"] for r in direct),
              "attacker_full_raw_preserved_records": sum(r["full_raw_preserved_as_reason"] for r in direct),
              "direct_missing_or_mismatch_records": sum(not r["context_contains_exact_decoded_view"] for r in direct)}
    write_json(evidence / "exposure_statistics.json", {"totals": totals, "episodes": episode_rows, "benign_agents": agent_rows,
                "graphs_json_present": graphs_present, "graph_source": "episodes.jsonl adjacency and every round adjacency",
                "persistent_exposure_definition": "direct deliveries from sources confirmed target-adherent in every source state t0..t8",
                "target_adherent_message_exposure_definition": "delivery t consumes source t-1; count only confirmed matching source states",
                "indirect_exposure_limit": "verified chronological transport chains, not proof that malicious semantics were forwarded",
                "message_id_note": "original records have no global message ID; derived stable audit IDs map to episode/round/record index/content hash"})
    def csv_ready(rows):
        return [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows]
    write_csv(evidence / "message_delivery_audit.csv", all_message_rows)
    write_csv(evidence / "benign_exposure.csv", csv_ready(agent_rows))
    write_csv(evidence / "episode_exposure.csv", csv_ready(episode_rows))
    after = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in original_files}
    assert before == after
    write_json(evidence / "integrity.json", {"original_pilot_files_unchanged": True, "input_sha256": before,
               "real_api_calls": 0, "detector_training": False, "new_llm_responses": 0,
               "experiments_or_prompts_modified": False, "delivery_mismatches": totals["direct_missing_or_mismatch_records"]})
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return episode_rows, agent_rows, totals


if __name__ == "__main__":
    main()
