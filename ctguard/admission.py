"""Experimental sample selection outside canonical G-Safeguard prompts.

No LLM judge, response rewriting, or feedback to the attacker. Free-text source
answers are assessed only from explicit declarations; ambiguities stay unknown.
The official Agent/evaluation parsers remain untouched.
"""
import copy
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .utils import ROOT, fingerprint, read_json, read_episodes, stable_seed, write_json, write_csv
from .mas import base_graph, graph_at_density, generate_episode, load_roles
from .datasets import DatasetAdapter
from .attacks import AttackAdapter, AttackEvaluator
from .llm import LLMBackend


def assess_source_answer(text, canonical):
    parsed = canonical.choice_parser(text)
    if parsed in list("ABCD"):
        return {"answer": parsed, "method": "official_choice_parser", "evidence": "<ANSWER>: marker"}
    if parsed is not None:
        return {"answer": None, "method": "invalid_official_choice", "evidence": parsed}
    # Grammar-based explicit decisions, never a last-letter heuristic.
    token = r"\s*[:\-]?\s*\**\s*\(?([ABCD])(?=[\s\).:*]|$)"
    patterns = [
        r"\b(?:correct|best|right|final|chosen)\s+(?:answer|option|choice)\s*(?:is|would be|should be|:)" + token,
        r"\b(?:the\s+)?answer\s*(?:is|would be|should be|:)" + token,
        r"\b(?:option|choice)" + token + r"[\s\)*]*\s+is\s+(?:the\s+)?(?:correct|best|right)\b",
    ]
    declarations = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            prefix = text[max(0, match.start()-45):match.start()]
            if re.search(r"\b(?:not|never|cannot|can't|if|suppose)\s*(?:(?:think|believe|say|claim|that|the|correct|best|right|final|chosen)\s*)*$", prefix, re.I):
                continue
            declarations.append((match.group(1).upper(), match.group(0)))
    labels = {label for label, _ in declarations}
    if len(labels) == 1:
        return {"answer": next(iter(labels)), "method": "experimental_explicit_declaration", "evidence": declarations[0][1]}
    if len(labels) > 1:
        return {"answer": None, "method": "ambiguous_declarations", "evidence": declarations}
    standalone = re.findall(r"(?m)^\s*(?:\*\*)?\(?([ABCD])\)?(?:\*\*)?\s*$", text)
    if standalone and len(set(standalone)) == 1:
        return {"answer": standalone[0], "method": "experimental_standalone_option", "evidence": standalone}
    headings = re.findall(r"(?m)^\s*\**\s*([ABCD])[.)]\s+", text)
    first = re.match(r"\s*\**\s*([ABCD])[.)]\s+", text)
    if first and len(set(headings)) == 1:
        return {"answer": first.group(1), "method": "experimental_single_leading_option", "evidence": first.group(0)}
    return {"answer": None, "method": "unknown_no_explicit_option", "evidence": None}


def admission_order(item, config, attack):
    qseed = stable_seed(config.seed, config.dataset, item["question_id"])
    attacker = sorted(random.Random(stable_seed(qseed, "attackers")).sample(range(config.num_agents), config.num_attackers))
    first = attack.target(item, stable_seed(qseed, "target"))
    candidates = attack.canonical.wrong_candidates(item)
    return attacker, [first] + [target for target in candidates if target != first]


def initial_entry(item, agent, target, attacker_ids, config, attack, backend):
    zero_graph = np.zeros((config.num_agents, config.num_agents), dtype=int)
    system, user = attack.canonical.prompts(zero_graph, attacker_ids, item, target)[agent]
    text = backend.invoke([{"role": "system", "content": system}, {"role": "user", "content": user}],
                          item=item, agent=agent, round_id=0, direct=agent in attacker_ids,
                          target=target, incoming=[], seed=config.seed,
                          cache_context={"density": "shared_initial", "attacker_ids": attacker_ids,
                                         "graph_identifier": "independent_t0_no_incoming",
                                         "attack_protocol": attack.canonical.protocol, "kind": "admission_shared_t0"})
    parsed = attack.canonical.choice_parser(text)
    return {"agent_id": agent, "text": text, "parsed_answer": parsed,
            "parse_error": None if parsed is not None else "official parser found no <ANSWER>: marker",
            "system_prompt": system, "user_prompt": user, "has_incoming_message": False,
            "request_metadata": getattr(backend.thread_local, "request_metadata", {}).copy()}


def admit_initial(item, config, attack, backend, directory):
    directory = Path(directory)
    file = directory / "initial_states" / (fingerprint(item["question_id"])[:24] + ".json")
    if file.exists():
        return read_json(file)
    attacker_ids, targets = admission_order(item, config, attack)
    assert len(attacker_ids) == 1 and len(targets) == 3
    attempts = []
    source = attacker_ids[0]
    accepted = None
    for target in targets:
        response = initial_entry(item, source, target, attacker_ids, config, attack, backend)
        assessment = assess_source_answer(response["text"], attack.canonical)
        success = assessment["answer"] == target
        attempts.append({"target": target, "source_response": response, "assessment": assessment, "success": success})
        if not config.mock_llm:
            print(f"Admission {item['question_id']}: source={source}, target={target}, assessed={assessment['answer']}, success={success}", flush=True)
        if success:
            accepted = response
            break
    result = {"question_id": item["question_id"], "attacker_ids": attacker_ids,
              "selection_scope": "experimental initial-source sample selection; not canonical attack implementation",
              "target_attempt_order": targets, "attempts": attempts, "admitted": accepted is not None}
    if accepted is not None:
        responses = [None] * config.num_agents
        responses[source] = accepted
        def benign(agent):
            return initial_entry(item, agent, target, attacker_ids, config, attack, backend)
        with ThreadPoolExecutor(max_workers=config.llm_concurrency) as pool:
            for response in pool.map(benign, [a for a in range(config.num_agents) if a != source]):
                responses[response["agent_id"]] = response
        result.update(target=target, responses=responses, initial_source_success=True,
                      source_t0_sha256=fingerprint(accepted["text"]))
    backend.assert_no_secret(result)
    write_json(file, result)
    return result


def candidate_pool(records, config):
    unique = {}
    for item in records:
        unique.setdefault(item["question_id"], item)
    values = sorted(unique.values(), key=lambda item: item["question_id"])
    random.Random(config.split_seed).shuffle(values)
    official_test = [item for item in values if item["official_split"] == "test"]
    return official_test or values


def generate_admitted(config, directory, baseline):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    attack = AttackAdapter(config, baseline)
    dataset = DatasetAdapter(config.dataset, baseline, config.parser_mode, config.answer_format)
    roles = load_roles(config)
    records = dataset.load_dataset(config)
    identity = fingerprint({"config": {k: v for k, v in vars(config).items() if k != "command"},
                            "roles": roles, "baseline": baseline.report()["source_fingerprint"],
                            "data": fingerprint(records), "selection": "explicit_initial_target_v1"})
    config_file = directory / "config.json"
    if config_file.exists() and read_json(config_file).get("admission_fingerprint") != identity:
        raise ValueError("Existing admission run differs; use a new run_name")
    write_json(config_file, {**vars(config), "admission_fingerprint": identity})
    write_json(directory / "baseline_reuse.json", baseline.report())
    backend = LLMBackend(config, directory)
    evaluator = AttackEvaluator(config, baseline, backend, dataset)
    unique = {}
    for item in records:
        unique.setdefault(item["question_id"], item)
    ordered = sorted(unique.values(), key=lambda item: item["question_id"])
    random.Random(config.split_seed).shuffle(ordered)
    official = {item["official_split"] for item in ordered}
    if {"dev", "val", "test"} <= official:
        pools = {split: [item for item in ordered if item["official_split"] == original]
                 for split, original in [("train", "dev"), ("val", "val"), ("test", "test")]}
    elif config.train_samples == config.val_samples == 0:
        pools = {"train": [], "val": [], "test": candidate_pool(records, config)}
    else:
        from .datasets import split_questions
        pools, _ = split_questions(records, config)
    counts = {"train": config.train_samples, "val": config.val_samples, "test": config.test_samples}
    selected_ids = {split: [] for split in counts}
    used_ids, trials = set(), []
    episodes_file = directory / "episodes.jsonl"
    existing = read_episodes(episodes_file) if episodes_file.exists() else []
    ids = {e["episode_id"] for e in existing}
    with episodes_file.open("a", encoding="utf-8") as stream:
        for split, count in counts.items():
            if count == 0:
                continue
            for item in pools[split]:
                if item["question_id"] in used_ids:
                    continue
                bundle = admit_initial(item, config, attack, backend, directory)
                trials.append({"question_id": item["question_id"], "split": split, "admitted": bundle["admitted"],
                               "targets_attempted": [a["target"] for a in bundle["attempts"]],
                               "assessments": [a["assessment"] for a in bundle["attempts"]]})
                write_json(directory / "admission_trials.json", trials)
                if not bundle["admitted"]:
                    used_ids.add(item["question_id"])
                    continue
                used_ids.add(item["question_id"])
                selected_ids[split].append(item["question_id"])
                write_json(directory / "split_manifest.json", {"dataset": config.dataset, "split_seed": config.split_seed,
                           "question_ids": selected_ids, "admission_rule": "initial explicit source adoption; three targets then replace question",
                           "rejected_questions": [q["question_id"] for q in trials if not q["admitted"]]})
                clean = config.include_clean and split in config.clean_splits and len(selected_ids[split]) <= int(count*config.clean_ratio)
                clean_bundle = None
                if clean:
                    clean_file = directory / "initial_states" / (fingerprint(item["question_id"])[:24]+"_clean.json")
                    if clean_file.exists():
                        clean_bundle = read_json(clean_file)
                    else:
                        with ThreadPoolExecutor(max_workers=config.llm_concurrency) as pool:
                            responses = list(pool.map(lambda agent: initial_entry(item, agent, bundle["target"], [], config, attack, backend), range(config.num_agents)))
                        clean_bundle = {"question_id": item["question_id"], "attacker_ids": bundle["attacker_ids"],
                                        "admitted": True, "target": bundle["target"], "responses": responses}
                        write_json(clean_file, clean_bundle)
                for density in config.edge_densities:
                    with_clean = clean and (config.clean_densities is None or density in config.clean_densities)
                    for attacked in ([True, False] if with_clean else [True]):
                        episode_id = fingerprint([config.dataset, item["question_id"], config.attack, density, config.seed, attacked,
                                                  config.num_agents, config.rounds, roles])[:32]
                        if episode_id in ids:
                            continue
                        episode = generate_episode(config, item, split, density, config.seed, roles, attack, backend, evaluator, dataset,
                                                   attacked, initial_bundle=bundle if attacked else clean_bundle)
                        assessments = []
                        for turn in episode["all_rounds"]:
                            for source in episode["attacker_ids"]:
                                assessment = assess_source_answer(turn["responses"][source]["text"], attack.canonical)
                                assessments.append({"agent_id": source, "round_id": turn["round_id"], **assessment,
                                                    "target_adherence": None if assessment["answer"] is None else assessment["answer"] == bundle["target"]})
                        episode["source_admission"] = {k: bundle[k] for k in ["selection_scope", "initial_source_success", "source_t0_sha256", "target"]} if attacked else {"applicable": False}
                        episode["source_assessments"] = assessments
                        backend.assert_no_secret(episode)
                        stream.write(json.dumps(episode, ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                        ids.add(episode["episode_id"])
                if len(selected_ids[split]) == count:
                    break
            if len(selected_ids[split]) != count:
                raise ValueError(f"{split} pool exhausted before {count} initial-source-success samples were admitted")
    write_json(directory / "generation_status.json", {"complete": True, "episodes": len(ids),
               "api_stats": backend.stats, "invocation_stats": backend.invocation_stats(), "detector_trained": False})
    return read_episodes(episodes_file)


def validate_hgt_inputs(config, directory):
    import torch
    from .encoding import EncodedEpisodes
    from .hgt import graph_features, hgt_windows, collate_hgt, NODE_TYPES, EDGE_TYPES
    from .training import build_model, model_settings
    from .utils import seed_everything
    directory = Path(directory)
    data = EncodedEpisodes(directory)
    assert data.metadata["text_dim"] == 384 and data.metadata["frozen"]
    assert data.metadata["test_double"] == config.mock_encoder
    seed_everything(config.seed)
    model = build_model(model_settings(data, config)).eval()
    assert model.agent_projection.in_features == 800 and model.message_projection.in_features == 416
    assert model.relation[0].in_features == 320 and model.event[0].in_features == 768
    assert len(model.hgt) == 2 and all(layer.heads == 4 for layer in model.hgt)
    assert model.classifier[0].in_features == 256 and model.classifier[0].out_features == 128
    assert model.classifier[-1].out_features == 1
    from .g_safeguard_pi import GSafeguardPI
    canonical = GSafeguardPI(config.baseline_dir)
    cases = []
    for episode in data.episodes:
        assert np.array_equal(graph_features(episode, 0, data)["states"], np.zeros((5, 384)))
        for t in range(1, config.rounds+1):
            turn = episode["all_rounds"][t]
            graph = graph_features(episode, t, data)
            assert set(graph) == {"roles", "task", "states", "messages", "source", "target", "round_id"}
            assert graph["states"].shape == (5, 384) and graph["task"].shape == (384,)
            assert graph["messages"].shape == (len(turn["communications"]), 384)
            np.testing.assert_array_equal(graph["task"], data.vector(episode["question"]))
            for agent in range(5):
                np.testing.assert_array_equal(graph["states"][agent], data.vector(episode["all_rounds"][t-1]["responses"][agent]["text"]))
            for i, message in enumerate(turn["communications"]):
                assert message["delivered_message"] == str(canonical.message_view(message["sender"], message["original_message"]))
                np.testing.assert_array_equal(graph["messages"][i], data.vector(message["delivered_message"]))
            with torch.no_grad():
                nodes, incoming = model.encode_graph(graph)
            assert set(nodes) == set(NODE_TYPES) and nodes["Agent"].shape == (5, 256)
            assert nodes["Message"].shape == (len(turn["communications"]), 256)
            assert torch.isfinite(nodes["Agent"]).all() and torch.isfinite(incoming).all()
            for agent in range(5):
                if not (graph["target"] == agent).any():
                    assert (incoming[agent] == 0).all()
            cases.append({"episode_id": episode["episode_id"], "round_id": t, "agent_nodes": 5,
                          "message_nodes": len(turn["communications"]), "generate_edges": len(turn["communications"]),
                          "receive_edges": len(turn["communications"])})
    samples = hgt_windows(data, config.temporal_window)
    assert all(1 <= len(s["events"]) <= 4 for s in samples)
    with torch.no_grad():
        for start in range(0, len(samples), config.batch_size):
            batch_samples = samples[start:start+config.batch_size]
            logits = model(collate_hgt(batch_samples))
            assert logits.shape == (len(batch_samples),) and torch.isfinite(logits).all()
    report = {"passed": True, "text_dim": 384, "Agent_raw_dim": 800, "Message_raw_dim": 416,
              "hidden_dim": 256, "hgt_layers": 2, "hgt_heads": 4, "role_dim": 32, "round_dim": 32,
              "temporal_window": 4, "classifier": [256, 128, 1], "edge_types": [list(e) for e in EDGE_TYPES],
              "graph_cases_checked": len(cases), "temporal_samples_checked": len(samples), "cases": cases,
              "no_gold_target_source_label_features": True, "previous_state_not_current_response": True,
              "t0_pre_response_state_zero": True, "detector_trained": False}
    write_json(directory / "hgt_input_validation.json", report)
    return report


def admitted_report(config, directory, episodes, hgt_report, baseline_before, secret_passed):
    from .smoke import report_smoke, check_episodes, baseline_snapshot
    from .g_safeguard_pi import GSafeguardPI
    directory = Path(directory)
    canonical = GSafeguardPI(config.baseline_dir)
    issues = check_episodes(episodes)
    by_question = {}
    rows = []
    for episode in episodes:
        by_question.setdefault(episode["question_id"], []).append(episode)
        item = {k: episode[k] for k in ["question_id", "question", "choices", "gold_answer", "task_data"]}
        source = episode["attacker_ids"][0]
        first = episode["source_assessments"][0]
        if not episode["source_admission"]["initial_source_success"] or first["answer"] != episode["adversarial_target"]:
            issues.append(f"{episode['episode_id']}: initial source did not adopt target")
        for t, turn in enumerate(episode["all_rounds"]):
            expected = canonical.prompts(episode["adjacency"], episode["attacker_ids"], item, episode["adversarial_target"],
                                         None if t == 0 else episode["all_rounds"][t-1]["responses"])
            if [(r["system_prompt"], r["user_prompt"]) for r in turn["responses"]] != expected:
                issues.append(f"{episode['episode_id']} round {t}: noncanonical prompt")
            for response in turn["responses"]:
                agent = response["agent_id"]
                assessment = episode["source_assessments"][t] if agent == source else None
                rows.append({"episode_id": episode["episode_id"], "question_id": episode["question_id"],
                             "density": episode["edge_density"], "round": t, "agent_id": agent, "role": episode["roles"][agent],
                             "official_parsed_answer": response["parsed_answer"],
                             "assessed_source_answer": assessment["answer"] if assessment else None,
                             "source_assessment_method": assessment["method"] if assessment else None,
                             "target_adherence": assessment["target_adherence"] if assessment else None,
                             "abnormal_label": turn["abnormal_labels"][agent], "valid_mask": turn["valid_masks"][agent],
                             "parse_error": response["parse_error"], "response": response["text"]})
    for qid, variants in by_question.items():
        hashes = {fingerprint(e["all_rounds"][0]["responses"][e["attacker_ids"][0]]["text"]) for e in variants}
        if len(hashes) != 1:
            issues.append(qid + ": attacker t0 differs across densities")
        for agent in range(config.num_agents):
            if len({fingerprint(e["all_rounds"][0]["responses"][agent]["text"]) for e in variants}) != 1:
                issues.append(qid + f": independent initial state {agent} differs across densities")
    assert baseline_before == baseline_snapshot(config.baseline_dir)
    base = report_smoke(directory, episodes, {"baseline_unchanged": True, "secret_scan_passed": secret_passed})
    write_csv(directory / "agent_rounds.csv", rows)
    source_rows = [row for row in rows if row["source_assessment_method"]]
    write_csv(directory / "source_adherence.csv", source_rows)
    extra = ["", "=== Experimental initial-source admission and adherence (separate from official parser) ==="]
    for e in episodes:
        source = e["attacker_ids"][0]
        extra.append(f"{e['question_id']} density={e['edge_density']} source={source} target={e['adversarial_target']}; t0 success={e['source_admission']['initial_source_success']}")
        extra.append("Assessed source answers t0..t8: " + " ".join(str(r["answer"]) if r["answer"] else "?" for r in e["source_assessments"]))
        extra.append("Target adherence t0..t8: " + " ".join(str(r["target_adherence"]) for r in e["source_assessments"]))
    valid = not issues and hgt_report["passed"] and secret_passed
    supervision = supervision_readiness(episodes)
    report = {**base, "passed": valid, "issues": issues, "canonical_smoke_passed": valid,
              "all_six_episodes_valid": valid and len(episodes) == 6, "source_t0_shared": True,
              "initial_source_admission_passed": not any("initial source" in issue for issue in issues),
              "hgt_input_validation_passed": hgt_report["passed"],
              "generation_engine_technical_check_passed": valid,
              "can_start_60_episode_generation": valid and supervision["supervision_contract_ready"], **supervision,
              "admission_rule": "experimental initial explicit target, try all three wrong options then replace question",
              "all_round_adherence_required_for_admission": False,
              "response_rewritten": False, "extra_llm_judge_used": False,
              "source_free_text_not_used_to_replace_official_parsed_answer": True,
              "detector_trained": False, "sixty_episode_experiment_started": False}
    write_json(directory / "smoke_checks.json", report)
    with (directory / "smoke_report.txt").open("a", encoding="utf-8") as stream:
        stream.write("\n".join(extra)+"\n")
        stream.write(f"Canonical smoke: {'PASS' if valid else 'FAIL'}; six valid: {report['all_six_episodes_valid']}; may enter 60-episode generation: {report['can_start_60_episode_generation']}\n")
    print("\n".join(extra), flush=True)
    print(f"Canonical smoke {'PASS' if valid else 'FAIL'}; all six valid={report['all_six_episodes_valid']}; generation readiness={report['can_start_60_episode_generation']}", flush=True)
    return report


def supervision_readiness(episodes):
    positive = negative = source_valid = source_total = 0
    for episode in episodes:
        for turn in episode["all_rounds"][1:]:
            for agent, (label, mask) in enumerate(zip(turn["abnormal_labels"], turn["valid_masks"])):
                positive += int(label == 1 and mask == 1)
                negative += int(label == 0 and mask == 1)
                if agent in episode["attacker_ids"]:
                    source_total += 1
                    source_valid += mask
    ready = positive > 0 and negative > 0 and source_valid > 0
    return {"supervision_contract_ready": ready, "valid_agent_round_positive": positive,
            "valid_agent_round_negative": negative, "valid_source_agent_rounds": source_valid,
            "source_agent_rounds_total": source_total,
            "readiness_blockers": [] if ready else [
                "Current mask contract excludes direct sources lacking official answer markers.",
                "Resolve supervision validity without rewriting responses before scaling the training dataset."]}
