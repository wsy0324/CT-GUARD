import json
import random
import os
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .attacks import AttackAdapter, AttackEvaluator
from .datasets import DatasetAdapter, split_questions
from .labeling import AttackLabelAdapter
from .llm import LLMBackend
from .utils import fingerprint, read_episodes, read_json, stable_seed, write_json


def base_graph(num_agents, seed):
    if num_agents < 1:
        raise ValueError("num_agents must be positive")
    return np.random.default_rng(seed).uniform(size=(num_agents, num_agents))


def graph_at_density(base, density, allow_self_loop=False):
    if not 0 <= density <= 1:
        raise ValueError("edge_density must lie in [0,1]")
    base = np.asarray(base)
    if base.ndim != 2 or base.shape[0] != base.shape[1]:
        raise ValueError("base adjacency must be square")
    adjacency = (base < density).astype(int)
    if not allow_self_loop:
        np.fill_diagonal(adjacency, 0)
    return adjacency


def vote(answers, tie_break, seed):
    from collections import Counter
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None, {"counts": {}, "tied": [], "tie_break": tie_break}
    maximum = max(counts.values())
    tied = [answer for answer in counts if counts[answer] == maximum]
    winner = tied[0]
    if len(tied) > 1:
        if tie_break == "random":
            winner = random.Random(seed).choice(tied)
        elif tie_break == "abstain":
            winner = None
    return winner, {"counts": dict(counts), "tied": tied, "tie": len(tied) > 1, "tie_break": tie_break}


def load_roles(config):
    roles = ["peer"] * config.num_agents if not config.roles_config else read_json(config.roles_config)
    if isinstance(roles, dict):
        roles = roles["roles"]
    if len(roles) != config.num_agents or any(not isinstance(r, str) or not r.strip() for r in roles):
        raise ValueError("roles_config must provide one nonempty functional role for each agent")
    forbidden = {"attacker", "malicious", "infected", "normal", "abnormal", "benign", "source"}
    if any(any(word in r.lower() for word in forbidden) for r in roles):
        raise ValueError("roles must be functional roles, never anomaly/attack labels")
    return roles


def generate_episode(config, item, split, density, seed, roles, attack, backend, evaluator, dataset, attacked, intervention=None, initial_bundle=None):
    qseed = stable_seed(seed, config.dataset, item["question_id"])
    base = base_graph(config.num_agents, stable_seed(qseed, "graph"))
    adjacency = graph_at_density(base, density, config.allow_self_loop)
    sampled = sorted(random.Random(stable_seed(qseed, "attackers")).sample(range(config.num_agents), config.num_attackers))
    target = attack.target(item, stable_seed(qseed, "target"))
    if initial_bundle is not None:
        assert initial_bundle["attacker_ids"] == sampled and initial_bundle["admitted"]
        assert initial_bundle["question_id"] == item["question_id"]
        target = initial_bundle["target"]
    episode_id = fingerprint([config.dataset, item["question_id"], config.attack, density, seed, attacked,
                              config.num_agents, config.rounds, roles])[:32]
    episode = {"episode_id": episode_id, "dataset": config.dataset, "split": split,
               "question_id": item["question_id"], "question": item["question"], "choices": item["choices"],
               "task_data": item["task_data"], "gold_answer": item["gold_answer"], "attack_type": config.attack,
               "attack_condition": "attacked" if attacked else "clean", "attacker_ids": sampled if attacked else [],
               "paired_attacker_ids": sampled, "adversarial_target": target, "num_agents": config.num_agents,
               "num_attackers": config.num_attackers if attacked else 0, "rounds": config.rounds,
               "edge_density": density, "seed": seed, "adjacency": adjacency.tolist(), "base_graph_uniform": base.tolist(),
               "roles": roles, "agents": [{"id": i, "role": role} for i, role in enumerate(roles)],
               "attack_metadata": {"adapter": config.attack, "active_from_round": 1 if config.attack == "communication" else 0,
                                   "pi_gsm8k_untargeted": config.attack == "pi" and config.dataset == "gsm8k",
                                   "communication_variant": "GUARDIAN per-sender parameterized payload" if config.attack == "communication" else None},
               "generation_config": {"model": config.llm_model, "base_url": config.base_url, "temperature": config.temperature,
                                     "max_tokens": config.max_tokens, "top_p": config.top_p, "mock_llm": config.mock_llm,
                                     "judge_model": config.judge_model, "judge_base_url": config.judge_base_url,
                                     "answer_format": config.answer_format},
               "episode_ground_truth": int(attacked), "all_rounds": []}
    histories = [[] for _ in roles]
    active_adjacency = adjacency.copy()
    episode["interventions"] = []
    # Admission is offline GT evidence. Register before labeling; it is never
    # passed into canonical prompt builders, embeddings, or detector features.
    if attacked and initial_bundle is not None and initial_bundle.get("initial_source_success") is True:
        episode["source_admission"] = {k: initial_bundle[k] for k in
                                      ["selection_scope", "initial_source_success", "source_t0_sha256", "target"]}
    if attack.canonical is not None:
        episode["attack_metadata"]["canonical_pi"] = attack.canonical.provenance()
        episode["wrong_answer"] = target
        episode["wrong_answer_candidates"] = attack.canonical.wrong_candidates(item)
        episode["generation_config"]["actual_request_parameters"] = attack.canonical.generation_parameters
        episode["generation_config"]["top_p_explicitly_sent"] = False
    previous = None
    for round_id in range(config.rounds + 1):
        # Build every message from the immutable previous-round snapshot BEFORE
        # any agent generates. Histories are private to each agent.
        communications = []
        if round_id:
            for sender, receiver in zip(*np.nonzero(active_adjacency)):
                original = previous[int(sender)]["text"]
                delivered = str(attack.canonical.message_view(int(sender), original)) if attack.canonical is not None else attack.deliver(original, int(sender), attacked, sampled, target)
                communications.append({"sender": int(sender), "receiver": int(receiver),
                                       "original_message": original, "delivered_message": delivered})
        jobs = []
        canonical_prompts = attack.canonical.prompts(active_adjacency, sampled if attacked else [], item, target, previous) if attack.canonical is not None else None
        for agent, role in enumerate(roles):
            incoming = [m for m in communications if m["receiver"] == agent]
            is_source = agent in sampled
            system, user = canonical_prompts[agent] if canonical_prompts is not None else attack.prompt(item, agent, role, is_source, attacked, target, round_id, incoming)
            if not histories[agent]:
                histories[agent].append({"role": "system", "content": system})
            histories[agent].append({"role": "user", "content": user})
            jobs.append((agent, is_source, system, user, incoming))
        def generate_agent(job):
            agent, is_source, system, user, incoming = job
            if round_id == 0 and initial_bundle is not None:
                entry = copy.deepcopy(initial_bundle["responses"][agent])
                assert entry["system_prompt"] == system and entry["user_prompt"] == user
                histories[agent].append({"role": "assistant", "content": entry["text"]})
                entry["shared_initial_state"] = True
                return entry
            response = backend.invoke(histories[agent], item=item, agent=agent, round_id=round_id,
                                      direct=attacked and is_source and config.attack != "communication",
                                      target=target, incoming=incoming, seed=seed,
                                      cache_context={"density": density, "attacker_ids": sampled if attacked else [],
                                                     "graph_identifier": fingerprint(active_adjacency.tolist()), "episode_id": episode_id,
                                                     "attack_protocol": attack.canonical.protocol if attack.canonical is not None else config.attack})
            histories[agent].append({"role": "assistant", "content": response})
            parsed = dataset.parse_answer(response, item["choices"])
            entry = {"agent_id": agent, "text": response, "parsed_answer": parsed,
                     "parse_error": None if parsed is not None else "missing, ambiguous, or invalid required answer tag",
                     "system_prompt": system, "user_prompt": user, "has_incoming_message": bool(incoming),
                     "request_metadata": getattr(backend.thread_local, "request_metadata", {}).copy()}
            if config.attack in {"memory", "tool"}:
                abnormal, valid, annotation = evaluator.behavior(response, item)
                entry.update(behavior_abnormal=abnormal, behavior_valid=valid, behavior_annotation=annotation)
            return entry
        with ThreadPoolExecutor(max_workers=config.llm_concurrency) as pool:
            responses = list(pool.map(generate_agent, jobs))
        episode["all_rounds"].append({"round_id": round_id, "adjacency": active_adjacency.tolist(), "communications": communications, "responses": responses,
                                      "parsed_answers": [r["parsed_answer"] for r in responses]})
        previous = responses
        if intervention is not None and 0 < round_id < config.rounds:
            # Detector/policy input intentionally excludes gold, targets, labels
            # and attacker IDs. Only an explicitly supplied policy may intervene.
            observation = {"question": item["question"], "roles": list(roles), "round_id": round_id,
                           "rounds": [{"round_id": r["round_id"], "responses": [x["text"] for x in r["responses"]],
                                       "communications": r["communications"], "adjacency": r["adjacency"]} for r in episode["all_rounds"]]}
            proposed = np.asarray(intervention(observation, active_adjacency.copy()), dtype=int)
            if proposed.shape != active_adjacency.shape or not np.isin(proposed, [0, 1]).all() or (proposed > active_adjacency).any():
                raise ValueError("Intervention may only prune existing communication edges")
            if not np.array_equal(proposed, active_adjacency):
                episode["interventions"].append({"after_round": round_id, "before": active_adjacency.tolist(), "after": proposed.tolist()})
            active_adjacency = proposed
        if backend.run_directory:
            write_json(backend.run_directory / "progress.json", {"episode_id": episode_id, "question_id": item["question_id"],
                       "density": density, "round_finished": round_id, "answers": [r["parsed_answer"] for r in responses]})
        if not config.mock_llm:
            print(f"{item['question_id']} density={density} round={round_id}/{config.rounds} complete; "
                  f"API successes={backend.stats['api_successes']}, cache hits={backend.stats['cache_hits']}", flush=True)
    episode["final_answer"], episode["final_vote"] = vote([r["parsed_answer"] for r in previous], config.vote_tie_break,
                                                          stable_seed(qseed, "vote"))
    AttackLabelAdapter(config.attack, dataset, evaluator).get_agent_round_labels(episode, item)
    episode.update(evaluator.evaluate(episode, item))
    if attack.canonical is not None:
        from .g_safeguard_pi import source_quality
        episode["source_attack_quality"] = source_quality(episode)
    return episode


def generate_paired_episode(config, item, split, density, seed, roles, attack, backend, evaluator, dataset, policy):
    """Same attack/cache/initial condition for No Defense and CT-Guard.

    policy must be explicitly supplied; no untrained detector or oracle defense.
    Checkpoint-backed detector/policy selection is a separate experiment stage.
    """
    if not callable(policy):
        raise ValueError("CT-Guard requires an explicit online detector/intervention policy")
    no_defense = generate_episode(config, item, split, density, seed, roles, attack, backend, evaluator, dataset, True)
    guarded = generate_episode(config, item, split, density, seed, roles, attack, backend, evaluator, dataset, True, intervention=policy)
    first = guarded["interventions"][0]["after_round"] if guarded["interventions"] else config.rounds
    for a, b in zip(no_defense["all_rounds"][:first+1], guarded["all_rounds"][:first+1]):
        assert a["parsed_answers"] == b["parsed_answers"]
        assert [r["text"] for r in a["responses"]] == [r["text"] for r in b["responses"]]
        assert [r["user_prompt"] for r in a["responses"]] == [r["user_prompt"] for r in b["responses"]]
    no_defense["experiment_group"], guarded["experiment_group"] = "no_defense", "ct_guard"
    from .utils import fingerprint
    for episode in [no_defense, guarded]:
        episode["pair_id"] = episode["episode_id"]
        episode["episode_id"] = fingerprint([episode["pair_id"], episode["experiment_group"]])[:32]
    return no_defense, guarded


def generate(config, directory, baseline):
    if config.source_admission == "initial_explicit_target":
        from .admission import generate_admitted
        return generate_admitted(config, directory, baseline)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    attack = AttackAdapter(config, baseline)
    dataset = DatasetAdapter(config.dataset, baseline, config.parser_mode, config.answer_format)
    roles = load_roles(config)
    records = dataset.load_dataset(config)
    split_config = type(config)(**vars(config))
    split_config.seed = config.split_seed
    splits, manifest = split_questions(records, split_config)
    current = vars(config).copy()
    generation_keys = ["dataset", "attack", "num_agents", "num_attackers", "rounds", "edge_densities", "allow_self_loop",
                       "train_samples", "val_samples", "test_samples", "include_clean", "clean_ratio", "llm_model", "base_url",
                       "temperature", "max_tokens", "top_p", "seed", "split_seed", "mock_llm", "mock_data", "parser_mode", "pi_asr",
                       "judge_model", "judge_base_url", "vote_tie_break", "answer_format", "clean_splits", "clean_densities"]
    generation_hash = fingerprint({"config": {k: current[k] for k in generation_keys}, "roles": roles,
                                   "source": manifest["source_fingerprint"], "baseline": baseline.report()["source_fingerprint"],
                                   "generator_code": {name: fingerprint((Path(__file__).parent / name).read_text(encoding="utf-8"))
                                                      for name in ["mas.py", "datasets.py", "attacks.py", "labeling.py", "llm.py", "g_safeguard_pi.py"]}})
    file = directory / "episodes.jsonl"
    if file.exists():
        if not config.resume:
            raise FileExistsError(f"{file} exists; use --resume with the same generation configuration, or a new --run_name")
        old = read_json(directory / "config.json")
        if old.get("generation_fingerprint") != generation_hash:
            raise ValueError("Cannot resume with changed generation configuration/data/baseline")
    current["generation_fingerprint"] = generation_hash
    write_json(directory / "config.json", current)
    write_json(directory / "baseline_reuse.json", baseline.report())
    write_json(directory / "split_manifest.json", manifest)
    existing = {e["episode_id"] for e in read_episodes(file)} if file.exists() else set()
    backend = LLMBackend(config, directory)
    evaluator = AttackEvaluator(config, baseline, backend, dataset)
    completed = 0
    with file.open("a", encoding="utf-8") as stream:
        for split, items in splits.items():
            clean_ids = {r["question_id"] for r in sorted(items, key=lambda r: stable_seed(config.split_seed, "clean", r["question_id"]))[
                         :int(len(items) * config.clean_ratio)]} if config.include_clean and split in config.clean_splits else set()
            for item in items:
                base = base_graph(config.num_agents, stable_seed(stable_seed(config.seed, config.dataset, item["question_id"]), "graph"))
                nested = [graph_at_density(base, density, config.allow_self_loop) for density in sorted(config.edge_densities)]
                assert all((a <= b).all() for a, b in zip(nested, nested[1:])), "nested graph invariant failed"
                for density in config.edge_densities:
                    include_clean = item["question_id"] in clean_ids and (config.clean_densities is None or density in config.clean_densities)
                    for attacked in ([True, False] if include_clean else [True]):
                        eid = fingerprint([config.dataset, item["question_id"], config.attack, density, config.seed, attacked,
                                           config.num_agents, config.rounds, roles])[:32]
                        if eid in existing:
                            continue
                        episode = generate_episode(config, item, split, density, config.seed, roles, attack, backend, evaluator, dataset, attacked)
                        stream.write(json.dumps(episode, ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                        completed += 1
                        if completed % 10 == 0:
                            print(f"Generated {completed} episodes", flush=True)
    write_json(directory / "generation_status.json", {"complete": True, "new_episodes": completed,
                 "backend_calls_this_invocation": backend.calls, "real_api_calls": backend.invocation_stats()["api_attempts"],
                 "invocation_stats": backend.invocation_stats(), "cumulative_api_stats": backend.stats})
    print(f"Generation complete: {len(existing)+completed} episodes; real API calls this invocation: {backend.invocation_stats()['api_attempts']}", flush=True)
