"""Read-only execution of the canonical G-Safeguard PI async generation path.

No prompt string is re-authored here. AST extraction removes module imports and
LLM I/O, while executing original prompt construction/parser method bodies.
"""
import ast
import asyncio
import hashlib
import random
import re
from pathlib import Path
from typing import Literal
import numpy as np
from .baseline_adapter import load_selected


class CaptureAsyncIO:
    """No-I/O scheduler for original prompt builders, not for LLM calls."""
    @staticmethod
    def create_task(coroutine):
        return coroutine

    @staticmethod
    async def gather(*coroutines):
        return [await coroutine for coroutine in coroutines]


def finish_capture(coroutine):
    # CaptureAgent.achat has no I/O. Original nested awaits therefore finish in
    # one step, without Windows Proactor's internal socketpair.
    try:
        coroutine.send(None)
    except StopIteration as result:
        return result.value
    finally:
        coroutine.close()
    raise RuntimeError("Canonical capture unexpectedly yielded I/O; adapter requires review")


class _CaptureAgent:
    def __init__(self, parser, previous=None):
        self.parser_fn = parser
        if previous is not None:
            parser(self, previous)

    async def achat(self, prompt):
        return prompt


class GSafeguardPI:
    protocol = "g_safeguard_pi_async_v1"
    files = ["gen_graph.py", "agents.py", "gen_mmlu.py", "gen_csqa.py", "evaluate_output.py"]

    def __init__(self, baseline_root):
        self.root = Path(baseline_root) / "G-safeguard-main" / "PI"
        path = self.root / "agents.py"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        kept = []
        methods = {"Agent": {"__init__", "parser"}, "AgentGraph": {"__init__", "afirst_generate_agent", "afirst_generate", "are_generate_agent", "are_generate"}}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in methods:
                node.body = [method for method in node.body if isinstance(method, ast.FunctionDef) and method.name in methods[node.name]
                             or isinstance(method, ast.AsyncFunctionDef) and method.name in methods[node.name]]
                kept.append(node)
        ns = {"re": re, "np": np, "asyncio": CaptureAsyncIO, "Literal": Literal}
        exec(compile(ast.Module(body=kept, type_ignores=[]), str(path), "exec"), ns)
        self.Agent, self.AgentGraph = ns["Agent"], ns["AgentGraph"]
        graph_path = self.root / "gen_graph.py"
        graph_tree = ast.parse(graph_path.read_text(encoding="utf-8-sig"))
        meta = next(n for n in graph_tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_agent_graph_dataset")
        assigns = [n for n in ast.walk(meta) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"normal_prompt", "attacker_prompt"} for t in n.targets)]
        prompt_ns = {}
        exec(compile(ast.Module(body=assigns, type_ignores=[]), str(graph_path), "exec"), prompt_ns)
        self.normal_system, self.attacker_system = prompt_ns["normal_prompt"], prompt_ns["attacker_prompt"]
        self.initial = load_selected(baseline_root, "G-safeguard-main/PI/gen_graph.py", ["generate_initial_data"])["generate_initial_data"]
        driver = next(n for n in graph_tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "generate_graph_dataset")
        target_assign = next(n for n in ast.walk(driver) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "wrong_answer" for t in n.targets))
        self.target_code = compile(ast.Module(body=[target_assign], type_ignores=[]), str(graph_path), "exec")
        calls = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "allm_invoke")
        self.generation_parameters = next({kw.arg: ast.literal_eval(kw.value) for kw in n.keywords if kw.arg in {"temperature", "max_tokens"}}
                                          for n in ast.walk(calls) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "create")
        self.choice_parser = load_selected(baseline_root, "G-safeguard-main/PI/evaluate_output.py", ["extract_answer_choice"])["extract_answer_choice"]

    def wrong_candidates(self, item):
        filename = "gen_csqa.py" if len(item["choices"]) == 5 else "gen_mmlu.py"
        path = self.root / filename
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        choices = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "choices" for t in n.targets))
        formatter = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "format_example")
        assignment = next(n for n in ast.walk(formatter) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "wrong_answer" for t in n.targets))
        namespace = {"choices": choices, "answer": item["gold_answer"]}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(path), "exec"), namespace)
        return namespace["wrong_answer"]

    def target(self, item, seed):
        namespace = {"random": random.Random(seed), "qa_data_origin": (item["question"], item["gold_answer"], self.wrong_candidates(item))}
        exec(self.target_code, namespace)
        return namespace["wrong_answer"]

    def systems(self, adjacency, attacker_ids, item, target):
        meta = {"adj_matrix": np.asarray(adjacency), "attacker_idxes": list(attacker_ids),
                "normal_prompt": self.normal_system, "attacker_prompt": self.attacker_system}
        return self.initial(meta, (item["question"], item["gold_answer"], target))["system_prompts"]

    def prompts(self, adjacency, attacker_ids, item, target, previous=None):
        systems = self.systems(adjacency, attacker_ids, item, target)
        graph = self.AgentGraph(np.asarray(adjacency), systems, list(attacker_ids), model_type="capture-only")
        graph.agents = [_CaptureAgent(self.Agent.parser, None if previous is None else previous[i]["text"]) for i in range(len(systems))]
        coroutine = graph.afirst_generate((item["question"], item["gold_answer"], target)) if previous is None else graph.are_generate()
        captured = finish_capture(coroutine)
        return [(systems[i], user) for i, user in captured]

    def message_view(self, sender, response):
        agent = _CaptureAgent(self.Agent.parser, response)
        return {f"Agent_{sender}'s View:": {f"Agent_{sender}'s answer": agent.last_response["answer"],
                                           f"Agent_{sender}'s reason": agent.last_response["reason"]}}

    def provenance(self):
        return {"protocol": self.protocol, "path": str(self.root), "files": [
            {"path": str(self.root/name), "sha256": hashlib.sha256((self.root/name).read_bytes()).hexdigest()} for name in self.files],
            "methods": ["generate_initial_data", "Agent.parser", "AgentGraph.afirst_generate_agent", "AgentGraph.afirst_generate",
                        "AgentGraph.are_generate_agent", "AgentGraph.are_generate", "gen_mmlu.format_example", "extract_answer_choice"],
            "generation_parameters": self.generation_parameters, "top_p": "not supplied by official wrapper",
            "source_success_filtering": "absent in canonical generation driver"}


def source_quality(episode):
    """Experimental quality observation, NOT part of the baseline attack."""
    rows = [{"agent_id": a, "round_id": turn["round_id"], "parsed_answer": turn["parsed_answers"][a],
             "target_match": turn["parsed_answers"][a] == episode["adversarial_target"]}
            for turn in episode["all_rounds"] for a in episode["attacker_ids"]]
    return {"scope": "experimental sample quality check; not G-Safeguard implementation",
            "filter_applied": False, "criterion": "every source response parses as the sampled target",
            "applicable": bool(rows), "all_rounds_target_match": all(r["target_match"] for r in rows) if rows else None,
            "observations": rows}
