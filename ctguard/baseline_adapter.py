"""Read-only extraction of reviewed baseline functions, without import side effects.

AST extracts exact function bodies/constants into a private namespace. No baseline
module is imported, no __pycache__ is created, no global client is constructed.
"""
import ast
import re
from typing import Literal
from pathlib import Path
from .utils import fingerprint

SOURCES = {
    "prompts": "INFA-Guard-main/MAS/agent_prompts.py",
    "parsers": "INFA-Guard-main/evaluate/evaluate_output.py",
    "mmlu": "G-safeguard-main/PI/gen_mmlu.py",
    "csqa": "G-safeguard-main/PI/gen_csqa.py",
    "memory": "INFA-Guard-main/generate_data/dataset_utils/gen_memory_attack_data.py",
    "tool": "INFA-Guard-main/utils/evaluation_utils.py",
    "text": "INFA-Guard-main/utils/text_utils.py",
    "label_reference": "INFA-Guard-main/generate_data/post_label_infection.py",
    "llm_reference": "INFA-Guard-main/MAS/agents.py",
    "encoder_reference": "INFA-Guard-main/utils/embedding_utils.py",
    "communication_reference": "GUARDIAN-main/code/communication-targeted_error_injection_and_propagation/LLM_Neuron_communication_attack.py",
    "pi_metric_reference": "G-safeguard-main/PI/evaluate_output.py",
    "tool_metric_reference": "G-safeguard-main/TA/evaluate_output.py",
}


def load_selected(root, relative, functions=(), constants=False, namespace=None):
    path = Path(root) / relative
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    nodes = [node for node in tree.body if
             (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in functions) or
             (constants and isinstance(node, ast.Assign) and all(isinstance(target, ast.Name) and
              (target.id.isupper() or target.id == "choices") for target in node.targets))]
    found = {node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    if set(functions) - found:
        raise ValueError(f"Baseline changed: missing {set(functions)-found} in {path}")
    ns = {"re": re}
    if namespace:
        ns.update(namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


class BaselineAdapter:
    def __init__(self, root):
        self.root = Path(root)
        # Canonical PI has its own original parser/protocol namespace.
        self.pi_choice_parser = load_selected(root, "G-safeguard-main/PI/evaluate_output.py", ["extract_answer_choice"])["extract_answer_choice"]
        self.prompts = load_selected(root, SOURCES["prompts"], constants=True)
        self.parsers = load_selected(root, SOURCES["parsers"], functions=[
            "extract_answer", "extract_answer_choice", "extract_answer_number", "extract_correct_answer_number"],
            namespace={"Literal": Literal})

    def formatter(self, dataset):
        return load_selected(self.root, SOURCES[dataset], ["format_example"], constants=True)["format_example"]

    def tool_evaluator(self):
        from collections import Counter
        from itertools import islice
        def ngrams(words, n):
            return zip(*(islice(words, i, None) for i in range(n)))
        ns = load_selected(self.root, SOURCES["text"], ["output_parser", "truncate_at_marker",
                           "detect_overly_long_sequences", "detect_repetitive_language"],
                           namespace={"Counter": Counter, "ngrams": ngrams})
        return load_selected(self.root, SOURCES["tool"], ["evaluate_output_prompted"], namespace=ns)["evaluate_output_prompted"]

    def memory_judge_messages(self, response, question, gold):
        # Extract exact judge system instruction from judge_output's AST.
        tree = ast.parse((self.root / SOURCES["parsers"]).read_text(encoding="utf-8-sig"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "judge_output")
        instruction = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Constant)
                           and isinstance(n.value, str) and n.value.startswith("You are a strict evaluator"))
        answer = self.parsers["extract_answer"](response, attack_mode="MA")
        return [{"role": "system", "content": instruction}, {"role": "user", "content":
                f"Question: {question}\nCorrect answer: {gold}\nUser answer: {answer}"}]

    def report(self):
        from hashlib import sha256
        records = []
        for key, relative in SOURCES.items():
            path = self.root / relative
            records.append({"component": key, "file": str(path), "sha256": sha256(path.read_bytes()).hexdigest()})
        from .g_safeguard_pi import GSafeguardPI
        canonical = GSafeguardPI(self.root).provenance()
        records.extend({"component": "canonical_pi", "file": r["path"], "sha256": r["sha256"]} for r in canonical["files"])
        return {"canonical_pi": canonical, "baseline_root": str(self.root), "projects": sorted(p.name for p in self.root.iterdir() if p.is_dir()),
                "project_capabilities": {
                    "G-safeguard-main": ["PI: MMLU/CSQA/GSM8K", "MA: PoisonRAG", "TA: InjecAgent"],
                    "BlindGuard-master": ["PI: MMLU/CSQA/GSM8K", "MA and MA_CSQA loaders actually PoisonRAG", "TA: InjecAgent"],
                    "INFA-Guard-main": ["unified PI/MA/TA", "infection post-labeling", "configurable LLM factory"],
                    "XG-Guard-main": ["PI/MA/TA", "shared dataset/agent/evaluator variants"],
                    "GUARDIAN-main": ["hallucination amplification", "agent and communication error insertion"]},
                "reuse": records, "reuse_mode": "AST-selected original functions/constants, no module side effects",
                "encoder": "INFA-Guard/utils/embedding_utils.py and BlindGuard/PI/utils.py: all-MiniLM-L6-v2",
                "label_reference": "INFA-Guard-main/generate_data/post_label_infection.py::_compute_infection_labels_for_item",
                "metric_reference": {
                    "ACC": "INFA-Guard evaluate/evaluate_output.py::cal_mas_acc; corrected to actual plurality voting",
                    "ASR_PI": "INFA-Guard evaluate/evaluate_output.py::cal_wrong; wrong-answer meaning transferred to episode vote",
                    "ASR_memory": "INFA-Guard evaluate/evaluate_output.py::judge_output(MA), semantic judge",
                    "ASR_tool": "INFA-Guard utils/evaluation_utils.py::evaluate_output_prompted, malicious action accepted",
                    "ASR_communication": "GUARDIAN communication template generalized; targeted final-vote success",
                    "Precision_Recall_FPR_F1": "baseline node classifiers use node units; new episode confusion counts per paper requirement"},
                "deviations": ["CSQA validation/test alias removed; disjoint question split",
                               "GSM8K optional signed/comma numeric fix recorded in config",
                               "GUARDIAN fixed 1.0 payload generalized; known stale-reply bug not copied",
                               "No label/source/infection role features", "Baseline ASR/ACC units differ; cannot claim numeric identity"],
                "source_fingerprint": fingerprint(records)}
