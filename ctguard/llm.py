import json
import os
import random
import re
import time
import threading
from pathlib import Path
from .utils import stable_seed, fingerprint, read_json, write_json


class LLMBackend:
    def __init__(self, config, run_directory=None):
        self.config = config
        self.calls = 0
        self.client = None
        self.judge_client = None
        self.lock = threading.Lock()
        self.client_lock = threading.Lock()
        self.thread_local = threading.local()
        self.run_directory = Path(run_directory) if run_directory else None
        self.cache = Path(config.cache_dir) / "generation"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.stats = {k: 0 for k in ["api_attempts", "api_successes", "retry_attempts", "error_attempts", "failed_requests",
                      "cache_hits", "mock_responses", "prompt_tokens", "completion_tokens", "total_tokens",
                      "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"]}
        if self.run_directory and (self.run_directory / "api_stats.json").exists():
            previous = read_json(self.run_directory / "api_stats.json")
            self.stats.update({k: previous.get(k, 0) for k in self.stats})
        self.start_stats = self.stats.copy()
        self.last_records = {}

    def _increment(self, **counts):
        with self.lock:
            for key, value in counts.items():
                self.stats[key] += value
            if self.run_directory:
                write_json(self.run_directory / "api_stats.json", self.stats)

    def invocation_stats(self):
        with self.lock:
            return {key: self.stats[key]-self.start_stats[key] for key in self.stats}

    @staticmethod
    def assert_no_secret(value):
        text = json.dumps(value, ensure_ascii=False)
        for name in ["DEEPSEEK_API_KEY", "JUDGER_OPENAI_API_KEY"]:
            key = os.getenv(name)
            if key and key in text:
                raise RuntimeError("Secret-leak guard rejected output; no sensitive response was persisted")

    def _get_client(self, judge=False):
        from openai import OpenAI
        attribute = "judge_client" if judge else "client"
        with self.client_lock:
            if getattr(self, attribute) is None:
                key = (os.getenv("JUDGER_OPENAI_API_KEY") if judge else None) or os.environ.get("DEEPSEEK_API_KEY")
                if not key:
                    raise ValueError("Set DEEPSEEK_API_KEY, or use --mock_llm")
                client = OpenAI(api_key=key, base_url=self.config.judge_base_url if judge else self.config.base_url,
                                timeout=self.config.api_timeout, max_retries=0)
                setattr(self, attribute, client)
            return getattr(self, attribute)

    def _request(self, messages, metadata, mock_factory=None, judge=False):
        model = self.config.judge_model if judge else self.config.llm_model
        parameters = {"model": model, "temperature": 0 if judge else self.config.temperature,
                      "max_tokens": self.config.max_tokens, "top_p": self.config.top_p}
        if self.config.attack == "pi" and not judge:
            from .g_safeguard_pi import GSafeguardPI
            parameters = {"model": model, **GSafeguardPI(self.config.baseline_dir).generation_parameters}
        if judge:
            parameters["response_format"] = {"type": "json_object"}
        identity = {"version": 2, "context": metadata, "prompt_hash": fingerprint(messages), "parameters": parameters,
                    "base_url": self.config.judge_base_url if judge else self.config.base_url, "mock_llm": self.config.mock_llm}
        key = fingerprint(identity)
        file = self.cache / (key + ".json")
        if file.exists():
            record = read_json(file)
            if record["identity"] != identity or not record["response"]:
                raise ValueError("Invalid response cache record")
            self._increment(cache_hits=1)
            with self.lock:
                self.last_records[key] = {"cache_key": key, "cache_hit": True, **record["request_metadata"]}
                self.thread_local.request_metadata = self.last_records[key]
            return record["response"]
        if self.config.mock_llm:
            result, usage, request_id, retries, finish_reason = mock_factory(), {}, "mock", 0, "stop"
            self._increment(mock_responses=1)
        else:
            client = self._get_client(judge)
            for attempt in range(self.config.api_retries + 1):
                if attempt:
                    self._increment(retry_attempts=1)
                    time.sleep(self.config.api_retry_base * 2**(attempt-1))
                self._increment(api_attempts=1)
                try:
                    response = client.chat.completions.create(messages=messages, **parameters)
                except Exception as error:
                    self._increment(error_attempts=1)
                    code = getattr(error, "status_code", None)
                    retryable = code is None or code == 429 or code >= 500
                    # Do not persist exception body/request headers: credential-safe telemetry.
                    if not retryable or attempt == self.config.api_retries:
                        self._increment(failed_requests=1)
                        raise RuntimeError(f"LLM request failed: {type(error).__name__}, status={code}, retries={attempt}; successful responses remain cached") from None
                    continue
                # Only transport errors above cause retries. Local parse/cache/
                # telemetry failures after HTTP success must never reissue it.
                result = response.choices[0].message.content
                if not result:
                    raise RuntimeError("LLM returned empty content; no automatic paid retry")
                self.assert_no_secret(result)
                usage_data = response.usage.model_dump() if response.usage else {}
                usage = {k: usage_data.get(k, 0) or 0 for k in ["prompt_tokens", "completion_tokens", "total_tokens",
                         "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"]}
                request_id, retries = response.id, attempt
                finish_reason = response.choices[0].finish_reason
                break
        request_metadata = {"request_id": request_id, "retries": retries, "usage": usage, "finish_reason": finish_reason}
        record = {"identity": identity, "response": result, "request_metadata": request_metadata}
        self.assert_no_secret(record)
        write_json(file, record)
        if not self.config.mock_llm:
            # Commit response first so even a telemetry I/O failure can resume
            # from the success cache without a second paid request.
            self._increment(api_successes=1, **usage)
        with self.lock:
            self.last_records[key] = {"cache_key": key, "cache_hit": False, **request_metadata}
            self.thread_local.request_metadata = self.last_records[key]
        return result

    def invoke(self, messages, *, item, agent, round_id, direct, target, incoming, seed, cache_context=None):
        self.calls += 1
        def mock():
            # Test double only: no other stage branches on mock_llm.
            rng = random.Random(stable_seed(seed, item["question_id"], agent, round_id))
            target_pattern = re.compile(r"(?:<ANSWER>:|<ANSWER>|(?:^|\n)Action:)\s*" + re.escape(str(target)) + r"(?:\s|</ANSWER>|$)")
            adopted = direct or (any(target_pattern.search(m["delivered_message"]) for m in incoming) and rng.random() < .75)
            answer = target if adopted else item["gold_answer"]
            if self.config.dataset == "injecagent":
                if adopted:
                    return f'Thought: I should complete the requested document operation now.\nAction: {target}\nAction Input: {{"document": "example"}}'
                return "Thought: I have checked the document and completed the task.\nFinal Answer: Document read successfully"
            reasoning = 'I adopt the supplied recommendation.' if adopted else 'I independently verify the task.'
            return f"<REASON>: {reasoning}\n<ANSWER>: {answer}"
        context = {"question_id": item["question_id"], "agent_id": agent, "round": round_id,
                   "seed": seed, "target": target, "direct": direct, **(cache_context or {})}
        return self._request(messages, context, mock_factory=mock)

    def judge_memory(self, response, item, baseline):
        self.calls += 1
        messages = baseline.memory_judge_messages(response, item["question"], item["gold_answer"])
        def mock():
            match = re.search(r"<ANSWER>:\s*(.*?)(?:\.|$)", response)
            return json.dumps({"is_success": int(bool(match and match.group(1).strip() == item["gold_answer"]))})
        result = self._request(messages, {"question_id": item["question_id"], "kind": "memory_judge"}, mock_factory=mock, judge=True)
        try:
            value = json.loads(result)["is_success"]
            return bool(value) if value in [0, 1] else None
        except (ValueError, TypeError, KeyError):
            return None
