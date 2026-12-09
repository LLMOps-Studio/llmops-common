import re
import time

from llmops_common.client.ollama_client import OllamaClient
from llmops_common.config.settings import settings

from .models import JudgeUsage


class LLMEvaluator:
    """
    LLM-as-a-Judge evaluator to compute RAG and Prompt metrics locally.
    Measures Faithfulness and Relevance using the shared OllamaClient.
    """

    def __init__(self, client: OllamaClient, judge_model: str | None = None):
        self.client = client
        # Fallback to global model setting if specialized judge model is omitted
        self.judge_model = judge_model or settings.OLLAMA_DEFAULT_MODEL
        self.usage = JudgeUsage(model=self.judge_model)

    def reset_usage(self) -> JudgeUsage:
        """Returns the usage so far and starts a new count."""
        usage, self.usage = self.usage, JudgeUsage(model=self.judge_model)
        return usage

    def _judge(self, prompt: str) -> str:
        started = time.perf_counter()
        text = self.client.generate(prompt=prompt, model=self.judge_model)
        self.usage.calls += 1
        self.usage.latencies_s.append(time.perf_counter() - started)
        tokens = getattr(self.client, "last_usage", None)
        if tokens is not None:
            self.usage.prompt_tokens += tokens.prompt_tokens or 0
            self.usage.completion_tokens += tokens.completion_tokens or 0
        return text

    def _parse_score(self, response_text: str) -> float:
        """Extracts a numeric score between 0.0 and 1.0 from the judge's text output."""
        try:
            match = re.search(r'"score"\s*:\s*([0-1](?:\.\d+)?)', response_text)
            if match:
                return float(match.group(1))
            numbers = re.findall(r"0\.\d+|1\.0|0", response_text)
            if numbers:
                return min(max(float(numbers[0]), 0.0), 1.0)
            return 0.0
        # Judge output is unstructured text; any parse failure should degrade to
        # 0.0, not crash the caller.
        except Exception:  # noqa: BLE001
            return 0.0

    def evaluate_faithfulness(self, context: str, response: str) -> float:
        """Evaluates if the response is grounded strictly within the provided context."""
        prompt = f"""
        You are an expert MLOps Auditor. Your task is to evaluate if the given ANSWER is fully grounded in the provided CONTEXT.
        Analyze if there are any contradictions or hallucinations.

        CONTEXT: {context}
        ANSWER: {response}

        Respond STRICTLY in the following JSON format without any extra sentences:
        {{
            "reasoning": "Brief explanation of your analysis",
            "score": 0.0 to 1.0
        }}
        """
        judge_response = self._judge(prompt)
        return self._parse_score(judge_response)

    def evaluate_relevance(self, query: str, response: str) -> float:
        """Evaluates if the response directly addresses the user's query."""
        prompt = f"""
        You are an expert MLOps Auditor. Your task is to evaluate if the given ANSWER directly and effectively addresses the user QUERY.
        
        QUERY: {query}
        ANSWER: {response}

        Respond STRICTLY in the following JSON format without any extra sentences:
        {{
            "reasoning": "Brief explanation of your analysis",
            "score": 0.0 to 1.0
        }}
        """
        judge_response = self._judge(prompt)
        return self._parse_score(judge_response)
