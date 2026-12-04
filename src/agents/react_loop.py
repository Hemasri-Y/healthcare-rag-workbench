"""Bounded ReAct runner with a per-(tool, args) circuit breaker.

Bounds: hard ceiling of REACT_MAX_ITERATIONS LLM decisions; the same (tool, args) failing CIRCUIT_BREAKER_THRESHOLD
times opens the breaker, and the next identical call is refused WITHOUT executing the tool.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from src.core.constants import CIRCUIT_BREAKER_THRESHOLD, REACT_MAX_ITERATIONS
from src.core.errors import CircuitOpenError, ToolFailureError
from src.core.schemas import LLMUsage
from src.llm.openrouter_client import OpenRouterClient

log = logging.getLogger(__name__)
_MAX_OBSERVATION_CHARS = 2400


class CircuitBreaker:
    def __init__(self, threshold: int = CIRCUIT_BREAKER_THRESHOLD):
        self.threshold, self._failures = threshold, {}

    @staticmethod
    def make_key(tool: str, args: dict) -> str:
        return f"{tool}:{hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()[:16]}"

    def record_failure(self, key: str) -> None:
        self._failures[key] = self._failures.get(key, 0) + 1

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)

    def is_open(self, key: str) -> bool:
        return self._failures.get(key, 0) >= self.threshold

    def tripped(self) -> list[str]:
        return sorted(k for k in self._failures if self.is_open(k))


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., str]


class ReActStep(BaseModel):
    iteration: int
    thought: str | None = None
    action: str | None = None
    action_args: dict = {}
    observation: str | None = None
    error: str | None = None


class ReActResult(BaseModel):
    final_answer: str | None = None
    steps: list[ReActStep] = []
    iterations: int = 0
    terminated_reason: Literal["final_answer", "max_iterations", "circuit_open", "llm_error", "invalid_output"]
    tripped_breakers: list[str] = []
    usage: list[LLMUsage] = []


class _Decision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    thought: str | None = None
    action: str | None = None
    action_args: dict[str, Any] = {}
    final_answer: str | None = None


class ReActRunner:
    def __init__(self, client: OpenRouterClient, model: str, tools: Sequence[ToolSpec], *, max_iterations: int = REACT_MAX_ITERATIONS,
                 breaker: CircuitBreaker | None = None):
        if not 1 <= max_iterations <= REACT_MAX_ITERATIONS:
            raise ValueError(f"max_iterations must be between 1 and {REACT_MAX_ITERATIONS}")
        self._client, self._model, self._tools = client, model, {t.name: t for t in tools}
        self.max_iterations, self.breaker = max_iterations, breaker or CircuitBreaker()

    def _tool_help(self) -> str:
        return "\n".join(f"- {t.name}: {t.description} args={json.dumps(t.args_model.model_json_schema().get('properties', {}))}" for t in self._tools.values())

    def _decide(self, messages: list[dict], usage: list[LLMUsage]) -> _Decision | None:
        for _ in range(2):  # one corrective retry for malformed output
            completion = self._client.chat(self._model, messages, temperature=0.0, max_tokens=900, response_format={"type": "json_object"}, route="react")
            usage.append(completion.usage)
            try:
                return _Decision.model_validate(json.loads(completion.text.strip().removeprefix("```json").removesuffix("```").strip()))
            except (ValueError, ValidationError):
                messages = [*messages, {"role": "assistant", "content": completion.text[:500]},
                            {"role": "user", "content": 'Invalid output. Reply with JSON only: {"thought","action","action_args"} or {"final_answer"}.'}]
        return None

    def _execute(self, name: str, args: dict) -> str:
        spec = self._tools[name]
        key = CircuitBreaker.make_key(name, args)
        if self.breaker.is_open(key):
            raise CircuitOpenError(f"circuit open for {name}")
        try:
            result = spec.fn(**spec.args_model(**args).model_dump())
        except Exception as exc:  # noqa: BLE001 - any tool failure is counted; only the exception TYPE is recorded
            self.breaker.record_failure(key)
            raise ToolFailureError(f"{name} failed ({type(exc).__name__})") from None
        self.breaker.record_success(key)
        return str(result)[:_MAX_OBSERVATION_CHARS]

    def run(self, system_prompt: str, user_prompt: str) -> ReActResult:
        messages = [{"role": "system", "content": f"{system_prompt}\n\nTools (call at most one per turn):\n{self._tool_help()}\n"
                     'Reply with JSON only: {"thought": str, "action": tool_name, "action_args": {...}} to use a tool, or {"final_answer": str} when done.'},
                    {"role": "user", "content": user_prompt}]
        steps: list[ReActStep] = []
        usage: list[LLMUsage] = []

        def result(reason: str, final: str | None = None) -> ReActResult:
            return ReActResult(final_answer=final, steps=steps, iterations=len(steps), terminated_reason=reason,  # type: ignore[arg-type]
                               tripped_breakers=self.breaker.tripped(), usage=usage)

        for iteration in range(1, self.max_iterations + 1):
            decision = self._decide(messages, usage)
            if decision is None:
                steps.append(ReActStep(iteration=iteration, error="invalid model output"))
                return result("invalid_output")
            if decision.final_answer is not None:
                steps.append(ReActStep(iteration=iteration, thought=decision.thought))
                return result("final_answer", decision.final_answer)
            step = ReActStep(iteration=iteration, thought=decision.thought, action=decision.action, action_args=decision.action_args)
            steps.append(step)
            if decision.action not in self._tools:
                step.error = "unknown tool"
                observation = "Error: unknown tool. Use one of the listed tools or give a final_answer."
            else:
                try:
                    step.observation = observation = self._execute(decision.action, decision.action_args)
                except CircuitOpenError:
                    step.error = "circuit open: identical call refused"
                    return result("circuit_open")
                except (ToolFailureError, ValidationError) as exc:
                    step.error = type(exc).__name__ if isinstance(exc, ValidationError) else str(exc)
                    observation = f"Error: {step.error}. Do not repeat the identical call."
            messages += [{"role": "assistant", "content": json.dumps({"action": decision.action, "action_args": decision.action_args})},
                         {"role": "user", "content": f"Observation: {observation}"}]
        return result("max_iterations")
