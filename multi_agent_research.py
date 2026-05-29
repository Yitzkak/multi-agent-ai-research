"""
Multi-Agent AI Research Pipeline.

Three LLM agents work together to produce researched reports:
  1. Researcher  – gathers and organizes information
  2. Critic      – reviews for gaps and issues (loop up to N iterations)
  3. Writer      – produces a polished final report

Every API call is tracked. Every token counted. Every error logged.
Results are saved as structured JSON files for analysis.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI

from config import default_config

logger = logging.getLogger("multi_agent_research")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class AgentCall:
    """Data for a single agent API call."""
    agent: str
    iteration: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    time_seconds: float = 0.0
    response: str = ""
    error: str | None = None


@dataclass
class RunResult:
    """Complete result of one pipeline execution."""
    topic: str
    config: dict[str, Any] = field(default_factory=dict)
    calls: list[AgentCall] = field(default_factory=list)
    final_report: str = ""
    error: str | None = None
    started_at: str = ""
    finished_at: str = ""

    @property
    def totals(self) -> dict[str, Any]:
        total_prompt = sum(c.prompt_tokens for c in self.calls)
        total_completion = sum(c.completion_tokens for c in self.calls)
        return {
            "calls": len(self.calls),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "cost": round(sum(c.cost for c in self.calls), 6),
            "time_seconds": round(sum(c.time_seconds for c in self.calls), 2),
            "errors": sum(1 for c in self.calls if c.error),
        }

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "config": self.config,
            "calls": [asdict(c) for c in self.calls],
            "final_report": self.final_report,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "totals": self.totals,
        }


# ---------------------------------------------------------------------------
# Pricing helpers
# ---------------------------------------------------------------------------

def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int,
                  pricing_table: dict) -> float:
    """Estimate API cost for a call based on token usage."""
    model_pricing = pricing_table.get(model, pricing_table.get("gpt-4o", {}))
    input_price = model_pricing.get("input", 0.0025)
    output_price = model_pricing.get("output", 0.0100)
    return round(
        (prompt_tokens / 1000) * input_price
        + (completion_tokens / 1000) * output_price,
        6,
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class ResearchPipeline:
    """A multi-agent research pipeline.

    Args:
        config: Configuration dict (see config.default_config()).
        client: Optional pre-configured OpenAI client.
    """

    def __init__(self, config: dict | None = None,
                 client: OpenAI | None = None):
        self.config = config or default_config()
        self.client = client or OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY")
        )
        self.pricing = self.config.get("pricing", {})
        self.max_tokens = self.config.get("max_tokens", 2000)
        self.temperature = self.config.get("temperature", 0.7)
        self.model = self.config.get("model", "gpt-4o")
        self.iterations = self.config.get("iterations", 2)

    # ------------------------------------------------------------------
    # Agent call
    # ------------------------------------------------------------------

    def _call_agent(self, agent_name: str, system_prompt: str,
                    user_message: str, iteration: int = 1) -> AgentCall:
        """Make a single agent API call and track metrics."""
        call = AgentCall(agent=agent_name, iteration=iteration)
        start = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            choice = response.choices[0]
            call.response = choice.message.content or ""
            call.prompt_tokens = response.usage.prompt_tokens if response.usage else 0
            call.completion_tokens = response.usage.completion_tokens if response.usage else 0
            call.total_tokens = call.prompt_tokens + call.completion_tokens
            call.cost = estimate_cost(
                self.model, call.prompt_tokens, call.completion_tokens,
                self.pricing,
            )
        except Exception as exc:
            call.error = str(exc)
            logger.error("Agent %s call failed: %s", agent_name, exc)

        call.time_seconds = round(time.time() - start, 2)
        logger.info(
            "Agent=%-12s iter=%d  tokens=%-5d cost=$%-7.6f time=%.2fs",
            agent_name, iteration, call.total_tokens, call.cost,
            call.time_seconds,
        )
        return call

    # ------------------------------------------------------------------
    # Pipeline execution
    # ------------------------------------------------------------------

    def run(self, topic: str) -> RunResult:
        """Execute the full research pipeline on *topic*.

        Returns a ``RunResult`` with all calls, the final report, and
        aggregate statistics.
        """
        result = RunResult(
            topic=topic,
            config=self.config,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        agents = self.config.get("agents", ["researcher", "critic", "writer"])
        prompts = self.config.get("prompts", {})

        # ---- Researcher ----
        if "researcher" in agents:
            research = self._call_agent(
                "researcher",
                prompts.get("researcher", ""),
                f"Research the following topic:\n\n{topic}",
                iteration=1,
            )
            result.calls.append(research)

        # ---- Critique → Revise loop ----
        if "critic" in agents and "researcher" in agents:
            current_research = research.response
            for i in range(self.iterations):
                # Critic reviews the research
                critique = self._call_agent(
                    "critic",
                    prompts.get("critic", ""),
                    f"Review the following research and identify gaps, "
                    f"missing information, and areas for improvement:\n\n"
                    f"{current_research}",
                    iteration=i + 1,
                )
                result.calls.append(critique)

                # Researcher revises based on critique
                revision = self._call_agent(
                    "researcher",
                    prompts.get("researcher", ""),
                    f"Revise and improve the following research based on "
                    f"this critique:\n\n"
                    f"ORIGINAL RESEARCH:\n{current_research}\n\n"
                    f"CRITIQUE:\n{critique.response}",
                    iteration=i + 1,
                )
                result.calls.append(revision)
                current_research = revision.response

            final_research = current_research
        elif "researcher" in agents:
            final_research = research.response
        else:
            final_research = ""

        # ---- Writer ----
        if "writer" in agents:
            write_call = self._call_agent(
                "writer",
                prompts.get("writer", ""),
                f"Write a polished report based on the following research "
                f"on the topic: {topic}\n\n{final_research}",
                iteration=1,
            )
            result.calls.append(write_call)
            result.final_report = write_call.response
        else:
            result.final_report = final_research

        result.finished_at = datetime.now(timezone.utc).isoformat()
        return result

    # ------------------------------------------------------------------
    # Save helpers
    # ------------------------------------------------------------------

    def run_and_save(self, topic: str,
                     output_dir: str = "results") -> RunResult:
        """Run the pipeline and save results as a JSON file."""
        result = self.run(topic)
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = topic.lower().replace(" ", "_")[:40]
        filename = f"{timestamp}_{slug}.json"
        path = os.path.join(output_dir, filename)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        print(f"\n{'='*60}")
        print(f"Topic: {topic}")
        print(f"Model: {self.model} | Iterations: {self.iterations}")
        print(f"Agents: {', '.join(self.config.get('agents', []))}")
        print(f"{'='*60}")
        for c in result.calls:
            err = f" ERROR: {c.error}" if c.error else ""
            print(f"  {c.agent:12s} | iter {c.iteration} | "
                  f"{c.total_tokens:5d} tokens | "
                  f"${c.cost:.6f} | {c.time_seconds:5.2f}s{err}")
        t = result.totals
        print(f"{'─'*60}")
        print(f"  TOTALS         | "
              f"{t['total_tokens']:5d} tokens | "
              f"${t['cost']:.6f} | {t['time_seconds']:5.2f}s"
              f"  ({t['calls']} calls, {t['errors']} errors)")
        print(f"{'='*60}\n")
        print(result.final_report or "[No report generated]")
        print(f"\nResults saved to: {path}")
        return result
