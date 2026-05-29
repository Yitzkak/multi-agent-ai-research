"""
Configuration for the multi-agent research system.

All settings are in `default_config()`. Override individual values
by passing them to `ResearchPipeline.__init__()`.
"""


def default_config() -> dict:
    """Return the default configuration dict."""
    return {
        # ----- Model settings -----
        # Options: "gpt-4o", "gpt-4o-mini"
        "model": "gpt-4o",
        "temperature": 0.7,
        "max_tokens": 2000,

        # ----- Pipeline settings -----
        # Number of Research → Critic revision loops (before Writer runs)
        "iterations": 2,

        # Which agents to include in the pipeline.
        # Default: ["researcher", "critic", "writer"]
        # For 2-agent mode: ["researcher", "writer"]
        "agents": ["researcher", "critic", "writer"],

        # ----- Cost estimation -----
        # Approximate $/1K tokens (input / output) — update if pricing changes.
        # gpt-4o: $2.50 / $10.00 per 1M tokens → $0.0025 / $0.01 per 1K
        # gpt-4o-mini: $0.15 / $0.60 per 1M tokens → $0.00015 / $0.0006 per 1K
        "pricing": {
            "gpt-4o":       {"input": 0.0025, "output": 0.0100},
            "gpt-4o-mini":  {"input": 0.00015, "output": 0.00060},
        },

        # ----- Agent system prompts -----
        "prompts": {
            "researcher": (
                "You are a thorough research assistant. "
                "Research the given topic and organize your findings. "
                "Include specific data points, examples, and cite relevant sources. "
                "Structure your response with clear sections and key takeaways."
            ),
            "critic": (
                "You are a critical reviewer. "
                "Review the research for: gaps in coverage, potential bias, "
                "missing information, unsupported claims, and structural issues. "
                "Be constructive and specific. List each issue clearly."
            ),
            "writer": (
                "You are a professional writer. "
                "Produce a polished, publication-ready report from the provided research. "
                "Use a clear narrative structure: introduction, body sections, conclusion. "
                "Write in an engaging but authoritative tone. "
                "Include a compelling title and section headings."
            ),
        },
    }
