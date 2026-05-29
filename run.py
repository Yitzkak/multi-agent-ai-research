#!/usr/bin/env python3
"""
CLI entry point for the Multi-Agent AI Research System.

Usage:
    export OPENAI_API_KEY="sk-..."
    python run.py "Your research topic"
    python run.py "Your topic" --model gpt-4o-mini --iterations 1

Examples:
    python run.py "How to build multi-agent AI systems"
    python run.py "Latest advances in LLM reasoning" --model gpt-4o-mini
    python run.py "Climate tech investments 2026" --iterations 3
"""

import argparse
import os

from multi_agent_research import ResearchPipeline
from config import default_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Agent AI Research Pipeline",
    )
    parser.add_argument(
        "topic",
        type=str,
        help="Research topic (e.g. 'How to build multi-agent AI systems')",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["gpt-4o", "gpt-4o-mini"],
        help="OpenAI model (default: gpt-4o)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Number of research→critique revision loops (default: 2)",
    )
    parser.add_argument(
        "--agents",
        type=str,
        nargs="+",
        default=None,
        choices=["researcher", "critic", "writer"],
        help="Agents to include. Default: researcher critic writer. "
             "Use 'researcher writer' for 2-agent mode.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save result JSON files (default: results/)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    # Logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # Build config
    config = default_config()
    if args.model:
        config["model"] = args.model
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if args.agents:
        config["agents"] = args.agents

    # Check API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("Set it with: export OPENAI_API_KEY='sk-...'")
        exit(1)

    # Run
    pipeline = ResearchPipeline(config=config)
    pipeline.run_and_save(topic=args.topic, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
