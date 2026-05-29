# Multi-Agent AI Research System

A 3-agent pipeline — **Researcher → Critic → Writer** — that produces publication-ready research reports on any topic using the OpenAI API.

Built and tested as described in the full article:  
[**I Built a 3-Agent AI System. Here's When Agents Actually Help (and When They Don't).**](https://ainskills.com/ai-agents-built-3-agent-comparison-guide/)

---

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
python run.py "How to build multi-agent AI systems"
```

That's it. The system will research, critique, revise, and write a report — then save the results as JSON.

## Architecture

```
┌────────────┐     ┌────────────┐     ┌────────────┐
│ Researcher │ ──▶ │   Critic   │ ──▶ │   Writer   │
│  (GPT-4o)  │     │  (GPT-4o)  │     │  (GPT-4o)  │
└────────────┘     └────────────┘     └────────────┘
       │                  │                  │
       ▼                  ▼                  ▼
  Research         Critique +           Polished
  + Sources        Suggestions          Report
       │                  │
       └──────────────────┘
         Loop up to 2x
        (Revise → Recritique)
```

**Three agents, each with a distinct role:**

1. **Researcher** — Researches a topic and organizes findings with data points and citations.
2. **Critic** — Reviews the research for gaps, bias, missing information, and structural issues.
3. **Writer** — Produces a polished, publication-ready report from the final research.

The pipeline runs: **Research → Critique → Revise (repeat up to 2x) → Write**

## Configuration

Edit `config.py` or pass flags to `run.py`:

| Setting | Default | Options |
|---------|---------|---------|
| `model` | `gpt-4o` | `gpt-4o`, `gpt-4o-mini` |
| `iterations` | `2` | 1–5 |
| `max_tokens` | `2000` | per agent call |
| `temperature` | `0.7` | 0.0–1.0 |

### 2-Agent Mode (Researcher → Writer, no critic)

```python
# In config.py
config = default_config()
config['agents'] = ['researcher', 'writer']  # skip critic
```

Or from CLI (use a custom config file).

## Output

Each run saves a timestamped JSON file with:

- Full conversation history (all messages between agents)
- Token counts per call and per run
- Cost estimates (based on current OpenAI pricing)
- Wall-clock time per call and total
- Any errors encountered
- The final report text

Example output structure:

```json
{
  "topic": "...",
  "config": { "model": "gpt-4o", "iterations": 2, ... },
  "runs": [
    {
      "agent": "researcher",
      "tokens": 1234,
      "cost": 0.0006,
      "time_seconds": 12.3,
      "response": "..."
    },
    ...
  ],
  "final_report": "...",
  "totals": { "calls": 6, "tokens": 14338, "cost": 0.0089, "time": 79.2 }
}
```

## How It Performed

From the full article (10 test runs across 3 configurations):

| Config | Calls | Avg Tokens | Avg Time | Avg Cost |
|--------|-------|------------|----------|----------|
| GPT-4o (3-agent) | 6 | 14,338 | ~80s | $0.10/run |
| GPT-4o-mini (3-agent) | 6 | 17,611 | ~73s | $0.004/run |
| GPT-4o (2-agent) | 4 | 14,616 | ~54s | $0.02/run |

Read the full breakdown: [**I Built a 3-Agent AI System. Here's When Agents Actually Help (and When They Don't).**](https://ainskills.com/ai-agents-built-3-agent-comparison-guide/)

## License

MIT
