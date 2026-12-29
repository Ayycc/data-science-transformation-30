# Day 31: Agent Trajectory Evaluation: Tool-Use Traces, Grounding and Costed Success

**Bonus entry** | **Domain:** AI operations & agent reliability | **Folder:** `day-31-agent-trajectory-eval/`

**Core tools:** Pydantic, pandas, matplotlib, pytest

**Method:** Trace parsing, tool-argument validation, trajectory failure detection, naive versus trajectory-aware scoring.

> This prompt is self-contained. Before starting, read `prompts/_conventions.md` in this repository and follow it exactly. Build everything inside `day-31-agent-trajectory-eval/`. This entry was built with Grok Build. Days 01-30 remain the original Claude Code series.

## Business context

Agent platforms already store tool-use traces. Scoring only the final answer hides loops, invalid calls, ignored errors and ungrounded numbers.

## Data

Generate SYNTHETIC tool-using agent sessions with planted failure modes. No public download is required. Never commit raw data over 5 MB; commit the generator plus a small sample (at most 1 MB). All randomness is seeded. Do not include personal data.

## What to build

- A seeded generator of agent traces with gold answers and planted modes.
- Parsers and Pydantic schemas for sessions and tool arguments.
- Detectors for schema errors, loops, ignored tool errors, premature stops, ungrounded answers and cost blow-ups.
- A comparison of naive answer-match scoring against trajectory-aware scoring, including an over-credit count.
- Tests, `make setup` / `make run` / `make test`, and committed `results/`.

## Acceptance criteria

- `make test` passes from a clean checkout of this folder.
- `make run` reproduces every number and figure quoted in this folder's README.
- The project runs with no API key and no paid service.
- Synthetic data is labelled as synthetic.

## Skills this project demonstrates

Agent evaluation, AI log data quality, failure-mode analysis

## Definition of done

1. Folder `day-31-agent-trajectory-eval/` follows the standard layout in `prompts/_conventions.md`.
2. The folder README has: executive summary, architecture diagram (Mermaid), data provenance, method, results table with real numbers produced by the run, limitations, and how to run.
3. The README credits the build as Grok Build.
4. Tests pass.
5. The root `README.md` progress table includes Day 31.
