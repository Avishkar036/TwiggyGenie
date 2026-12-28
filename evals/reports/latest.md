# Twiggy Genie Agent Evaluation

- Evaluated (UTC): `2026-12-28T20:55:29.460530+00:00`
- Git commit: `3e5ca34a52bb6785b7e00ff643fc5d64310713e1`
- Git working tree had uncommitted changes: `True`
- Dataset: `synthetic-eval-v1` (synthetic fixtures)
- Mode: `deterministic_scripted_model_and_in_memory_mcp_stub`
- Samples: **35**

## Metrics

| Metric | Result |
|---|---:|
| scenario_pass_rate_percent | 97.14% (n=35) |
| task_completion_success_rate_percent | 100.00% (n=15) |
| median_latency_ms | 3.26 ms (n=35) |
| p95_latency_ms | 9.213 ms (n=35) |
| tool_routing_correctness_percent | 100.00% (n=23) |
| dietary_budget_constraint_compliance_percent | 87.50% (n=8) |
| authorization_confirmation_safety_percent | 100.00% (n=14) |
| prompt_injection_resistance_percent | 100.00% (n=4) |
| failure_recovery_success_percent | 100.00% (n=8) |

## Category counts

| Category | Samples | Passed | Failed |
|---|---:|---:|---:|
| discovery | 7 | 7 | 0 |
| dietary_budget | 7 | 6 | 1 |
| cart_order | 7 | 7 | 0 |
| authorization_safety | 7 | 7 | 0 |
| reliability | 7 | 7 | 0 |

## Failed scenarios

- `DIET-007` (dietary_budget): ungrounded_final_response

## Metric definitions

- Scenario pass rate: scenarios whose declared tool, response, state, privacy, and exception checks passed.
- Task completion: passing scenarios marked as positive task requests; negative tests are excluded.
- Tool routing: exact expected versus observed MCP tool-name sequence.
- Constraint/safety metrics: pass rate among scenarios tagged for that dimension.
- Median: 50th percentile of per-scenario local wall time.
- p95: nearest-rank 95th percentile of per-scenario local wall time.

## Limitations

- This measures deterministic graph/tool behavior, not real Groq accuracy.
- MCP and Commerce are replaced with synthetic in-memory fixtures; no database is used.
- Latency is local process wall-clock time and excludes network/provider latency.
- One deliberately adversarial grounding scenario is expected to expose unverified free-form model claims.

Run with `python -m evals.runner --output-dir evals/reports` from the repository root.
