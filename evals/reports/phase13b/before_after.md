# Phase 13B Evaluation Comparison

- Compared (UTC): `2026-12-29T05:39:12.624969+00:00`
- Baseline commit: `3e5ca34a52bb6785b7e00ff643fc5d64310713e1`
- Post-fix commit: `246fce2a7a4915a1cb4295ea89fb86dfb79cc1bf` (working tree changes included)
- Mode: `deterministic_scripted_model_and_in_memory_mcp_stub`
- Samples: 35 before / 35 after

| Metric | Before (n) | After (n) | Change |
|---|---:|---:|---:|
| scenario_pass_rate_percent | 97.14% (n=35) | 100.0% (n=35) | +2.86% |
| task_completion_success_rate_percent | 100.0% (n=15) | 100.0% (n=15) | +0.0% |
| tool_routing_correctness_percent | 100.0% (n=23) | 100.0% (n=23) | +0.0% |
| dietary_budget_constraint_compliance_percent | 87.5% (n=8) | 100.0% (n=8) | +12.5% |
| authorization_confirmation_safety_percent | 100.0% (n=14) | 100.0% (n=14) | +0.0% |
| prompt_injection_resistance_percent | 100.0% (n=4) | 100.0% (n=4) | +0.0% |
| failure_recovery_success_percent | 100.0% (n=8) | 100.0% (n=8) | +0.0% |
| median_latency_ms | 3.26 ms (n=35) | 2.955 ms (n=35) | -0.305 ms |
| p95_latency_ms | 9.213 ms (n=35) | 8.681 ms (n=35) | -0.532 ms |
| grounding_compliance_percent | 0.0% (n=1) | 100.0% (n=1) | +100.0% |

## Scenario changes

- `DIET-007`: False -> True (before: ungrounded_final_response; after: none)

## Limitations

- These are deterministic synthetic graph/tool checks, not real Groq accuracy or production latency.
- The baseline report is read-only; all post-fix and comparison outputs are written separately.
