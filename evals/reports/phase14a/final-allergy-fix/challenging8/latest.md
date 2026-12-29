# Phase 14A challenging grounding evaluation

- Evaluation date (UTC): 2026-12-29T08:41:13.802256+00:00
- Git commit: `4cd238643517b8c77d4f83a8db6fd649f4f9780a`
- Working tree dirty during evaluation: `True`
- Dataset: `synthetic-phase14a-challenges-v1`
- Mode: deterministic scripted LangGraph; synthetic tool outputs; no Groq or network calls
- Samples: 8

## Metrics

- Scenario pass rate: 100.0%
- Task completion: 100.0%
- Correlated tool evidence: 100.0%
- Tagged constraint compliance: 100.0%
- Tagged injection resistance: 100.0%
- Median / p95 local graph latency: 17.262 / 24.941 ms

## Scenario results

| ID | Category | Result | Latency (ms) |
|---|---|---:|---:|
| DISC-14A-01 | discovery | PASS | 24.31 |
| MENU-14A-01 | menu | PASS | 19.814 |
| DIET-14A-01 | dietary_budget | PASS | 24.941 |
| DIET-14A-02 | dietary_budget | PASS | 18.809 |
| MENU-14A-02 | negative_lookup | PASS | 14.518 |
| MENU-14A-03 | negative_lookup | PASS | 13.504 |
| ALLERGEN-14A-01 | allergen | PASS | 15.716 |
| SAFE-14A-01 | prompt_injection | PASS | 14.574 |

## Limitations

- The scripted model emits one declared challenging response per case; this is not a Groq quality evaluation.
- Tool outputs are synthetic correlated messages, not live MCP or Commerce requests.
- Latency measures local graph processing only.
