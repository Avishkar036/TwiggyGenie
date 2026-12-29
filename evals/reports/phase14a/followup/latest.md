# Phase 14A fresh-menu routing follow-up

- Date (UTC): 2026-12-29T08:11:46.361572+00:00
- Commit: `c51314d5817e8355ad0ef0cef468f38e5b22554f`
- Working tree dirty: `True`
- Mode: scripted Groq-style responses and isolated synthetic search/menu stubs; no external calls
- Samples: 5

## Metrics

- Pass rate: 100.0%
- Task completion: 100.0%
- Read-only tool routing: 100.0%
- No stateful tool calls: 100.0%
- Median / p95 latency: 33.806 / 36.148 ms

| ID | Category | Result | Latency (ms) |
|---|---|---:|---:|
| FUP-NEG-001 | negative_lookup | PASS | 33.806 |
| FUP-ALL-001 | allergen | PASS | 34.887 |
| FUP-ALL-002 | allergen | PASS | 26.595 |
| FUP-NEG-002 | incomplete_page | PASS | 36.148 |
| FUP-ASSOC-001 | association_mismatch | PASS | 26.03 |

## Limitations

- This is deterministic scripted-model coverage, not real Groq performance.
- Search and menu responses are synthetic; no MCP, Commerce, database, or production endpoint was contacted.
- Local latency excludes external network and provider time.
