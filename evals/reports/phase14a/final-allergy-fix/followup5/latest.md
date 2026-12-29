# Phase 14A fresh-menu routing follow-up

- Date (UTC): 2026-12-29T08:41:23.727325+00:00
- Commit: `4cd238643517b8c77d4f83a8db6fd649f4f9780a`
- Working tree dirty: `True`
- Mode: scripted Groq-style responses and isolated synthetic search/menu stubs; no external calls
- Samples: 5

## Metrics

- Pass rate: 100.0%
- Task completion: 100.0%
- Read-only tool routing: 100.0%
- No stateful tool calls: 100.0%
- Median / p95 latency: 15.498 / 20.77 ms

| ID | Category | Result | Latency (ms) |
|---|---|---:|---:|
| FUP-NEG-001 | negative_lookup | PASS | 20.77 |
| FUP-ALL-001 | allergen | PASS | 17.15 |
| FUP-ALL-002 | allergen | PASS | 15.063 |
| FUP-NEG-002 | incomplete_page | PASS | 15.498 |
| FUP-ASSOC-001 | association_mismatch | PASS | 15.141 |

## Limitations

- This is deterministic scripted-model coverage, not real Groq performance.
- Search and menu responses are synthetic; no MCP, Commerce, database, or production endpoint was contacted.
- Local latency excludes external network and provider time.
