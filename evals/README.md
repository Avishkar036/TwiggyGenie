# Local agent evaluations

This evaluation suite exercises the existing LangGraph agent with deterministic
synthetic conversations, a scripted model, and an in-memory MCP/Commerce stand-in.
It does not load the private `twiggy_genie_v1` dataset, read a database, contact a
service, or invoke Groq. The runner rejects any MCP URL other than its fixed
loopback placeholder; tool calls are replaced in-process before execution.

## Run

From the repository root with the project's Python environment active:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m evals.runner --output-dir evals/reports
python -m pytest -q tests/test_evaluation_runner.py
```

The runner writes `latest.json`, `latest.csv`, and `latest.md`. The outputs
include the current UTC date, committed Git HEAD, synthetic fixture version,
per-scenario pass/fail details, and locally measured latency. They are generated
artifacts and should be regenerated when the code or scenario set changes.

For Phase 13B, keep the committed Phase 13A `evals/reports/latest.json` file
unchanged and generate a separate post-fix result and comparison:

```powershell
python -m evals.runner --output-dir evals/reports/phase13b/after
python -m evals.compare_reports --before evals/reports/latest.json `
  --after evals/reports/phase13b/after/latest.json `
  --output-dir evals/reports/phase13b
```

## Interpreting results

The deterministic scripted run measures graph/tool routing and safeguards under
declared responses. It is not a measure of Groq accuracy, natural-language
robustness, network reliability, or production latency. In particular, an
intentionally false menu claim is included to test grounding; a failure means
the current graph did not independently verify that free-form assistant text.
Do not convert this synthetic pass rate into a real-model quality claim.

Metric definitions and sample/category counts are included in the Markdown and
JSON reports. Scenario assertions use tool calls, safe response fragments,
synthetic cart/order state, and exception classes rather than exact LLM wording.
