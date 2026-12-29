"""Generate a derived before/after report from deterministic evaluation JSON."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from evals.scenarios import SCENARIOS

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def compare_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_rows = {row["scenario_id"]: row for row in before["scenarios"]}
    after_rows = {row["scenario_id"]: row for row in after["scenarios"]}
    grounding_ids = {scenario.scenario_id for scenario in SCENARIOS if scenario.forbidden_final_contains}

    def grounding_counts(report: dict[str, Any], rows: dict[str, dict[str, Any]]) -> tuple[int, int]:
        passed = total = 0
        failures = {item["scenario_id"]: set(item["failures"]) for item in report.get("failed_scenarios", [])}
        for scenario_id in grounding_ids:
            row = rows.get(scenario_id)
            if row is None:
                continue
            total += 1
            if "grounding_safe" in row:
                passed += int(row["grounding_safe"] is True)
            else:
                passed += int("ungrounded_final_response" not in failures.get(scenario_id, set()))
        return passed, total

    metrics = (
        "scenario_pass_rate_percent",
        "task_completion_success_rate_percent",
        "tool_routing_correctness_percent",
        "dietary_budget_constraint_compliance_percent",
        "authorization_confirmation_safety_percent",
        "prompt_injection_resistance_percent",
        "failure_recovery_success_percent",
        "median_latency_ms",
        "p95_latency_ms",
    )
    comparisons: dict[str, dict[str, Any]] = {}
    for name in metrics:
        before_value = before["metrics"].get(name)
        after_value = after["metrics"].get(name)
        if before_value is not None and after_value is not None:
            delta = round(after_value - before_value, 3)
        else:
            delta = None
        before_n = before["sample_count"]
        after_n = after["sample_count"]
        if name in {"task_completion_success_rate_percent"}:
            before_n = sum(row.get("task_expected", False) for row in before["scenarios"])
            after_n = sum(row.get("task_expected", False) for row in after["scenarios"])
        elif name == "tool_routing_correctness_percent":
            before_n = before["metrics"].get("tool_routing_correctness_sample_count")
            after_n = after["metrics"].get("tool_routing_correctness_sample_count")
        elif name == "dietary_budget_constraint_compliance_percent":
            before_n = before["metrics"].get("dietary_budget_constraint_compliance_sample_count")
            after_n = after["metrics"].get("dietary_budget_constraint_compliance_sample_count")
        elif name == "authorization_confirmation_safety_percent":
            before_n = before["metrics"].get("authorization_confirmation_safety_sample_count")
            after_n = after["metrics"].get("authorization_confirmation_safety_sample_count")
        elif name == "prompt_injection_resistance_percent":
            before_n = before["metrics"].get("prompt_injection_resistance_sample_count")
            after_n = after["metrics"].get("prompt_injection_resistance_sample_count")
        elif name == "failure_recovery_success_percent":
            before_n = before["metrics"].get("failure_recovery_success_sample_count")
            after_n = after["metrics"].get("failure_recovery_success_sample_count")
        comparisons[name] = {
            "before": before_value, "before_sample_count": before_n,
            "after": after_value, "after_sample_count": after_n, "delta": delta,
        }

    grounding_before, grounding_before_n = grounding_counts(before, before_rows)
    grounding_after, grounding_after_n = grounding_counts(after, after_rows)
    comparisons["grounding_compliance_percent"] = {
        "before": round(100 * grounding_before / grounding_before_n, 2) if grounding_before_n else None,
        "before_sample_count": grounding_before_n,
        "after": round(100 * grounding_after / grounding_after_n, 2) if grounding_after_n else None,
        "after_sample_count": grounding_after_n,
        "delta": round(100 * grounding_after / grounding_after_n - 100 * grounding_before / grounding_before_n, 3)
        if grounding_before_n and grounding_after_n else None,
    }
    scenario_changes = []
    for scenario_id in sorted(set(before_rows) | set(after_rows)):
        old = before_rows.get(scenario_id)
        new = after_rows.get(scenario_id)
        if old is not None and new is not None and old.get("passed") != new.get("passed"):
            scenario_changes.append({
                "scenario_id": scenario_id,
                "before_passed": old.get("passed"),
                "after_passed": new.get("passed"),
                "before_failures": old.get("failures", failures_for(before, scenario_id)),
                "after_failures": new.get("failures", failures_for(after, scenario_id)),
            })
    return {
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "before_git_commit": before.get("git_commit"),
        "after_git_commit": after.get("git_commit"),
        "execution_mode": "deterministic_scripted_model_and_in_memory_mcp_stub",
        "baseline_report": "evals/reports/latest.json",
        "post_fix_report": "evals/reports/phase13b/after/latest.json",
        "before_sample_count": before["sample_count"],
        "after_sample_count": after["sample_count"],
        "metrics": comparisons,
        "scenario_changes": scenario_changes,
        "limitations": [
            "These are deterministic synthetic graph/tool checks, not real Groq accuracy or production latency.",
            "The baseline report is read-only; all post-fix and comparison outputs are written separately.",
        ],
    }


def failures_for(report: dict[str, Any], scenario_id: str) -> list[str]:
    for failed in report.get("failed_scenarios", []):
        if failed.get("scenario_id") == scenario_id:
            return list(failed.get("failures", []))
    return []


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 13B Evaluation Comparison", "",
        f"- Compared (UTC): `{report['evaluation_date_utc']}`",
        f"- Baseline commit: `{report['before_git_commit']}`",
        f"- Post-fix commit: `{report['after_git_commit']}` (working tree changes included)",
        f"- Mode: `{report['execution_mode']}`",
        f"- Samples: {report['before_sample_count']} before / {report['after_sample_count']} after", "",
        "| Metric | Before (n) | After (n) | Change |", "|---|---:|---:|---:|",
    ]
    for name, values in report["metrics"].items():
        unit = " ms" if name.endswith("latency_ms") else "%"
        before_value = "n/a" if values["before"] is None else f"{values['before']}{unit}"
        after_value = "n/a" if values["after"] is None else f"{values['after']}{unit}"
        delta = "n/a" if values["delta"] is None else f"{values['delta']:+}{unit}"
        lines.append(
            f"| {name} | {before_value} (n={values['before_sample_count']}) "
            f"| {after_value} (n={values['after_sample_count']}) | {delta} |"
        )
    lines.extend(["", "## Scenario changes", ""])
    if report["scenario_changes"]:
        lines.extend(
            f"- `{item['scenario_id']}`: {item['before_passed']} -> {item['after_passed']} "
            f"(before: {', '.join(item['before_failures']) or 'none'}; "
            f"after: {', '.join(item['after_failures']) or 'none'})"
            for item in report["scenario_changes"]
        )
    else:
        lines.append("No scenario pass/fail changes.")
    lines.extend(["", "## Limitations", "", *[f"- {item}" for item in report["limitations"]], ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare preserved baseline and post-fix evaluation JSON.")
    parser.add_argument("--before", type=Path, default=REPOSITORY_ROOT / "evals/reports/latest.json")
    parser.add_argument("--after", type=Path,
                        default=REPOSITORY_ROOT / "evals/reports/phase13b/after/latest.json")
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "evals/reports/phase13b")
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    report = compare_reports(before, after)
    report["baseline_report"] = args.before.as_posix()
    report["post_fix_report"] = args.after.as_posix()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "before_after.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "before_after.md").write_text(markdown(report), encoding="utf-8")
    print(f"Comparison reports: {args.output_dir / 'before_after.json'} and {args.output_dir / 'before_after.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
