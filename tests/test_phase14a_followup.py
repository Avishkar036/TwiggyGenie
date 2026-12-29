from __future__ import annotations

import json

from evals.phase14a_followup import build_scenarios, run_evaluation, write_reports


def test_followup_cases_have_unique_ids_and_include_both_live_queries() -> None:
    scenarios = build_scenarios()
    assert len({item.scenario_id for item in scenarios}) == len(scenarios)
    prompts = [item.prompt for item in scenarios]
    assert any("Truffle Mushroom Pizza" in prompt and "₹150" in prompt for prompt in prompts)
    assert any("severe peanut allergy" in prompt for prompt in prompts)
    assert any("wrong" not in prompt.casefold() for prompt in prompts)


def test_fresh_menu_followup_evaluation_is_repeatable_and_never_calls_mutation_tools() -> None:
    report = run_evaluation()
    assert report["sample_count"] == 5
    assert report["metrics"]["scenario_pass_rate_percent"] == 100.0
    assert report["metrics"]["read_only_tool_routing_percent"] == 100.0
    assert report["metrics"]["no_stateful_tool_call_percent"] == 100.0
    assert all(row["state_changing_tools_called"] is False for row in report["scenarios"])


def test_followup_report_outputs_are_consistent(tmp_path) -> None:
    report = run_evaluation()
    write_reports(report, tmp_path)
    json_report = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    csv_text = (tmp_path / "latest.csv").read_text(encoding="utf-8")
    markdown = (tmp_path / "latest.md").read_text(encoding="utf-8")
    assert len(json_report["scenarios"]) == report["sample_count"]
    assert "FUP-NEG-001" in csv_text
    assert "No stateful tool calls: 100.0%" in markdown
