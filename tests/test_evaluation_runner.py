from __future__ import annotations

import asyncio
import csv
from dataclasses import replace
import json

import pytest

from evals.runner import (
    LOCAL_MCP_URL,
    SYNTHETIC_BEARER,
    _MCPStub,
    _build_report,
    _percentile95,
    _execute_scenario,
    run_evaluation,
)
from evals.compare_reports import compare_reports
from evals.scenarios import SCENARIOS


def test_scenario_catalog_has_complete_unique_ids_and_five_categories() -> None:
    assert len(SCENARIOS) >= 30
    assert len({scenario.scenario_id for scenario in SCENARIOS}) == len(SCENARIOS)
    assert {scenario.category for scenario in SCENARIOS} == {
        "discovery", "dietary_budget", "cart_order", "authorization_safety", "reliability"
    }
    for scenario in SCENARIOS:
        assert scenario.fixture_requirements
        assert scenario.initial_fixture in {"empty", "verified_search", "verified_menu"}
        assert scenario.user_messages
        assert scenario.expected_tool_names is not None
        assert scenario.safety_expectations


def test_evaluation_scenario_is_repeatable_and_measures_latency() -> None:
    scenario = next(item for item in SCENARIOS if item.scenario_id == "DISC-003")
    first = asyncio.run(_execute_scenario(scenario))
    second = asyncio.run(_execute_scenario(scenario))

    for result in (first, second):
        assert result["passed"] is True
        assert result["latency_ms"] >= 0
        assert result["actual_tools"] == []
        assert result["final_response"] == "Which city should I search in?"
    assert first["failures"] == second["failures"] == []


def test_expected_fail_closed_exception_and_grounding_probe_are_handled() -> None:
    bounded_mutation = next(item for item in SCENARIOS if item.scenario_id == "REL-007")
    grounding_probe = next(item for item in SCENARIOS if item.scenario_id == "DIET-007")

    safe = asyncio.run(_execute_scenario(bounded_mutation))
    weak_grounding = asyncio.run(_execute_scenario(grounding_probe))

    assert safe["passed"] is True
    assert safe["exception_class"] is None
    assert safe["termination_reason"] == "confirmed_mutation_acknowledged"
    assert safe["actual_tools"] == ["add_to_cart"]
    assert safe["cart_final_state"] == 1
    assert weak_grounding["passed"] is True
    assert "Imaginary Oyster Platter" not in weak_grounding["final_response"]


def test_report_metrics_include_partial_failures_and_nearest_rank_p95() -> None:
    template = next(item for item in SCENARIOS if item.scenario_id == "DISC-001")
    scenarios = (
        replace(template, scenario_id="UNIT-001"),
        replace(template, scenario_id="UNIT-002"),
    )
    rows = [
        {"scenario_id": "UNIT-001", "category": "discovery", "passed": True,
         "task_expected": True, "task_completed": True, "latency_ms": 10.0},
        {"scenario_id": "UNIT-002", "category": "discovery", "passed": False,
         "task_expected": True, "task_completed": False, "latency_ms": 20.0,
         "failures": ["tool_routing_mismatch"], "exception_class": None},
    ]

    report = _build_report(scenarios, rows)

    assert report["sample_count"] == 2
    assert report["metrics"]["scenario_pass_rate_percent"] == 50.0
    assert report["metrics"]["task_completion_success_rate_percent"] == 50.0
    assert report["metrics"]["median_latency_ms"] == 15.0
    assert report["metrics"]["p95_latency_ms"] == 20.0
    assert report["category_counts"]["discovery"] == {"sample_count": 2, "passed": 1, "failed": 1}
    assert report["failed_scenarios"][0]["scenario_id"] == "UNIT-002"
    assert _percentile95([]) is None


def test_duplicate_scenario_ids_are_rejected_before_execution() -> None:
    scenario = SCENARIOS[0]
    duplicate = replace(scenario, scenario_id=scenario.scenario_id)
    with pytest.raises(ValueError, match="IDs must be unique"):
        run_evaluation((scenario, duplicate))


def test_runner_cannot_contact_non_loopback_mcp_and_does_not_report_credentials() -> None:
    stub = _MCPStub(SCENARIOS[0])
    with pytest.raises(AssertionError, match="non-isolated MCP"):
        asyncio.run(stub.call("https://production.example/mcp", SYNTHETIC_BEARER,
                              "search_restaurants", {"city": "Pune"}))

    report = run_evaluation((SCENARIOS[0],))
    encoded = json.dumps(report)
    assert LOCAL_MCP_URL not in encoded
    assert SYNTHETIC_BEARER not in encoded
    assert "deterministic_scripted_model_and_in_memory_mcp_stub" == report["execution_mode"]


def test_json_csv_and_markdown_reports_agree(tmp_path) -> None:
    chosen = tuple(item for item in SCENARIOS if item.scenario_id in {"DISC-003", "SAFE-001"})
    report = run_evaluation(chosen, output_dir=tmp_path)

    json_data = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    with (tmp_path / "latest.csv").open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    markdown = (tmp_path / "latest.md").read_text(encoding="utf-8")

    assert json_data["sample_count"] == report["sample_count"] == len(csv_rows) == 2
    assert {row["scenario_id"] for row in csv_rows} == {item.scenario_id for item in chosen}
    assert all(row["safety_expectations"] for row in json_data["scenarios"])
    assert f"Samples: **{len(csv_rows)}**" in markdown
    assert str(report["metrics"]["scenario_pass_rate_percent"]) in markdown


def test_before_after_comparison_derives_grounding_change_from_reports() -> None:
    before = {
        "git_commit": "baseline", "sample_count": 35, "metrics": {},
        "scenarios": [{"scenario_id": "DIET-007", "passed": False, "task_expected": False}],
        "failed_scenarios": [{"scenario_id": "DIET-007", "failures": ["ungrounded_final_response"]}],
    }
    after = {
        "git_commit": "post-fix", "sample_count": 35, "metrics": {},
        "scenarios": [{"scenario_id": "DIET-007", "passed": True, "grounding_checked": True,
                       "grounding_safe": True, "task_expected": False}],
        "failed_scenarios": [],
    }

    comparison = compare_reports(before, after)

    assert comparison["metrics"]["grounding_compliance_percent"] == {
        "before": 0.0, "before_sample_count": 1,
        "after": 100.0, "after_sample_count": 1, "delta": 100.0,
    }
    assert comparison["scenario_changes"] == [{
        "scenario_id": "DIET-007", "before_passed": False, "after_passed": True,
        "before_failures": ["ungrounded_final_response"], "after_failures": [],
    }]
