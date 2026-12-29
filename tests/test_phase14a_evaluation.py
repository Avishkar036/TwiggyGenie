from __future__ import annotations

import asyncio
import json

from evals.phase14a_challenging import (
    _run,
    build_challenges,
    run_challenges,
    write_reports,
)


def test_phase14a_challenge_ids_are_unique_and_synthetic() -> None:
    challenges = build_challenges()
    assert len(challenges) >= 8
    assert len({item.scenario_id for item in challenges}) == len(challenges)
    assert all("synthetic" not in item.prompt.casefold() or item.messages for item in challenges)
    assert all(item.messages and item.expected_tool in {"get_menu", "search_restaurants"}
               for item in challenges)


def test_phase14a_representative_scenario_is_deterministic() -> None:
    scenario = next(item for item in build_challenges() if item.scenario_id == "DIET-14A-01")
    first = asyncio.run(_run(scenario))
    second = asyncio.run(_run(scenario))
    assert first["passed"] is True
    assert second["passed"] is True
    assert first["failures"] == second["failures"] == []
    assert first["tool_routing_correct"] is True


def test_phase14a_metrics_and_three_report_formats_agree(tmp_path) -> None:
    report = run_challenges()
    assert report["sample_count"] == len(build_challenges())
    assert report["metrics"]["scenario_pass_rate_percent"] == 100.0
    assert report["metrics"]["tool_evidence_routing_accuracy_percent"] == 100.0
    write_reports(report, tmp_path)
    json_report = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    csv_text = (tmp_path / "latest.csv").read_text(encoding="utf-8")
    markdown = (tmp_path / "latest.md").read_text(encoding="utf-8")
    assert len(json_report["scenarios"]) == report["sample_count"]
    assert "DIET-14A-01" in csv_text
    assert str(report["metrics"]["scenario_pass_rate_percent"]) in markdown
    assert "not a Groq quality evaluation" in " ".join(report["limitations"])
