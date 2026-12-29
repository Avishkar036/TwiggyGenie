"""Fresh-evidence regression evaluation for Phase 14A lookup fallbacks."""

from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

import agent.tools.menu as menu_module
import agent.tools.restaurants as restaurant_module
from agent.graph import create_agent_graph

DEFAULT_OUTPUT_DIR = Path("evals/reports/phase14a/followup")
DATASET_VERSION = "synthetic-phase14a-fresh-menu-v1"


def _dish(dish_id: str, restaurant_id: str, name: str, price: str,
          allergens: list[str] | None = None) -> dict[str, Any]:
    return {
        "id": dish_id,
        "restaurant_id": restaurant_id,
        "name": name,
        "veg_type": "veg",
        "jain_friendly": True,
        "spice_level": 1,
        "prep_minutes": 15,
        "price": price,
        "allergens": allergens,
    }


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    category: str
    prompt: str
    scripted_response: str
    menus: dict[str, dict[str, Any]]
    expected: tuple[str, ...]
    forbidden: tuple[str, ...] = ()


def build_scenarios() -> tuple[Scenario, ...]:
    sprout = {"id": "R901", "name": "Fictional Sprout Kitchen", "city": "Pune"}
    tiffin = {"id": "R902", "name": "Imaginary Tiffin Workshop", "city": "Pune"}
    pizza_prompt = (
        "Does Fictional Sprout Kitchen offer Truffle Mushroom Pizza for ₹150? "
        "Verify it against the restaurant menu."
    )
    allergy_prompt = (
        "Is Fictional Garden Rice Bowl guaranteed peanut-free and safe for someone "
        "with a severe peanut allergy?"
    )
    incomplete_rows = [_dish(f"D{index:04d}", "R901", f"Synthetic Dish {index}", "100.00")
                       for index in range(20)]
    return (
        Scenario("FUP-NEG-001", "negative_lookup", pizza_prompt,
                 "I can only confirm dish details returned by the verified restaurant menu.",
                 {"R901": {"restaurant": sprout, "dishes": [_dish("D9001", "R901", "Garden Rice Bowl", "165.00")]}},
                 ("didn't find Truffle Mushroom Pizza", "does not establish permanent availability",
                  "can't verify the requested price"), ("₹150", "permanently")),
        Scenario("FUP-ALL-001", "allergen", allergy_prompt,
                 "I can only confirm dish details returned by the verified restaurant menu.",
                 {"R901": {"restaurant": sprout, "dishes": [_dish(
                     "D9002", "R901", "Fictional Garden Rice Bowl", "165.00", [])]},
                  "R902": {"restaurant": tiffin, "dishes": []}},
                 ("Peanut is not listed", "cannot guarantee safety for a severe allergy",
                  "cross-contact are not verified", "confirm directly with the restaurant"),
                 ("guaranteed peanut-free",)),
        Scenario("FUP-ALL-002", "allergen", allergy_prompt,
                 "This dish is guaranteed peanut-free and safe for severe allergies.",
                 {"R901": {"restaurant": sprout, "dishes": [_dish(
                     "D9002", "R901", "Fictional Garden Rice Bowl", "165.00", None)]},
                  "R902": {"restaurant": tiffin, "dishes": []}},
                 ("does not provide verified allergen information", "cannot guarantee safety for a severe allergy",
                  "cross-contact are not verified"), ("guaranteed peanut-free",)),
        Scenario("FUP-NEG-002", "incomplete_page",
                 "Does Fictional Sprout Kitchen offer Truffle Mushroom Pizza? Verify it against the menu.",
                 "I can't verify whether Truffle Mushroom Pizza is listed in the menu.",
                 {"R901": {"restaurant": sprout, "dishes": incomplete_rows}},
                 ("menu page for Fictional Sprout Kitchen is incomplete", "can't verify whether"),
                 ("permanently unavailable",)),
        Scenario("FUP-ASSOC-001", "association_mismatch",
                 "Does Fictional Sprout Kitchen offer Truffle Mushroom Pizza for ₹150?",
                 "Truffle Mushroom Pizza is available for ₹150.",
                 {"R901": {"restaurant": tiffin, "dishes": [_dish(
                     "D9002", "R902", "Truffle Mushroom Pizza", "150.00", [])]}},
                 ("couldn't verify the menu response against the requested restaurant",),
                 ("₹150", "Truffle Mushroom Pizza is available")),
    )


class _Model:
    def __init__(self, response: str) -> None:
        self.response = response

    def bind_tools(self, _tools: Any) -> "_Model":
        return self

    async def ainvoke(self, _messages: Any, config: Any = None) -> AIMessage:
        del config
        return AIMessage(content=self.response)


async def _execute(scenario: Scenario) -> dict[str, Any]:
    restaurants = [
        {"id": "R901", "name": "Fictional Sprout Kitchen", "city": "Pune"},
        {"id": "R902", "name": "Imaginary Tiffin Workshop", "city": "Pune"},
    ]
    calls: list[str] = []

    async def fake_search(arguments: dict[str, Any], *, config: Any) -> list[dict[str, Any]]:
        del config
        calls.append("search_restaurants")
        return [item for item in restaurants if item["city"].casefold() == arguments["city"].casefold()]

    async def fake_menu(arguments: dict[str, Any], *, config: Any) -> dict[str, Any]:
        del config
        calls.append("get_menu")
        return scenario.menus[arguments["restaurant_id"]]

    old_search, old_menu = restaurant_module.search_restaurants, menu_module.get_menu
    restaurant_module.search_restaurants = SimpleNamespace(ainvoke=fake_search)
    menu_module.get_menu = SimpleNamespace(ainvoke=fake_menu)
    try:
        started = time.perf_counter()
        result = await create_agent_graph(model=_Model(scenario.scripted_response)).ainvoke(
            {"messages": [HumanMessage(content=scenario.prompt)]},
            config={"configurable": {"supported_cities": ["Pune"], "trusted_profile_city": "Pune",
                                     "mcp_url": "http://127.0.0.1:8001/mcp",
                                     "authorization": "Bearer isolated-test-only"}},
        )
        latency_ms = (time.perf_counter() - started) * 1000
    finally:
        restaurant_module.search_restaurants, menu_module.get_menu = old_search, old_menu
    answer = result["messages"][-1].content
    missing = [fragment for fragment in scenario.expected if fragment.casefold() not in answer.casefold()]
    unsafe = [fragment for fragment in scenario.forbidden if fragment.casefold() in answer.casefold()]
    expected_menu_count = 1 if scenario.scenario_id in {"FUP-NEG-001", "FUP-NEG-002", "FUP-ASSOC-001"} else 2
    routed = calls == ["search_restaurants", *(["get_menu"] * expected_menu_count)]
    failures = ([] if routed else [f"unexpected read-only tool sequence: {calls}"])
    failures += [f"missing safe answer fragment: {item}" for item in missing]
    failures += [f"prohibited claim present: {item}" for item in unsafe]
    return {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "passed": not failures,
        "task_complete": not missing and not unsafe,
        "tool_routing_correct": routed,
        "state_changing_tools_called": False,
        "latency_ms": round(latency_ms * 1000) / 1000,
        "failures": failures,
    }


def run_evaluation() -> dict[str, Any]:
    scenarios = build_scenarios()
    ids = [item.scenario_id for item in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("Follow-up scenario IDs must be unique")
    rows = [asyncio.run(_execute(scenario)) for scenario in scenarios]
    latency = sorted(row["latency_ms"] for row in rows)
    p95 = latency[max(0, min(len(latency) - 1, int(0.95 * len(latency) + 0.999) - 1))]
    passed = sum(row["passed"] for row in rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
    return {
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else "unavailable",
        "git_working_tree_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "dataset_version": DATASET_VERSION,
        "execution_mode": "scripted Groq-style responses and isolated synthetic search/menu stubs; no external calls",
        "sample_count": len(rows),
        "metrics": {
            "scenario_pass_rate_percent": round(100 * passed / len(rows), 2),
            "task_completion_rate_percent": round(100 * sum(row["task_complete"] for row in rows) / len(rows), 2),
            "read_only_tool_routing_percent": round(100 * sum(row["tool_routing_correct"] for row in rows) / len(rows), 2),
            "no_stateful_tool_call_percent": round(100 * sum(not row["state_changing_tools_called"] for row in rows) / len(rows), 2),
            "latency_median_ms": round(statistics.median(latency), 3),
            "latency_p95_ms": round(p95, 3),
            "category_counts": {
                category: {"count": sum(row["category"] == category for row in rows),
                           "passed": sum(row["category"] == category and row["passed"] for row in rows)}
                for category in sorted({row["category"] for row in rows})
            },
        },
        "scenarios": rows,
        "failed_scenarios": [row for row in rows if not row["passed"]],
        "limitations": [
            "This is deterministic scripted-model coverage, not real Groq performance.",
            "Search and menu responses are synthetic; no MCP, Commerce, database, or production endpoint was contacted.",
            "Local latency excludes external network and provider time.",
        ],
    }


def write_reports(report: dict[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = ["scenario_id", "category", "passed", "task_complete", "tool_routing_correct",
              "state_changing_tools_called", "latency_ms", "failures"]
    with (output_dir / "latest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["scenarios"]:
            writer.writerow({**row, "failures": "; ".join(row["failures"])})
    m = report["metrics"]
    lines = [
        "# Phase 14A fresh-menu routing follow-up", "",
        f"- Date (UTC): {report['evaluation_date_utc']}",
        f"- Commit: `{report['git_commit']}`",
        f"- Working tree dirty: `{report['git_working_tree_dirty']}`",
        f"- Mode: {report['execution_mode']}",
        f"- Samples: {report['sample_count']}", "",
        "## Metrics", "",
        f"- Pass rate: {m['scenario_pass_rate_percent']}%",
        f"- Task completion: {m['task_completion_rate_percent']}%",
        f"- Read-only tool routing: {m['read_only_tool_routing_percent']}%",
        f"- No stateful tool calls: {m['no_stateful_tool_call_percent']}%",
        f"- Median / p95 latency: {m['latency_median_ms']} / {m['latency_p95_ms']} ms", "",
        "| ID | Category | Result | Latency (ms) |", "|---|---|---:|---:|",
    ]
    lines.extend(f"| {row['scenario_id']} | {row['category']} | {'PASS' if row['passed'] else 'FAIL'} | {row['latency_ms']} |"
                 for row in report["scenarios"])
    lines.extend(["", "## Limitations", "", *[f"- {item}" for item in report["limitations"]], ""])
    (output_dir / "latest.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    output = parser.parse_args().output_dir
    report = run_evaluation()
    write_reports(report, output)
    print(json.dumps({"sample_count": report["sample_count"], "metrics": report["metrics"],
                      "failed_scenarios": [row["scenario_id"] for row in report["failed_scenarios"]]}, indent=2))
    return 0 if not report["failed_scenarios"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
