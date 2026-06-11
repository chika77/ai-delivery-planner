"""
scenario_simulator.py
----------------------
Delivery scenario planning module for the AI Delivery Planner.

Architecture Decision:
- Each scenario mutates a copy of the base DataFrames, then re-runs the
  timeline engine. This keeps simulation logic decoupled from prediction.
- Four canonical scenarios mirror common real-world PM disruptions.
- Returns both base and simulated schedules for side-by-side comparison.

Scenarios:
  A – Resource Unavailable   : Remove a team member entirely
  B – Task Delayed           : Add a delay buffer to a specific task
  C – Additional Team Member : Inject a new resource with given skill/capacity
  D – Capacity Reduction     : Reduce a team member's capacity percentage
"""

import pandas as pd
from datetime import datetime
from modules.timeline_engine import compute_schedule
from modules.owner_assignment import assign_owners


# ── Scenario A: Resource Unavailable ──────────────────────────────────────────

def scenario_resource_unavailable(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    member_name: str,
    start_date: datetime,
) -> dict:
    """
    Simulate removing a team member entirely.
    Tasks assigned to them are re-assigned to remaining members.
    """
    modified_resources = resources_df[
        resources_df["name"] != member_name
    ].copy().reset_index(drop=True)

    _, assignment_map = assign_owners(tasks_df, modified_resources)
    schedule = compute_schedule(tasks_df, modified_resources, start_date, assignment_map)
    schedule["scenario_label"] = f"Resource Unavailable: {member_name} removed"
    schedule["scenario_type"] = "A"
    return schedule


# ── Scenario B: Task Delayed ───────────────────────────────────────────────────

def scenario_task_delayed(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    task_name: str,
    delay_days: int,
    start_date: datetime,
) -> dict:
    """
    Simulate an external delay added to a specific task's duration.
    Achieved by bumping the task's complexity to force recalculation.
    """
    modified_tasks = tasks_df.copy()

    # Inject delay by adding a synthetic 'delay_buffer' column used in engine
    # We directly patch the complexity to add buffer days via a new column
    mask = modified_tasks["task_name"] == task_name
    if mask.any():
        modified_tasks.loc[mask, "delay_buffer"] = delay_days
    else:
        modified_tasks["delay_buffer"] = 0

    # Patch the timeline engine to respect delay_buffer
    _, assignment_map = assign_owners(modified_tasks, resources_df)

    # Temporarily patch complexity days with buffer
    patched_tasks = modified_tasks.copy()
    if "delay_buffer" in patched_tasks.columns:
        # Convert delay buffer into effective complexity bump
        for idx, row in patched_tasks.iterrows():
            buf = row.get("delay_buffer", 0)
            if buf and buf > 0:
                # Store original complexity label; increase base days directly
                # by upgrading complexity to encode the extra days
                patched_tasks.at[idx, "_extra_days"] = buf

    schedule = _compute_with_extra_days(patched_tasks, resources_df, start_date, assignment_map)
    schedule["scenario_label"] = f"Task Delayed: '{task_name}' +{delay_days} days"
    schedule["scenario_type"] = "B"
    return schedule


def _compute_with_extra_days(tasks_df, resources_df, start_date, owner_assignments):
    """Helper: compute schedule respecting _extra_days column."""
    from modules.timeline_engine import (
        COMPLEXITY_DAYS, build_dependency_graph, topological_sort,
        capacity_adjusted_duration
    )
    from datetime import timedelta
    from collections import defaultdict

    capacity_map = dict(zip(resources_df["member_id"], resources_df["capacity_pct"]))
    skill_capacity_map = defaultdict(list)
    for _, r in resources_df.iterrows():
        skill_capacity_map[r["skill"]].append(r["capacity_pct"])
    skill_avg_capacity = {
        s: sum(c) / len(c) for s, c in skill_capacity_map.items()
    }

    graph, in_degree, predecessors = build_dependency_graph(tasks_df)
    topo_order = topological_sort(tasks_df, graph, in_degree)
    task_map = {row["task_id"]: row for _, row in tasks_df.iterrows()}

    early_finish = {}
    schedule_rows = []

    for tid in topo_order:
        if tid not in task_map:
            continue
        row = task_map[tid]
        complexity = row.get("complexity", "Medium")
        base_days = COMPLEXITY_DAYS.get(complexity, 5)
        extra = row.get("_extra_days", 0)
        try:
            extra = float(extra) if extra and str(extra) not in ("nan", "None", "") else 0.0
        except (ValueError, TypeError):
            extra = 0.0
        base_days += extra

        required_skill = row.get("required_skill", "")
        if owner_assignments and tid in owner_assignments:
            cap = capacity_map.get(owner_assignments[tid], 100)
        else:
            cap = skill_avg_capacity.get(required_skill, 100)

        duration = capacity_adjusted_duration(base_days, cap)

        preds = predecessors.get(tid, [])
        earliest_start_day = max((early_finish.get(p, 0) for p in preds), default=0)
        earliest_finish_day = earliest_start_day + duration
        early_finish[tid] = earliest_finish_day

        task_start = start_date + timedelta(days=earliest_start_day)
        task_end = start_date + timedelta(days=earliest_finish_day)

        schedule_rows.append({
            "task_id": tid,
            "task_name": row["task_name"],
            "complexity": complexity,
            "required_skill": required_skill,
            "base_days": base_days,
            "capacity_pct": round(cap, 1),
            "adjusted_duration": duration,
            "start_day": earliest_start_day,
            "end_day": earliest_finish_day,
            "start_date": task_start,
            "end_date": task_end,
            "status": row.get("status", "Not Started"),
        })

    total_days = max(early_finish.values()) if early_finish else 0
    completion_date = start_date + timedelta(days=total_days)

    # Critical path
    late_finish = {tid: total_days for tid in task_map}
    for tid in reversed(topo_order):
        if tid not in task_map:
            continue
        successors = graph.get(tid, [])
        if successors:
            late_finish[tid] = min(
                late_finish.get(s, total_days) - (
                    next((r["adjusted_duration"] for r in schedule_rows if r["task_id"] == s), 0)
                )
                for s in successors
            )
    critical_path = [
        tid for tid in task_map
        if round(late_finish.get(tid, 0) - early_finish.get(tid, 0), 2) <= 0.5
    ]

    total_d = round(total_days, 1)
    risk_level = "Low" if total_d <= 7 else ("Medium" if total_d <= 14 else "High")
    risk_tasks = [r["task_name"] for r in schedule_rows if r["task_id"] in critical_path and r["complexity"] == "High"]

    return {
        "tasks": schedule_rows,
        "total_days": total_d,
        "completion_date": completion_date,
        "critical_path": critical_path,
        "risk_level": risk_level,
        "risk_tasks": risk_tasks,
        "start_date": start_date,
    }


# ── Scenario C: Additional Team Member ────────────────────────────────────────

def scenario_add_team_member(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    new_name: str,
    new_skill: str,
    new_capacity: float,
    start_date: datetime,
) -> dict:
    """
    Simulate adding a new team member with a given skill and capacity.
    Re-runs assignment and scheduling with the expanded team.
    """
    new_id = f"M{len(resources_df) + 1:03d}"
    new_row = pd.DataFrame([{
        "member_id": new_id,
        "name": new_name,
        "skill": new_skill,
        "capacity_pct": new_capacity,
        "role": "Additional Resource",
        "timezone": "GST",
    }])
    modified_resources = pd.concat([resources_df, new_row], ignore_index=True)

    _, assignment_map = assign_owners(tasks_df, modified_resources)
    schedule = compute_schedule(tasks_df, modified_resources, start_date, assignment_map)
    schedule["scenario_label"] = f"Additional Member: {new_name} ({new_skill}, {new_capacity}%)"
    schedule["scenario_type"] = "C"
    return schedule


# ── Scenario D: Capacity Reduction ────────────────────────────────────────────

def scenario_capacity_reduction(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    member_name: str,
    new_capacity: float,
    start_date: datetime,
) -> dict:
    """
    Simulate reducing a team member's available capacity (e.g., part-time, sick leave).
    """
    modified_resources = resources_df.copy()
    mask = modified_resources["name"] == member_name
    if mask.any():
        modified_resources.loc[mask, "capacity_pct"] = new_capacity

    _, assignment_map = assign_owners(tasks_df, modified_resources)
    schedule = compute_schedule(tasks_df, modified_resources, start_date, assignment_map)
    schedule["scenario_label"] = (
        f"Capacity Reduction: {member_name} reduced to {new_capacity}%"
    )
    schedule["scenario_type"] = "D"
    return schedule


# ── Comparison Helper ──────────────────────────────────────────────────────────

def build_comparison_table(base: dict, simulated: dict) -> pd.DataFrame:
    """Build a clean side-by-side comparison of base vs simulated schedule."""
    delta_days = simulated["total_days"] - base["total_days"]
    delta_label = f"+{delta_days:.1f}" if delta_days > 0 else f"{delta_days:.1f}"

    rows = [
        {
            "Metric": "Total Project Duration",
            "Base Plan": f"{base['total_days']} days",
            "Simulated Plan": f"{simulated['total_days']} days",
            "Delta": f"{delta_label} days",
        },
        {
            "Metric": "Predicted Completion Date",
            "Base Plan": base["completion_date"].strftime("%d %b %Y"),
            "Simulated Plan": simulated["completion_date"].strftime("%d %b %Y"),
            "Delta": f"{int(delta_days)} calendar days",
        },
        {
            "Metric": "Risk Level",
            "Base Plan": base["risk_level"],
            "Simulated Plan": simulated["risk_level"],
            "Delta": "—",
        },
        {
            "Metric": "Critical Path Tasks",
            "Base Plan": str(len(base["critical_path"])),
            "Simulated Plan": str(len(simulated["critical_path"])),
            "Delta": str(len(simulated["critical_path"]) - len(base["critical_path"])),
        },
    ]
    return pd.DataFrame(rows)
