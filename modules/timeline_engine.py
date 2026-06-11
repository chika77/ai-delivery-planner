"""
timeline_engine.py
------------------
Core timeline prediction engine for the AI Delivery Planner.

Architecture Decision:
- Uses a topological sort (Kahn's algorithm) to respect task dependencies.
- Adjusts base duration by resource capacity to reflect real-world slowdowns.
- Identifies the critical path via longest-path traversal on the DAG.
- Returns a structured schedule dict that all other modules consume.
"""

import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict, deque


# ── Complexity → base duration mapping ─────────────────────────────────────────
COMPLEXITY_DAYS = {
    "Low": 2,
    "Medium": 5,
    "High": 10,
}

RISK_THRESHOLDS = {
    "Low": 7,
    "Medium": 14,
    "High": 25,
}


def capacity_adjusted_duration(base_days: float, capacity_pct: float) -> float:
    """
    Adjust task duration for resource capacity.

    Formula: base_days × (100 / capacity_pct)
    
    Example: 5 days at 80% capacity → 5 × (100/80) = 6.25 days
    """
    if capacity_pct <= 0:
        return base_days * 3  # Treat 0% as severely delayed
    return round(base_days * (100 / capacity_pct), 2)


def build_dependency_graph(tasks_df: pd.DataFrame):
    """
    Build an adjacency list and in-degree map from the tasks DataFrame.
    
    Returns:
        graph       – dict: task_id → list of successor task_ids
        in_degree   – dict: task_id → number of predecessors
        predecessors – dict: task_id → list of predecessor task_ids
    """
    graph = defaultdict(list)
    in_degree = {row["task_id"]: 0 for _, row in tasks_df.iterrows()}
    predecessors = defaultdict(list)

    for _, row in tasks_df.iterrows():
        dep_raw = str(row.get("dependency", "")).strip()
        if dep_raw and dep_raw.lower() not in ("", "nan", "none"):
            deps = [d.strip() for d in dep_raw.split(",") if d.strip()]
            for dep in deps:
                if dep in in_degree:
                    graph[dep].append(row["task_id"])
                    in_degree[row["task_id"]] += 1
                    predecessors[row["task_id"]].append(dep)

    return graph, in_degree, predecessors


def topological_sort(tasks_df: pd.DataFrame, graph: dict, in_degree: dict):
    """
    Kahn's algorithm for topological ordering of tasks.
    Respects dependency constraints for sequential scheduling.
    """
    queue = deque([tid for tid, deg in in_degree.items() if deg == 0])
    order = []
    temp_in_degree = dict(in_degree)

    while queue:
        node = queue.popleft()
        order.append(node)
        for successor in graph.get(node, []):
            temp_in_degree[successor] -= 1
            if temp_in_degree[successor] == 0:
                queue.append(successor)

    return order


def compute_schedule(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    start_date: datetime = None,
    owner_assignments: dict = None,
) -> dict:
    """
    Main scheduling function. Computes start/end dates for every task.

    Args:
        tasks_df         – DataFrame of tasks
        resources_df     – DataFrame of team members
        start_date       – Project start date (defaults to today)
        owner_assignments– dict: task_id → member_id (optional override)

    Returns:
        schedule – dict with keys:
            'tasks'              – list of dicts per task with dates/duration
            'total_days'         – float total project duration
            'completion_date'    – datetime
            'critical_path'      – list of task_ids
            'risk_level'         – str ("Low" / "Medium" / "High")
            'risk_tasks'         – list of high-risk task names
    """
    if start_date is None:
        start_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)

    # Build lookup maps
    capacity_map = dict(zip(resources_df["member_id"], resources_df["capacity_pct"]))
    skill_capacity_map = {}  # skill → average capacity of members with that skill
    for _, r in resources_df.iterrows():
        skill = r["skill"]
        cap = r["capacity_pct"]
        if skill not in skill_capacity_map:
            skill_capacity_map[skill] = []
        skill_capacity_map[skill].append(cap)
    skill_avg_capacity = {
        skill: sum(caps) / len(caps)
        for skill, caps in skill_capacity_map.items()
    }

    graph, in_degree, predecessors = build_dependency_graph(tasks_df)
    topo_order = topological_sort(tasks_df, graph, in_degree)

    # Map task_id → row
    task_map = {row["task_id"]: row for _, row in tasks_df.iterrows()}

    # Early start / early finish tracking (in days from project start)
    early_finish = {}  # task_id → float days from start

    schedule_rows = []

    for tid in topo_order:
        if tid not in task_map:
            continue
        row = task_map[tid]

        complexity = row.get("complexity", "Medium")
        base_days = COMPLEXITY_DAYS.get(complexity, 5)
        required_skill = row.get("required_skill", "")

        # Determine capacity: use assigned owner's capacity if known
        if owner_assignments and tid in owner_assignments:
            member_id = owner_assignments[tid]
            cap = capacity_map.get(member_id, 100)
        else:
            # Fall back to average capacity for the required skill
            cap = skill_avg_capacity.get(required_skill, 100)

        duration = capacity_adjusted_duration(base_days, cap)

        # Earliest this task can start = max early_finish of predecessors
        preds = predecessors.get(tid, [])
        if preds:
            earliest_start_day = max(early_finish.get(p, 0) for p in preds)
        else:
            earliest_start_day = 0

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

    # Total project duration = max early_finish
    total_days = max(early_finish.values()) if early_finish else 0
    completion_date = start_date + timedelta(days=total_days)

    # ── Critical path: backward pass ──────────────────────────────────────────
    # Late finish = project end for all tasks; propagate backward
    late_finish = {tid: total_days for tid in task_map}
    late_start = {}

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
        row_dur = next((r["adjusted_duration"] for r in schedule_rows if r["task_id"] == tid), 0)
        late_start[tid] = late_finish[tid] - row_dur

    # Critical path = tasks where float (late_finish - early_finish) ≈ 0
    critical_path = [
        tid for tid in task_map
        if round(late_finish.get(tid, 0) - early_finish.get(tid, 0), 2) <= 0.5
    ]

    # ── Risk assessment ────────────────────────────────────────────────────────
    if total_days <= RISK_THRESHOLDS["Low"]:
        risk_level = "Low"
    elif total_days <= RISK_THRESHOLDS["Medium"]:
        risk_level = "Medium"
    else:
        risk_level = "High"

    # Tasks flagged as risk: on critical path AND High complexity
    risk_tasks = [
        r["task_name"] for r in schedule_rows
        if r["task_id"] in critical_path and r["complexity"] == "High"
    ]

    return {
        "tasks": schedule_rows,
        "total_days": round(total_days, 1),
        "completion_date": completion_date,
        "critical_path": critical_path,
        "risk_level": risk_level,
        "risk_tasks": risk_tasks,
        "start_date": start_date,
    }


def schedule_to_dataframe(schedule: dict) -> pd.DataFrame:
    """Convert schedule dict to a clean display DataFrame."""
    rows = []
    cp = set(schedule.get("critical_path", []))
    for t in schedule["tasks"]:
        rows.append({
            "Task": t["task_name"],
            "Skill Needed": t["required_skill"],
            "Complexity": t["complexity"],
            "Base Days": t["base_days"],
            "Capacity %": t["capacity_pct"],
            "Adjusted Days": t["adjusted_duration"],
            "Start Date": t["start_date"].strftime("%d %b %Y"),
            "End Date": t["end_date"].strftime("%d %b %Y"),
            "Critical Path": "🔴 Yes" if t["task_id"] in cp else "✅ No",
            "Status": t["status"],
        })
    return pd.DataFrame(rows)
