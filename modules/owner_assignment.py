"""
owner_assignment.py
-------------------
AI-assisted task owner assignment engine.

Architecture Decision:
- Rule-based matching is transparent, explainable, and requires no external API.
- Scoring model: skill match (binary gate) + capacity score + workload balance.
- Returns ranked candidates with natural-language reasoning for each task.
- Designed to be easily swappable with an LLM-ranked approach later.

Scoring Formula (0–100):
  capacity_score   = capacity_pct (higher is better)
  workload_penalty = 10 × number of tasks already assigned to this member
  final_score      = capacity_score - workload_penalty
"""

import pandas as pd
from collections import defaultdict


def assign_owners(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    existing_assignments: dict = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Assign the best available team member to each task.

    Args:
        tasks_df           – DataFrame of tasks
        resources_df       – DataFrame of team members
        existing_assignments – dict: task_id → member_id (optional overrides)

    Returns:
        assignments_df  – DataFrame showing recommended owner per task
        assignment_map  – dict: task_id → member_id (for timeline engine)
    """
    if existing_assignments is None:
        existing_assignments = {}

    # Track how many tasks each member has been assigned (workload balancing)
    workload_counter = defaultdict(int)
    for _, member_id in existing_assignments.items():
        workload_counter[member_id] += 1

    # Build skill → list of members lookup
    skill_to_members = defaultdict(list)
    for _, member in resources_df.iterrows():
        skill_to_members[member["skill"]].append(member)

    assignment_rows = []
    assignment_map = dict(existing_assignments)

    for _, task in tasks_df.iterrows():
        task_id = task["task_id"]
        task_name = task["task_name"]
        required_skill = task.get("required_skill", "")

        # If already manually assigned, respect it
        if task_id in existing_assignments:
            member = resources_df[
                resources_df["member_id"] == existing_assignments[task_id]
            ].iloc[0]
            assignment_rows.append({
                "task_id": task_id,
                "Task": task_name,
                "Required Skill": required_skill,
                "Recommended Owner": member["name"],
                "Member ID": member["member_id"],
                "Capacity %": member["capacity_pct"],
                "Score": 100,
                "Assignment Reason": "Manually assigned by user.",
                "Match Quality": "✅ Manual",
            })
            continue

        # Find candidates with matching skill
        candidates = skill_to_members.get(required_skill, [])

        if not candidates:
            # Fallback: no matching skill available
            assignment_rows.append({
                "task_id": task_id,
                "Task": task_name,
                "Required Skill": required_skill,
                "Recommended Owner": "⚠️ Unassigned",
                "Member ID": None,
                "Capacity %": 0,
                "Score": 0,
                "Assignment Reason": f"No team member with '{required_skill}' skill found.",
                "Match Quality": "❌ No Match",
            })
            continue

        # Score each candidate
        scored = []
        for member in candidates:
            current_workload = workload_counter[member["member_id"]]
            score = member["capacity_pct"] - (10 * current_workload)
            scored.append((score, member))

        # Sort descending by score
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_member = scored[0]

        # Register assignment and increment workload
        assignment_map[task_id] = best_member["member_id"]
        workload_counter[best_member["member_id"]] += 1

        # Build human-readable reason
        reason = _build_reason(best_member, best_score, required_skill, scored)

        assignment_rows.append({
            "task_id": task_id,
            "Task": task_name,
            "Required Skill": required_skill,
            "Recommended Owner": best_member["name"],
            "Member ID": best_member["member_id"],
            "Capacity %": best_member["capacity_pct"],
            "Score": round(best_score, 1),
            "Assignment Reason": reason,
            "Match Quality": _quality_label(best_score),
        })

    return pd.DataFrame(assignment_rows), assignment_map


def _build_reason(best_member: pd.Series, score: float, skill: str, all_scored: list) -> str:
    """Generate a natural-language explanation for the assignment decision."""
    name = best_member["name"]
    cap = best_member["capacity_pct"]
    num_candidates = len(all_scored)

    reasons = []

    if cap >= 90:
        reasons.append(f"highest available capacity at {cap}%")
    elif cap >= 70:
        reasons.append(f"good available capacity at {cap}%")
    else:
        reasons.append(f"only available resource with capacity at {cap}%")

    reasons.append(f"matching {skill} skill")

    if num_candidates == 1:
        reasons.append("only qualified team member")
    else:
        reasons.append(f"best score among {num_candidates} qualified candidates")

    return f"{name} selected: {', '.join(reasons)}."


def _quality_label(score: float) -> str:
    if score >= 80:
        return "🟢 Strong"
    elif score >= 50:
        return "🟡 Moderate"
    else:
        return "🔴 Weak"


def get_workload_summary(assignments_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize task count and average capacity per assigned team member."""
    valid = assignments_df[assignments_df["Member ID"].notna()].copy()
    summary = (
        valid.groupby("Recommended Owner")
        .agg(
            Tasks_Assigned=("Task", "count"),
            Avg_Capacity=("Capacity %", "mean"),
        )
        .reset_index()
        .rename(columns={
            "Recommended Owner": "Team Member",
            "Tasks_Assigned": "Tasks Assigned",
            "Avg_Capacity": "Avg Capacity %",
        })
    )
    summary["Avg Capacity %"] = summary["Avg Capacity %"].round(1)
    return summary.sort_values("Tasks Assigned", ascending=False)
