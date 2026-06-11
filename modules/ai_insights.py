"""
ai_insights.py
--------------
AI Insights Panel for the AI Delivery Planner.

Architecture Decision:
- Rule-based insight generation runs offline with zero API cost.
- The LLM integration layer (OpenAI / Gemini) is stub-ready: swap
  `_generate_rule_based_insights()` with `_call_openai()` or
  `_call_gemini()` by setting INSIGHTS_MODE = "llm".
- Prompt templates are pre-written and tested for easy plug-in.
- Insights are categorized: Risk, Resource, Timeline, Recommendation.
"""

import pandas as pd
from datetime import datetime
from typing import Optional


INSIGHTS_MODE = "rule_based"  # Change to "openai" or "gemini" when ready


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def generate_insights(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    schedule: dict,
    assignments_df: pd.DataFrame,
    api_key: Optional[str] = None,
) -> list[dict]:
    """
    Generate AI-powered insights about the project plan.

    Returns a list of insight dicts:
        {
            "category": str,   # "Risk" | "Resource" | "Timeline" | "Recommendation"
            "icon":     str,   # emoji for display
            "title":    str,
            "detail":   str,
        }
    """
    if INSIGHTS_MODE == "openai" and api_key:
        return _call_openai(tasks_df, resources_df, schedule, assignments_df, api_key)
    elif INSIGHTS_MODE == "gemini" and api_key:
        return _call_gemini(tasks_df, resources_df, schedule, assignments_df, api_key)
    else:
        return _generate_rule_based_insights(tasks_df, resources_df, schedule, assignments_df)


# ══════════════════════════════════════════════════════════════════════════════
# Rule-based insight engine (production-quality, no API required)
# ══════════════════════════════════════════════════════════════════════════════

def _generate_rule_based_insights(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    schedule: dict,
    assignments_df: pd.DataFrame,
) -> list[dict]:
    insights = []

    task_rows = schedule.get("tasks", [])
    critical_path = set(schedule.get("critical_path", []))
    total_days = schedule.get("total_days", 0)
    risk_level = schedule.get("risk_level", "Unknown")

    # ── 1. Critical path risk ────────────────────────────────────────────────
    cp_tasks = [t for t in task_rows if t["task_id"] in critical_path]
    high_cp = [t for t in cp_tasks if t["complexity"] == "High"]

    if high_cp:
        names = ", ".join([t["task_name"] for t in high_cp[:2]])
        insights.append({
            "category": "Risk",
            "icon": "🔴",
            "title": "Critical Path High-Risk Tasks",
            "detail": (
                f"{names} {'are' if len(high_cp) > 1 else 'is'} on the critical path with "
                f"High complexity. Any delay here directly extends the project delivery date."
            ),
        })

    # ── 2. Timeline risk ─────────────────────────────────────────────────────
    if risk_level == "High":
        insights.append({
            "category": "Timeline",
            "icon": "⚠️",
            "title": "Extended Project Timeline Detected",
            "detail": (
                f"The predicted project duration is {total_days} days, which is classified as "
                f"High risk. Consider phasing delivery or parallelising independent tasks."
            ),
        })
    elif risk_level == "Medium":
        insights.append({
            "category": "Timeline",
            "icon": "🟡",
            "title": "Moderate Timeline Length",
            "detail": (
                f"Project duration is {total_days} days (Medium risk). "
                f"Monitor critical path tasks weekly to avoid schedule slippage."
            ),
        })

    # ── 3. Low-capacity resource bottleneck ───────────────────────────────────
    low_cap_members = resources_df[resources_df["capacity_pct"] < 80]
    for _, member in low_cap_members.iterrows():
        assigned_tasks = assignments_df[
            assignments_df["Recommended Owner"] == member["name"]
        ]
        if len(assigned_tasks) > 0:
            insights.append({
                "category": "Resource",
                "icon": "👤",
                "title": f"Capacity Bottleneck: {member['name']}",
                "detail": (
                    f"{member['name']} is operating at only {member['capacity_pct']}% capacity "
                    f"and is assigned {len(assigned_tasks)} task(s). "
                    f"This may create delays in {member['skill']} deliverables."
                ),
            })

    # ── 4. Unassigned tasks ───────────────────────────────────────────────────
    unassigned = assignments_df[assignments_df["Recommended Owner"] == "⚠️ Unassigned"]
    if not unassigned.empty:
        task_names = ", ".join(unassigned["Task"].tolist()[:3])
        insights.append({
            "category": "Risk",
            "icon": "🚨",
            "title": "Unassigned Tasks Detected",
            "detail": (
                f"{len(unassigned)} task(s) could not be assigned due to missing skills: "
                f"{task_names}. Consider hiring or upskilling team members."
            ),
        })

    # ── 5. Skill concentration risk ───────────────────────────────────────────
    skill_counts = resources_df.groupby("skill")["member_id"].count()
    single_skill = skill_counts[skill_counts == 1].index.tolist()
    if single_skill:
        for skill in single_skill[:2]:
            insights.append({
                "category": "Risk",
                "icon": "⚡",
                "title": f"Single Point of Failure: {skill}",
                "detail": (
                    f"Only one team member covers {skill}. If they become unavailable, "
                    f"all {skill} tasks will be blocked. Consider cross-training or backup resourcing."
                ),
            })

    # ── 6. Workload imbalance ─────────────────────────────────────────────────
    workload = assignments_df[assignments_df["Member ID"].notna()]
    workload_counts = workload.groupby("Recommended Owner").size()
    if len(workload_counts) > 1:
        max_load = workload_counts.max()
        min_load = workload_counts.min()
        if max_load - min_load >= 3:
            overloaded = workload_counts.idxmax()
            insights.append({
                "category": "Resource",
                "icon": "⚖️",
                "title": "Workload Imbalance Detected",
                "detail": (
                    f"{overloaded} has {max_load} assigned tasks while the least-loaded member "
                    f"has {min_load}. Consider redistributing tasks to reduce delivery risk."
                ),
            })

    # ── 7. Parallelisation opportunity ───────────────────────────────────────
    independent_tasks = [
        t for t in task_rows
        if not str(tasks_df.loc[tasks_df["task_id"] == t["task_id"], "dependency"].values[0]).strip()
        or str(tasks_df.loc[tasks_df["task_id"] == t["task_id"], "dependency"].values[0]).lower() in ("nan", "none", "")
    ] if not tasks_df.empty else []

    if len(independent_tasks) >= 3:
        insights.append({
            "category": "Recommendation",
            "icon": "🚀",
            "title": "Parallelisation Opportunity",
            "detail": (
                f"{len(independent_tasks)} tasks have no upstream dependencies. "
                f"Starting these simultaneously at project kickoff can significantly compress the timeline."
            ),
        })

    # ── 8. Backend/QA critical combo ─────────────────────────────────────────
    backend_cp = [t for t in cp_tasks if t["required_skill"] == "Backend"]
    qa_resources = resources_df[resources_df["skill"] == "QA"]
    if backend_cp and not qa_resources.empty:
        avg_qa_cap = qa_resources["capacity_pct"].mean()
        if avg_qa_cap < 90:
            insights.append({
                "category": "Recommendation",
                "icon": "🧪",
                "title": "QA Capacity May Create Testing Bottleneck",
                "detail": (
                    f"QA average capacity is {avg_qa_cap:.0f}%. With {len(backend_cp)} "
                    f"Backend tasks on the critical path feeding into QA testing phases, "
                    f"insufficient QA capacity may delay integration testing and go-live."
                ),
            })

    # ── 9. Recommend adding backend resource ─────────────────────────────────
    backend_resources = resources_df[resources_df["skill"] == "Backend"]
    backend_tasks = tasks_df[tasks_df["required_skill"] == "Backend"]
    if len(backend_tasks) > 0 and len(backend_resources) > 0:
        tasks_per_backend = len(backend_tasks) / len(backend_resources)
        if tasks_per_backend >= 3:
            insights.append({
                "category": "Recommendation",
                "icon": "💡",
                "title": "Consider Additional Backend Engineer",
                "detail": (
                    f"There are {len(backend_tasks)} Backend tasks split across "
                    f"{len(backend_resources)} engineer(s) ({tasks_per_backend:.1f} tasks/person). "
                    f"Adding one additional Backend engineer could reduce backend delivery time by ~20-30%."
                ),
            })

    # ── 10. Project health summary ────────────────────────────────────────────
    health_score = _compute_health_score(schedule, assignments_df, resources_df)
    health_label = "Healthy ✅" if health_score >= 70 else ("At Risk 🟡" if health_score >= 40 else "Critical 🔴")
    insights.append({
        "category": "Timeline",
        "icon": "📊",
        "title": f"Project Health Score: {health_score}/100 — {health_label}",
        "detail": (
            f"Based on timeline length, resource coverage, workload balance, and critical path complexity. "
            f"Score: {health_score}/100."
        ),
    })

    return insights


def _compute_health_score(schedule: dict, assignments_df: pd.DataFrame, resources_df: pd.DataFrame) -> int:
    """Simple 0–100 project health score."""
    score = 100

    # Deduct for risk level
    risk = schedule.get("risk_level", "Low")
    if risk == "High":
        score -= 30
    elif risk == "Medium":
        score -= 15

    # Deduct for unassigned tasks
    unassigned = len(assignments_df[assignments_df["Recommended Owner"] == "⚠️ Unassigned"])
    score -= unassigned * 10

    # Deduct for low capacity members
    low_cap = len(resources_df[resources_df["capacity_pct"] < 70])
    score -= low_cap * 5

    # Deduct for single-skill coverage
    skill_counts = resources_df.groupby("skill")["member_id"].count()
    single_skills = len(skill_counts[skill_counts == 1])
    score -= single_skills * 5

    return max(0, min(100, score))


# ══════════════════════════════════════════════════════════════════════════════
# LLM Integration Stubs (plug in your API key to activate)
# ══════════════════════════════════════════════════════════════════════════════

def build_llm_prompt(
    tasks_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    schedule: dict,
    assignments_df: pd.DataFrame,
) -> str:
    """
    Build a structured prompt for OpenAI / Gemini.
    This prompt is designed for GPT-4 / Gemini Pro.
    """
    task_summary = tasks_df[["task_name", "complexity", "required_skill"]].to_string(index=False)
    resource_summary = resources_df[["name", "skill", "capacity_pct"]].to_string(index=False)
    cp_names = [t["task_name"] for t in schedule["tasks"] if t["task_id"] in set(schedule["critical_path"])]

    prompt = f"""
You are an expert Program Manager AI assistant analyzing a project delivery plan.

PROJECT SUMMARY:
- Total Duration: {schedule['total_days']} days
- Predicted Completion: {schedule['completion_date'].strftime('%d %b %Y')}
- Risk Level: {schedule['risk_level']}
- Critical Path Tasks: {', '.join(cp_names)}

TASKS:
{task_summary}

TEAM:
{resource_summary}

Please analyze this project plan and provide:
1. Top 3 delivery risks with specific task/resource references
2. Resource bottlenecks and capacity concerns
3. Timeline recommendations to compress delivery
4. One-line executive summary of project health

Format each insight as a short, actionable bullet (max 2 sentences each).
Use the tone of a senior Program Manager presenting to a CTO.
"""
    return prompt.strip()


def _call_openai(tasks_df, resources_df, schedule, assignments_df, api_key: str) -> list[dict]:
    """
    OpenAI GPT integration (stub — requires openai package and valid API key).
    Uncomment and install: pip install openai
    """
    # import openai
    # openai.api_key = api_key
    # prompt = build_llm_prompt(tasks_df, resources_df, schedule, assignments_df)
    # response = openai.ChatCompletion.create(
    #     model="gpt-4",
    #     messages=[{"role": "user", "content": prompt}],
    #     max_tokens=800,
    # )
    # raw = response.choices[0].message.content
    # return [{"category": "AI", "icon": "🤖", "title": "OpenAI Analysis", "detail": raw}]
    return _generate_rule_based_insights(tasks_df, resources_df, schedule, assignments_df)


def _call_gemini(tasks_df, resources_df, schedule, assignments_df, api_key: str) -> list[dict]:
    """
    Google Gemini integration (stub — requires google-generativeai package).
    Uncomment and install: pip install google-generativeai
    """
    # import google.generativeai as genai
    # genai.configure(api_key=api_key)
    # model = genai.GenerativeModel("gemini-pro")
    # prompt = build_llm_prompt(tasks_df, resources_df, schedule, assignments_df)
    # response = model.generate_content(prompt)
    # return [{"category": "AI", "icon": "🤖", "title": "Gemini Analysis", "detail": response.text}]
    return _generate_rule_based_insights(tasks_df, resources_df, schedule, assignments_df)
