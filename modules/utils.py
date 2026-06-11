"""
utils.py
--------
Shared utility functions for the AI Delivery Planner.

Covers:
- Data loading and validation
- Chart generation (Gantt, resource allocation, timeline comparison)
- CSV export helpers
- Color/style constants
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import io


# ── Careem-inspired color palette ────────────────────────────────────────────
COLORS = {
    "primary":     "#1DB954",   # Careem green
    "secondary":   "#00A651",
    "accent":      "#F7941D",   # Orange accent
    "danger":      "#E63946",
    "warning":     "#FFB703",
    "info":        "#4895EF",
    "neutral":     "#6C757D",
    "bg_dark":     "#0D1117",
    "bg_card":     "#161B22",
    "text_light":  "#F0F6FC",
    "critical":    "#E63946",
    "on_track":    "#1DB954",
    "moderate":    "#FFB703",
}

COMPLEXITY_COLOR = {
    "Low":    COLORS["on_track"],
    "Medium": COLORS["warning"],
    "High":   COLORS["danger"],
}

RISK_COLOR = {
    "Low":    COLORS["on_track"],
    "Medium": COLORS["warning"],
    "High":   COLORS["danger"],
}


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_tasks(path: str = "data/tasks.csv") -> pd.DataFrame:
    """Load tasks CSV with type coercion and missing value handling."""
    df = pd.read_csv(path)
    df["dependency"] = df["dependency"].fillna("").astype(str)
    df["status"] = df["status"].fillna("Not Started")
    return df


def load_resources(path: str = "data/resources.csv") -> pd.DataFrame:
    """Load resources CSV with numeric validation."""
    df = pd.read_csv(path)
    df["capacity_pct"] = pd.to_numeric(df["capacity_pct"], errors="coerce").fillna(100)
    return df


def validate_dataframes(tasks_df: pd.DataFrame, resources_df: pd.DataFrame) -> list[str]:
    """Return a list of validation warnings (empty = all good)."""
    warnings = []

    required_task_cols = ["task_id", "task_name", "complexity", "required_skill"]
    for col in required_task_cols:
        if col not in tasks_df.columns:
            warnings.append(f"Tasks CSV missing required column: '{col}'")

    required_res_cols = ["member_id", "name", "skill", "capacity_pct"]
    for col in required_res_cols:
        if col not in resources_df.columns:
            warnings.append(f"Resources CSV missing required column: '{col}'")

    invalid_complexity = tasks_df[~tasks_df["complexity"].isin(["Low", "Medium", "High"])]
    if not invalid_complexity.empty:
        warnings.append(f"{len(invalid_complexity)} task(s) have invalid complexity values.")

    over_100 = resources_df[resources_df["capacity_pct"] > 100]
    if not over_100.empty:
        warnings.append(f"{len(over_100)} resource(s) have capacity > 100%.")

    return warnings


# ══════════════════════════════════════════════════════════════════════════════
# Chart builders
# ══════════════════════════════════════════════════════════════════════════════

def build_gantt_chart(schedule: dict, title: str = "Project Timeline — Gantt Chart") -> go.Figure:
    """
    Build an interactive Plotly Gantt chart from a schedule dict.
    Critical path tasks are highlighted in red.
    """
    task_rows = schedule["tasks"]
    critical_path = set(schedule.get("critical_path", []))

    gantt_data = []
    for t in task_rows:
        is_cp = t["task_id"] in critical_path
        gantt_data.append({
            "Task": t["task_name"],
            "Start": t["start_date"],
            "Finish": t["end_date"],
            "Skill": t["required_skill"],
            "Duration": f"{t['adjusted_duration']:.1f} days",
            "Critical": "Critical Path" if is_cp else "Standard",
        })

    df_gantt = pd.DataFrame(gantt_data)

    color_map = {
        "Critical Path": COLORS["critical"],
        "Standard": COLORS["info"],
    }

    fig = px.timeline(
        df_gantt,
        x_start="Start",
        x_end="Finish",
        y="Task",
        color="Critical",
        color_discrete_map=color_map,
        hover_data=["Skill", "Duration"],
        title=title,
    )

    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    fig.update_layout(
        plot_bgcolor="#0D1117",
        paper_bgcolor="#161B22",
        font_color=COLORS["text_light"],
        legend_title_text="Task Type",
        height=max(400, len(task_rows) * 32),
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(showgrid=True, gridcolor="#2D333B"),
        yaxis=dict(showgrid=False),
        title_font=dict(size=14, color=COLORS["text_light"]),
    )

    # Vertical line for today
    today = datetime.today()
    fig.add_vline(
        x=today,
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text="Today",
        annotation_font_color=COLORS["warning"],
    )

    return fig


def build_resource_allocation_chart(assignments_df: pd.DataFrame, resources_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart: tasks assigned per team member, coloured by capacity utilisation.
    """
    valid = assignments_df[assignments_df["Member ID"].notna()].copy()
    task_counts = valid.groupby("Recommended Owner").size().reset_index(name="Tasks Assigned")

    # Merge capacity
    cap_map = dict(zip(resources_df["name"], resources_df["capacity_pct"]))
    task_counts["Capacity %"] = task_counts["Recommended Owner"].map(cap_map).fillna(100)
    task_counts = task_counts.sort_values("Tasks Assigned", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=task_counts["Tasks Assigned"],
        y=task_counts["Recommended Owner"],
        orientation="h",
        marker=dict(
            color=task_counts["Capacity %"],
            colorscale=[[0, COLORS["danger"]], [0.5, COLORS["warning"]], [1, COLORS["on_track"]]],
            colorbar=dict(title="Capacity %", tickfont=dict(color=COLORS["text_light"])),
            cmin=0,
            cmax=100,
        ),
        text=[f"{r} tasks | {c:.0f}% cap"
              for r, c in zip(task_counts["Tasks Assigned"], task_counts["Capacity %"])],
        textposition="outside",
        textfont=dict(color=COLORS["text_light"], size=11),
    ))

    fig.update_layout(
        title="Resource Allocation — Tasks per Team Member",
        plot_bgcolor="#0D1117",
        paper_bgcolor="#161B22",
        font_color=COLORS["text_light"],
        height=max(350, len(task_counts) * 45),
        margin=dict(l=10, r=80, t=50, b=10),
        xaxis=dict(title="Number of Tasks", showgrid=True, gridcolor="#2D333B"),
        yaxis=dict(title=""),
        title_font=dict(size=14),
    )
    return fig


def build_timeline_comparison_chart(base: dict, simulated: dict) -> go.Figure:
    """
    Horizontal bar comparison: base vs simulated task durations.
    """
    base_tasks = {t["task_name"]: t["adjusted_duration"] for t in base["tasks"]}
    sim_tasks = {t["task_name"]: t["adjusted_duration"] for t in simulated["tasks"]}

    all_tasks = list(base_tasks.keys())
    base_vals = [base_tasks.get(n, 0) for n in all_tasks]
    sim_vals = [sim_tasks.get(n, 0) for n in all_tasks]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Base Plan",
        x=base_vals,
        y=all_tasks,
        orientation="h",
        marker_color=COLORS["info"],
        opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        name=simulated.get("scenario_label", "Simulated Plan"),
        x=sim_vals,
        y=all_tasks,
        orientation="h",
        marker_color=COLORS["warning"],
        opacity=0.85,
    ))

    fig.update_layout(
        barmode="group",
        title="Timeline Comparison: Base vs Simulated Plan",
        plot_bgcolor="#0D1117",
        paper_bgcolor="#161B22",
        font_color=COLORS["text_light"],
        legend=dict(bgcolor="#161B22", bordercolor="#2D333B"),
        height=max(400, len(all_tasks) * 28),
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(title="Duration (days)", showgrid=True, gridcolor="#2D333B"),
        yaxis=dict(title="", autorange="reversed"),
        title_font=dict(size=14),
    )
    return fig


def build_risk_donut_chart(schedule: dict) -> go.Figure:
    """Donut chart showing task distribution by complexity / risk."""
    task_rows = schedule["tasks"]
    complexity_counts = pd.Series(
        [t["complexity"] for t in task_rows]
    ).value_counts().reset_index()
    complexity_counts.columns = ["Complexity", "Count"]

    colors = [COMPLEXITY_COLOR.get(c, COLORS["neutral"]) for c in complexity_counts["Complexity"]]

    fig = go.Figure(go.Pie(
        labels=complexity_counts["Complexity"],
        values=complexity_counts["Count"],
        hole=0.55,
        marker_colors=colors,
        textinfo="label+percent",
        textfont=dict(size=12, color=COLORS["text_light"]),
    ))
    fig.update_layout(
        title="Task Complexity Distribution",
        plot_bgcolor="#0D1117",
        paper_bgcolor="#161B22",
        font_color=COLORS["text_light"],
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        title_font=dict(size=14),
        showlegend=True,
        legend=dict(bgcolor="#161B22"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Export helpers
# ══════════════════════════════════════════════════════════════════════════════

def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to UTF-8 CSV bytes for Streamlit download."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def format_risk_badge(risk_level: str) -> str:
    """Return an HTML-style badge for risk levels."""
    colors = {"Low": "#1DB954", "Medium": "#FFB703", "High": "#E63946"}
    color = colors.get(risk_level, "#6C757D")
    return f'<span style="background:{color};color:white;padding:2px 10px;border-radius:12px;font-weight:600">{risk_level}</span>'
