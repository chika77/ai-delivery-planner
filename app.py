"""
app.py
------
AI Delivery Planner — Main Streamlit Application
Careem Program Manager Assessment Prototype

Architecture:
- Single-page Streamlit app with sidebar navigation.
- State is managed via st.session_state to persist data across tab switches.
- All heavy computation is cached with @st.cache_data where possible.
- Modular design: each feature calls a dedicated module.
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import io
import sys
import os

# Ensure modules are importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))

from modules.timeline_engine import compute_schedule, schedule_to_dataframe
from modules.owner_assignment import assign_owners, get_workload_summary
from modules.scenario_simulator import (
    scenario_resource_unavailable,
    scenario_task_delayed,
    scenario_add_team_member,
    scenario_capacity_reduction,
    build_comparison_table,
)
from modules.ai_insights import generate_insights
from modules.utils import (
    load_tasks, load_resources, validate_dataframes,
    build_gantt_chart, build_resource_allocation_chart,
    build_timeline_comparison_chart, build_risk_donut_chart,
    dataframe_to_csv_bytes, format_risk_badge,
    COLORS, RISK_COLOR, COMPLEXITY_COLOR,
)

# ══════════════════════════════════════════════════════════════════════════════
# Page configuration
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Delivery Planner | Careem",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS: Careem-inspired dark theme ────────────────────────────────────
st.markdown("""
<style>
    /* ── Base ─────────────────────────────────────────────────── */
    .stApp { background-color: #0D1117; color: #F0F6FC; }
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }

    /* ── Sidebar ──────────────────────────────────────────────── */
    [data-testid="stSidebar"] { background-color: #161B22; border-right: 1px solid #2D333B; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stRadio label { color: #8B949E; font-size: 12px; }

    /* ── Metric cards ─────────────────────────────────────────── */
    [data-testid="metric-container"] {
        background-color: #161B22;
        border: 1px solid #2D333B;
        border-radius: 10px;
        padding: 16px 20px;
    }
    [data-testid="metric-container"] label { color: #8B949E !important; font-size: 12px !important; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #F0F6FC !important; font-size: 24px !important; font-weight: 700 !important;
    }

    /* ── Section headers ──────────────────────────────────────── */
    .section-header {
        background: linear-gradient(135deg, #161B22 0%, #1c2128 100%);
        border-left: 4px solid #1DB954;
        padding: 12px 18px;
        border-radius: 0 8px 8px 0;
        margin: 24px 0 16px 0;
        font-weight: 700;
        font-size: 16px;
        color: #F0F6FC;
    }

    /* ── Info / risk cards ────────────────────────────────────── */
    .card {
        background-color: #161B22;
        border: 1px solid #2D333B;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .card-title { font-weight: 700; font-size: 14px; color: #F0F6FC; margin-bottom: 6px; }
    .card-detail { font-size: 13px; color: #8B949E; line-height: 1.5; }

    /* ── Risk badges ──────────────────────────────────────────── */
    .badge-low    { background:#1DB954; color:white; padding:3px 10px; border-radius:12px; font-weight:600; font-size:12px; }
    .badge-medium { background:#FFB703; color:#0D1117; padding:3px 10px; border-radius:12px; font-weight:600; font-size:12px; }
    .badge-high   { background:#E63946; color:white; padding:3px 10px; border-radius:12px; font-weight:600; font-size:12px; }

    /* ── Tables ───────────────────────────────────────────────── */
    .dataframe { font-size: 13px !important; }
    thead tr th { background-color: #161B22 !important; color: #8B949E !important; }

    /* ── Insight cards ────────────────────────────────────────── */
    .insight-risk         { border-left: 4px solid #E63946; }
    .insight-resource     { border-left: 4px solid #4895EF; }
    .insight-timeline     { border-left: 4px solid #FFB703; }
    .insight-recommendation { border-left: 4px solid #1DB954; }

    /* ── Divider ──────────────────────────────────────────────── */
    hr { border-color: #2D333B; }

    /* ── Logo text ────────────────────────────────────────────── */
    .logo-text {
        font-size: 22px; font-weight: 800; color: #1DB954;
        letter-spacing: -0.5px;
    }
    .logo-sub { font-size: 12px; color: #8B949E; margin-top: -4px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Session state initialisation
# ══════════════════════════════════════════════════════════════════════════════

def init_session_state():
    defaults = {
        "tasks_df": None,
        "resources_df": None,
        "schedule": None,
        "assignments_df": None,
        "assignment_map": None,
        "project_name": "Careem Super-App Feature Delivery",
        "start_date": datetime.today(),
        "data_loaded": False,
        "sim_schedule": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="logo-text">🚀 AI Delivery Planner</div>', unsafe_allow_html=True)
    st.markdown('<div class="logo-sub">Powered by Program Intelligence</div>', unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "📊 Project Overview",
            "📅 Timeline Forecast",
            "👤 Owner Assignment",
            "🔄 Scenario Simulator",
            "🤖 AI Insights",
            "📈 Charts & Visuals",
            "⚙️ Project Setup",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    # Quick project stats
    if st.session_state.schedule:
        sch = st.session_state.schedule
        risk = sch["risk_level"]
        badge = f"badge-{risk.lower()}"
        st.markdown(f"**Project:** {st.session_state.project_name}")
        st.markdown(f"**Duration:** {sch['total_days']} days")
        st.markdown(
            f"**Risk:** <span class='{badge}'>{risk}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Completion:** {sch['completion_date'].strftime('%d %b %Y')}"
        )
    else:
        st.info("Load project data to begin.")

    st.divider()
    st.caption("AI Delivery Planner v1.0 · Careem Assessment")


# ══════════════════════════════════════════════════════════════════════════════
# Helper: Load and compute everything
# ══════════════════════════════════════════════════════════════════════════════

def run_full_computation():
    """Run timeline prediction + owner assignment + insights."""
    tasks_df = st.session_state.tasks_df
    resources_df = st.session_state.resources_df
    start_date = st.session_state.start_date

    # Initial owner assignment (no manual overrides)
    assignments_df, assignment_map = assign_owners(tasks_df, resources_df)
    st.session_state.assignments_df = assignments_df
    st.session_state.assignment_map = assignment_map

    # Compute schedule with owners
    schedule = compute_schedule(tasks_df, resources_df, start_date, assignment_map)
    st.session_state.schedule = schedule
    st.session_state.data_loaded = True


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: Project Setup ───────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

if "⚙️ Project Setup" in page:
    st.markdown('<div class="section-header">⚙️ Project Setup</div>', unsafe_allow_html=True)
    st.caption("Configure your project, upload custom data, or use sample data to get started.")

    col1, col2 = st.columns([2, 1])
    with col1:
        project_name = st.text_input(
            "Project Name",
            value=st.session_state.project_name,
            placeholder="e.g. Careem Super-App Feature Delivery",
        )
        st.session_state.project_name = project_name

    with col2:
        start_date = st.date_input("Project Start Date", value=st.session_state.start_date)
        st.session_state.start_date = datetime.combine(start_date, datetime.min.time())

    st.markdown("---")

    tab_sample, tab_upload, tab_manual = st.tabs(
        ["📦 Use Sample Data", "📁 Upload CSV Files", "✏️ Manual Entry"]
    )

    # ── Tab 1: Sample data ────────────────────────────────────────────────────
    with tab_sample:
        st.markdown("Load realistic sample data representing a **Careem feature delivery project**.")
        if st.button("🚀 Load Sample Data & Run Analysis", type="primary", use_container_width=True):
            try:
                tasks_df = load_tasks("data/tasks.csv")
                resources_df = load_resources("data/resources.csv")
                warnings = validate_dataframes(tasks_df, resources_df)
                if warnings:
                    for w in warnings:
                        st.warning(w)
                st.session_state.tasks_df = tasks_df
                st.session_state.resources_df = resources_df
                run_full_computation()
                st.success(f"✅ Loaded {len(tasks_df)} tasks and {len(resources_df)} team members. Analysis complete!")
                st.balloons()
            except FileNotFoundError as e:
                st.error(f"Sample data file not found: {e}. Ensure data/tasks.csv and data/resources.csv exist.")

    # ── Tab 2: Upload CSV ─────────────────────────────────────────────────────
    with tab_upload:
        col_t, col_r = st.columns(2)
        with col_t:
            st.markdown("**Tasks CSV**")
            tasks_file = st.file_uploader("Upload tasks.csv", type=["csv"], key="tasks_upload")
        with col_r:
            st.markdown("**Resources CSV**")
            resources_file = st.file_uploader("Upload resources.csv", type=["csv"], key="res_upload")

        if tasks_file and resources_file:
            if st.button("▶️ Run Analysis with Uploaded Files", type="primary"):
                tasks_df = pd.read_csv(tasks_file)
                resources_df = pd.read_csv(resources_file)
                tasks_df["dependency"] = tasks_df.get("dependency", pd.Series()).fillna("").astype(str)
                resources_df["capacity_pct"] = pd.to_numeric(
                    resources_df.get("capacity_pct", pd.Series()), errors="coerce"
                ).fillna(100)
                st.session_state.tasks_df = tasks_df
                st.session_state.resources_df = resources_df
                run_full_computation()
                st.success("✅ Analysis complete!")

    # ── Tab 3: Manual entry ───────────────────────────────────────────────────
    with tab_manual:
        st.markdown("Add tasks and team members manually.")

        st.markdown("**Team Members**")
        with st.expander("Add Team Member"):
            c1, c2, c3 = st.columns(3)
            with c1:
                m_name = st.text_input("Name", key="m_name")
            with c2:
                m_skill = st.selectbox(
                    "Skill",
                    ["Backend", "Frontend", "Design", "QA", "DevOps", "Product Management", "Data"],
                    key="m_skill",
                )
            with c3:
                m_cap = st.slider("Capacity %", 10, 100, 80, key="m_cap")

            if st.button("Add Member") and m_name:
                if st.session_state.resources_df is None:
                    st.session_state.resources_df = pd.DataFrame(
                        columns=["member_id", "name", "skill", "capacity_pct", "role", "timezone"]
                    )
                new_id = f"M{len(st.session_state.resources_df) + 1:03d}"
                new_row = pd.DataFrame([{
                    "member_id": new_id, "name": m_name, "skill": m_skill,
                    "capacity_pct": m_cap, "role": "Team Member", "timezone": "GST",
                }])
                st.session_state.resources_df = pd.concat(
                    [st.session_state.resources_df, new_row], ignore_index=True
                )
                st.success(f"Added {m_name}")

        if st.session_state.resources_df is not None:
            st.dataframe(
                st.session_state.resources_df[["name", "skill", "capacity_pct"]],
                use_container_width=True, hide_index=True,
            )

        st.markdown("**Tasks**")
        with st.expander("Add Task"):
            tc1, tc2, tc3, tc4 = st.columns(4)
            with tc1:
                t_name = st.text_input("Task Name", key="t_name")
            with tc2:
                t_comp = st.selectbox("Complexity", ["Low", "Medium", "High"], key="t_comp")
            with tc3:
                t_skill = st.selectbox(
                    "Required Skill",
                    ["Backend", "Frontend", "Design", "QA", "DevOps", "Product Management", "Data"],
                    key="t_skill",
                )
            with tc4:
                t_dep = st.text_input("Dependency (Task ID)", key="t_dep")

            if st.button("Add Task") and t_name:
                if st.session_state.tasks_df is None:
                    st.session_state.tasks_df = pd.DataFrame(
                        columns=["task_id", "task_name", "complexity", "required_skill", "dependency", "status"]
                    )
                new_tid = f"T{len(st.session_state.tasks_df) + 1:03d}"
                new_task = pd.DataFrame([{
                    "task_id": new_tid, "task_name": t_name, "complexity": t_comp,
                    "required_skill": t_skill, "dependency": t_dep, "status": "Not Started",
                }])
                st.session_state.tasks_df = pd.concat(
                    [st.session_state.tasks_df, new_task], ignore_index=True
                )
                st.success(f"Added task: {t_name}")

        if st.session_state.tasks_df is not None:
            st.dataframe(
                st.session_state.tasks_df[["task_name", "complexity", "required_skill", "dependency"]],
                use_container_width=True, hide_index=True,
            )
            if st.button("▶️ Run Analysis (Manual Data)", type="primary"):
                run_full_computation()
                st.success("✅ Analysis complete!")

    # ── Download sample templates ─────────────────────────────────────────────
    st.divider()
    st.markdown("**📥 Download Sample CSV Templates**")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        try:
            tasks_template = load_tasks("data/tasks.csv")
            st.download_button(
                "⬇️ tasks.csv template",
                dataframe_to_csv_bytes(tasks_template),
                "tasks_template.csv",
                "text/csv",
                use_container_width=True,
            )
        except:
            pass
    with col_dl2:
        try:
            res_template = load_resources("data/resources.csv")
            st.download_button(
                "⬇️ resources.csv template",
                dataframe_to_csv_bytes(res_template),
                "resources_template.csv",
                "text/csv",
                use_container_width=True,
            )
        except:
            pass


# ══════════════════════════════════════════════════════════════════════════════
# Guard: all other pages need data
# ══════════════════════════════════════════════════════════════════════════════

def require_data():
    if not st.session_state.data_loaded or st.session_state.schedule is None:
        st.warning("⚠️ No project data loaded. Go to **⚙️ Project Setup** to load data first.")
        st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: Project Overview ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

if "📊 Project Overview" in page:
    require_data()
    sch = st.session_state.schedule
    tasks_df = st.session_state.tasks_df
    resources_df = st.session_state.resources_df
    assignments_df = st.session_state.assignments_df

    st.markdown(f'<div class="section-header">📊 {st.session_state.project_name}</div>',
                unsafe_allow_html=True)
    st.caption(f"Analysis generated · {datetime.now().strftime('%d %b %Y %H:%M')}")

    # ── KPI metrics ─────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("📋 Total Tasks", len(tasks_df))
    m2.metric("👥 Team Size", len(resources_df))
    m3.metric("⏱ Duration", f"{sch['total_days']} days")
    m4.metric(
        "📅 Completion",
        sch["completion_date"].strftime("%d %b"),
        f"{int(sch['total_days'])} days from today",
    )
    m5.metric("🔴 Critical Tasks", len(sch["critical_path"]))

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("**📋 Task Summary**")
        task_summary = tasks_df.groupby("complexity").size().reset_index(name="Count")
        task_summary.columns = ["Complexity", "Tasks"]
        st.dataframe(task_summary, use_container_width=True, hide_index=True)

        st.markdown("**📅 Key Dates**")
        dates_data = {
            "Milestone": ["Project Start", "Predicted Completion"],
            "Date": [
                sch["start_date"].strftime("%d %b %Y"),
                sch["completion_date"].strftime("%d %b %Y"),
            ],
        }
        st.dataframe(pd.DataFrame(dates_data), use_container_width=True, hide_index=True)

    with col_right:
        # Risk level card
        risk = sch["risk_level"]
        risk_color = RISK_COLOR.get(risk, "#6C757D")
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid {risk_color};">
            <div class="card-title">🎯 Overall Risk Level</div>
            <div style="font-size: 36px; font-weight: 800; color: {risk_color}; margin: 8px 0;">{risk}</div>
            <div class="card-detail">Based on project duration, critical path complexity, and resource coverage.</div>
        </div>
        """, unsafe_allow_html=True)

        # Critical path tasks
        if sch["risk_tasks"]:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">🔴 High-Risk Critical Path Tasks</div>
                <div class="card-detail">{"<br>".join(["• " + t for t in sch['risk_tasks']])}</div>
            </div>
            """, unsafe_allow_html=True)

        # Skill coverage
        skills_covered = set(resources_df["skill"].tolist())
        skills_needed = set(tasks_df["required_skill"].tolist())
        missing = skills_needed - skills_covered
        coverage_pct = int(len(skills_covered & skills_needed) / max(len(skills_needed), 1) * 100)

        st.markdown(f"""
        <div class="card">
            <div class="card-title">👥 Skill Coverage</div>
            <div style="font-size: 28px; font-weight: 800; color: {'#1DB954' if coverage_pct == 100 else '#FFB703'};">{coverage_pct}%</div>
            <div class="card-detail">
                {"✅ All required skills covered." if not missing else f"⚠️ Missing: {', '.join(missing)}"}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Gantt preview ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📅 Timeline Preview</div>', unsafe_allow_html=True)
    fig_gantt = build_gantt_chart(sch, title=f"{st.session_state.project_name} — Timeline")
    st.plotly_chart(fig_gantt, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: Timeline Forecast ────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

elif "📅 Timeline Forecast" in page:
    require_data()
    sch = st.session_state.schedule

    st.markdown('<div class="section-header">📅 Timeline Forecast & Prediction Engine</div>',
                unsafe_allow_html=True)

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Duration", f"{sch['total_days']} days")
    c2.metric("Completion Date", sch["completion_date"].strftime("%d %b %Y"))
    c3.metric("Critical Path Tasks", len(sch["critical_path"]))
    risk = sch["risk_level"]
    c4.metric("Risk Level", risk, delta=None)

    st.markdown("---")

    # ── Full schedule table ───────────────────────────────────────────────────
    st.markdown("**📋 Full Task Schedule**")
    schedule_df = schedule_to_dataframe(sch)
    st.dataframe(schedule_df, use_container_width=True, hide_index=True)

    col_dl, _ = st.columns([1, 3])
    with col_dl:
        st.download_button(
            "⬇️ Download Schedule CSV",
            dataframe_to_csv_bytes(schedule_df),
            "schedule.csv",
            "text/csv",
        )

    st.markdown("---")

    # ── Timeline engine explainer ─────────────────────────────────────────────
    with st.expander("🔍 How the Timeline Engine Works"):
        st.markdown("""
**Complexity → Duration Mapping:**

| Complexity | Base Duration |
|------------|--------------|
| Low        | 2 days       |
| Medium     | 5 days       |
| High       | 10 days      |

**Capacity Adjustment Formula:**

```
Adjusted Duration = Base Days × (100 / Capacity %)
```

Example: 5 days task at 80% capacity → 5 × (100/80) = **6.25 days**

**Dependency Handling:**
- Tasks are sorted using topological ordering (Kahn's Algorithm)
- Each task's start date = max(end dates of all predecessors)

**Critical Path:**
- Calculated using forward + backward pass (CPM method)
- Tasks with zero float = critical path
        """)

    # ── Gantt ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Gantt Chart</div>', unsafe_allow_html=True)
    fig_gantt = build_gantt_chart(sch)
    st.plotly_chart(fig_gantt, use_container_width=True)

    # ── Complexity donut ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Task Complexity Distribution</div>',
                unsafe_allow_html=True)
    col_d1, col_d2 = st.columns([1, 2])
    with col_d1:
        st.plotly_chart(build_risk_donut_chart(sch), use_container_width=True)
    with col_d2:
        cp_tasks = [t for t in sch["tasks"] if t["task_id"] in set(sch["critical_path"])]
        cp_df = pd.DataFrame([{
            "Task": t["task_name"],
            "Skill": t["required_skill"],
            "Duration (days)": t["adjusted_duration"],
            "Complexity": t["complexity"],
        } for t in cp_tasks])
        st.markdown("**🔴 Critical Path Tasks**")
        st.dataframe(cp_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: Owner Assignment ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

elif "👤 Owner Assignment" in page:
    require_data()
    assignments_df = st.session_state.assignments_df
    resources_df = st.session_state.resources_df

    st.markdown('<div class="section-header">👤 AI-Assisted Owner Assignment</div>',
                unsafe_allow_html=True)
    st.caption("Smart task assignment based on skill matching, capacity, and workload balancing.")

    # Assignment summary metrics
    total = len(assignments_df)
    assigned = len(assignments_df[assignments_df["Recommended Owner"] != "⚠️ Unassigned"])
    strong = len(assignments_df[assignments_df["Match Quality"] == "🟢 Strong"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Tasks Assigned", f"{assigned}/{total}")
    m2.metric("Strong Matches", strong)
    m3.metric("Unassigned Tasks", total - assigned)

    st.markdown("---")

    # ── Assignment table ─────────────────────────────────────────────────────
    st.markdown("**📋 Task Assignment Recommendations**")
    display_cols = ["Task", "Required Skill", "Recommended Owner", "Capacity %",
                    "Match Quality", "Assignment Reason"]
    st.dataframe(
        assignments_df[display_cols],
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download Assignments CSV",
        dataframe_to_csv_bytes(assignments_df[display_cols]),
        "assignments.csv",
        "text/csv",
    )

    st.markdown("---")

    # ── Workload summary ─────────────────────────────────────────────────────
    st.markdown("**⚖️ Team Workload Summary**")
    workload_df = get_workload_summary(assignments_df)
    st.dataframe(workload_df, use_container_width=True, hide_index=True)

    # ── Resource allocation chart ─────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Resource Allocation Chart</div>',
                unsafe_allow_html=True)
    fig_alloc = build_resource_allocation_chart(assignments_df, resources_df)
    st.plotly_chart(fig_alloc, use_container_width=True)

    # ── Assignment logic explainer ────────────────────────────────────────────
    with st.expander("🔍 How Assignment Scoring Works"):
        st.markdown("""
**Assignment Algorithm:**

1. **Skill Match (Gate):** Only team members with matching skill are considered.
2. **Capacity Score:** Higher capacity = higher score (0–100 base).
3. **Workload Penalty:** −10 points per already-assigned task (balances load).
4. **Final Score = Capacity % − (10 × Tasks Already Assigned)**
5. Best scorer is recommended.

**Match Quality:**
- 🟢 Strong: Score ≥ 80
- 🟡 Moderate: Score 50–79
- 🔴 Weak: Score < 50
- ❌ No Match: No member has the required skill
        """)


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: Scenario Simulator ───────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

elif "🔄 Scenario Simulator" in page:
    require_data()
    tasks_df = st.session_state.tasks_df
    resources_df = st.session_state.resources_df
    base_schedule = st.session_state.schedule
    start_date = st.session_state.start_date

    st.markdown('<div class="section-header">🔄 Delivery Scenario Simulator</div>',
                unsafe_allow_html=True)
    st.caption("Simulate delivery disruptions and see the impact on your project plan in real time.")

    scenario_choice = st.selectbox(
        "Select Scenario to Simulate",
        [
            "A — Resource Unavailable",
            "B — Task Delayed",
            "C — Additional Team Member Added",
            "D — Capacity Reduction",
        ],
    )

    sim_schedule = None

    # ── Scenario A ────────────────────────────────────────────────────────────
    if "A —" in scenario_choice:
        st.markdown("**Scenario A: Resource Unavailable**")
        st.caption("Simulate a team member becoming unavailable. Tasks are re-assigned to remaining members.")
        member_list = resources_df["name"].tolist()
        selected_member = st.selectbox("Select team member to remove:", member_list)
        if st.button("▶️ Run Simulation", type="primary"):
            sim_schedule = scenario_resource_unavailable(
                tasks_df, resources_df, selected_member, start_date
            )

    # ── Scenario B ────────────────────────────────────────────────────────────
    elif "B —" in scenario_choice:
        st.markdown("**Scenario B: Task Delayed**")
        st.caption("Add a delay buffer to a specific task and see the cascading impact.")
        task_list = tasks_df["task_name"].tolist()
        selected_task = st.selectbox("Select task to delay:", task_list)
        delay_days = st.slider("Delay duration (days):", 1, 20, 5)
        if st.button("▶️ Run Simulation", type="primary"):
            sim_schedule = scenario_task_delayed(
                tasks_df, resources_df, selected_task, delay_days, start_date
            )

    # ── Scenario C ────────────────────────────────────────────────────────────
    elif "C —" in scenario_choice:
        st.markdown("**Scenario C: Additional Team Member Added**")
        st.caption("Simulate adding a new resource with a specific skill and capacity.")
        c1, c2, c3 = st.columns(3)
        with c1:
            new_name = st.text_input("New Member Name", value="New Engineer")
        with c2:
            new_skill = st.selectbox(
                "Skill",
                ["Backend", "Frontend", "QA", "Design", "DevOps", "Product Management"],
            )
        with c3:
            new_cap = st.slider("Capacity %", 10, 100, 90)
        if st.button("▶️ Run Simulation", type="primary"):
            sim_schedule = scenario_add_team_member(
                tasks_df, resources_df, new_name, new_skill, new_cap, start_date
            )

    # ── Scenario D ────────────────────────────────────────────────────────────
    elif "D —" in scenario_choice:
        st.markdown("**Scenario D: Capacity Reduction**")
        st.caption("Reduce a team member's capacity (e.g. part-time, sick leave, context switching).")
        member_list = resources_df["name"].tolist()
        selected_member = st.selectbox("Select team member:", member_list)
        current_cap = int(
            resources_df.loc[resources_df["name"] == selected_member, "capacity_pct"].values[0]
        )
        new_cap = st.slider(f"New capacity (currently {current_cap}%):", 10, 100, max(10, current_cap - 30))
        if st.button("▶️ Run Simulation", type="primary"):
            sim_schedule = scenario_capacity_reduction(
                tasks_df, resources_df, selected_member, new_cap, start_date
            )

    # ── Results ───────────────────────────────────────────────────────────────
    if sim_schedule:
        st.session_state.sim_schedule = sim_schedule
        st.success(f"✅ Simulation complete: **{sim_schedule['scenario_label']}**")

        st.markdown('<div class="section-header">📊 Base Plan vs Simulated Plan</div>',
                    unsafe_allow_html=True)

        comparison_df = build_comparison_table(base_schedule, sim_schedule)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        delta = sim_schedule["total_days"] - base_schedule["total_days"]
        if delta > 0:
            st.error(f"⚠️ **Impact: Project delayed by {delta:.1f} days** — "
                     f"New completion: {sim_schedule['completion_date'].strftime('%d %b %Y')}")
        elif delta < 0:
            st.success(f"✅ **Impact: Project accelerated by {abs(delta):.1f} days** — "
                       f"New completion: {sim_schedule['completion_date'].strftime('%d %b %Y')}")
        else:
            st.info("ℹ️ No change in project duration.")

        st.markdown('<div class="section-header">📊 Timeline Comparison Chart</div>',
                    unsafe_allow_html=True)
        fig_compare = build_timeline_comparison_chart(base_schedule, sim_schedule)
        st.plotly_chart(fig_compare, use_container_width=True)

        st.markdown('<div class="section-header">📅 Simulated Gantt Chart</div>',
                    unsafe_allow_html=True)
        fig_sim_gantt = build_gantt_chart(sim_schedule, title=f"Simulated: {sim_schedule['scenario_label']}")
        st.plotly_chart(fig_sim_gantt, use_container_width=True)

    elif st.session_state.sim_schedule:
        # Show last simulation
        sim_schedule = st.session_state.sim_schedule
        st.markdown(f"**Last Simulation:** {sim_schedule['scenario_label']}")
        comparison_df = build_comparison_table(base_schedule, sim_schedule)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: AI Insights ─────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

elif "🤖 AI Insights" in page:
    require_data()
    sch = st.session_state.schedule
    tasks_df = st.session_state.tasks_df
    resources_df = st.session_state.resources_df
    assignments_df = st.session_state.assignments_df

    st.markdown('<div class="section-header">🤖 AI Insights Panel</div>', unsafe_allow_html=True)
    st.caption("Automated project risk analysis, bottleneck detection, and delivery recommendations.")

    with st.spinner("Generating AI insights..."):
        insights = generate_insights(tasks_df, resources_df, sch, assignments_df)

    # Category filter
    categories = ["All"] + sorted(set(i["category"] for i in insights))
    selected_cat = st.selectbox("Filter by Category:", categories)

    filtered = insights if selected_cat == "All" else [i for i in insights if i["category"] == selected_cat]

    st.markdown(f"**{len(filtered)} insight{'s' if len(filtered) != 1 else ''} generated**")
    st.markdown("---")

    # Display each insight as a styled card
    for insight in filtered:
        cat = insight["category"].lower()
        css_class = f"insight-{cat}"
        st.markdown(f"""
        <div class="card {css_class}">
            <div class="card-title">{insight['icon']} [{insight['category']}] {insight['title']}</div>
            <div class="card-detail">{insight['detail']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # LLM integration notice
    with st.expander("🔌 Connect to OpenAI / Gemini for Enhanced AI Insights"):
        st.markdown("""
The current insights are generated by the built-in rule-based engine — no API key required.

To upgrade to LLM-powered insights:

**Option 1: OpenAI GPT-4**
```python
# In modules/ai_insights.py:
INSIGHTS_MODE = "openai"
# Pass your API key in the sidebar
```

**Option 2: Google Gemini**
```python
# In modules/ai_insights.py:
INSIGHTS_MODE = "gemini"
# Pass your API key in the sidebar
```

The prompt template is already written in `modules/ai_insights.py → build_llm_prompt()`.
It is tuned for a senior Program Manager tone and structured JSON output.
        """)
        api_key_input = st.text_input("Enter API Key (optional):", type="password")
        if api_key_input:
            st.info("API key noted. Set INSIGHTS_MODE in ai_insights.py to activate LLM analysis.")


# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: Charts & Visuals ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

elif "📈 Charts" in page:
    require_data()
    sch = st.session_state.schedule
    assignments_df = st.session_state.assignments_df
    resources_df = st.session_state.resources_df
    sim_schedule = st.session_state.sim_schedule

    st.markdown('<div class="section-header">📈 Charts & Visualisations</div>',
                unsafe_allow_html=True)

    # ── Gantt ─────────────────────────────────────────────────────────────────
    with st.expander("📅 Gantt Chart — Project Timeline", expanded=True):
        st.plotly_chart(build_gantt_chart(sch), use_container_width=True)

    # ── Resource allocation ───────────────────────────────────────────────────
    with st.expander("👥 Resource Allocation Chart", expanded=True):
        st.plotly_chart(
            build_resource_allocation_chart(assignments_df, resources_df),
            use_container_width=True,
        )

    # ── Complexity donut ──────────────────────────────────────────────────────
    with st.expander("📊 Task Complexity Distribution", expanded=True):
        col1, col2 = st.columns([1, 1])
        with col1:
            st.plotly_chart(build_risk_donut_chart(sch), use_container_width=True)
        with col2:
            skill_dist = st.session_state.tasks_df.groupby("required_skill").size()
            skill_df = skill_dist.reset_index()
            skill_df.columns = ["Skill", "Tasks"]
            import plotly.express as px
            fig_skill = px.bar(
                skill_df, x="Skill", y="Tasks",
                title="Tasks by Required Skill",
                color="Tasks",
                color_continuous_scale=["#4895EF", "#1DB954"],
            )
            fig_skill.update_layout(
                plot_bgcolor="#0D1117", paper_bgcolor="#161B22",
                font_color="#F0F6FC", showlegend=False,
                title_font=dict(size=14),
                margin=dict(t=50, b=10),
            )
            st.plotly_chart(fig_skill, use_container_width=True)

    # ── Scenario comparison (if available) ────────────────────────────────────
    if sim_schedule:
        with st.expander("🔄 Scenario Comparison Chart", expanded=True):
            st.markdown(f"**Comparing against:** {sim_schedule['scenario_label']}")
            st.plotly_chart(
                build_timeline_comparison_chart(sch, sim_schedule),
                use_container_width=True,
            )
    else:
        st.info("💡 Run a scenario in the **Scenario Simulator** to unlock the Timeline Comparison Chart.")

    # ── Download all charts data ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**📥 Download Report Data**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "⬇️ Schedule CSV",
            dataframe_to_csv_bytes(schedule_to_dataframe(sch)),
            "schedule.csv", "text/csv", use_container_width=True,
        )
    with col2:
        display_cols = ["Task", "Required Skill", "Recommended Owner", "Capacity %",
                        "Match Quality", "Assignment Reason"]
        st.download_button(
            "⬇️ Assignments CSV",
            dataframe_to_csv_bytes(assignments_df[display_cols]),
            "assignments.csv", "text/csv", use_container_width=True,
        )
    with col3:
        if sim_schedule:
            comparison_df = build_comparison_table(sch, sim_schedule)
            st.download_button(
                "⬇️ Scenario Comparison CSV",
                dataframe_to_csv_bytes(comparison_df),
                "scenario_comparison.csv", "text/csv", use_container_width=True,
            )
