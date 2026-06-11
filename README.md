# 🚀 AI Delivery Planner
### Careem Program Manager Assessment Prototype

An AI-powered project delivery planning assistant that predicts timelines, assigns task owners, simulates delivery scenarios, and generates intelligent project insights.

---

## 📋 Features

| Feature | Description |
|---------|-------------|
| **Project Input** | Load tasks & team via CSV upload, manual entry, or sample data |
| **Timeline Prediction** | Dependency-aware schedule with capacity-adjusted durations |
| **Owner Assignment** | Skill-matched, capacity-weighted task assignment with explanations |
| **Scenario Simulator** | Simulate resource loss, delays, capacity changes, and team additions |
| **AI Insights Panel** | Rule-based risk detection with plug-in support for GPT-4/Gemini |
| **Dashboard & Charts** | Gantt, resource allocation, complexity, and comparison charts |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Local Setup

```bash
# Clone or download the project
cd ai-delivery-planner

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`

### First Steps
1. Navigate to **⚙️ Project Setup** in the sidebar
2. Click **"Load Sample Data & Run Analysis"**
3. Explore all sections via the sidebar navigation

---

## 📁 Project Structure

```
ai-delivery-planner/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── data/
│   ├── tasks.csv               # Sample task data (15 tasks)
│   └── resources.csv           # Sample team data (8 members)
│
└── modules/
    ├── __init__.py
    ├── timeline_engine.py      # Core scheduling & critical path engine
    ├── owner_assignment.py     # AI-assisted task assignment logic
    ├── scenario_simulator.py   # 4-scenario simulation module
    ├── ai_insights.py          # Insight generation (rule-based + LLM stubs)
    └── utils.py                # Charts, color palette, data helpers
```

---

## 📊 CSV Data Format

### tasks.csv

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| task_id | string | Unique ID (e.g. T001) | ✅ |
| task_name | string | Human-readable task name | ✅ |
| complexity | string | Low / Medium / High | ✅ |
| required_skill | string | Must match a resource skill | ✅ |
| dependency | string | Comma-separated task_ids (e.g. T001,T002) | Optional |
| status | string | Not Started / In Progress / Done | Optional |

### resources.csv

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| member_id | string | Unique ID (e.g. M001) | ✅ |
| name | string | Full name | ✅ |
| skill | string | Primary skill | ✅ |
| capacity_pct | number | 0–100 | ✅ |
| role | string | Job title | Optional |
| timezone | string | TZ code | Optional |

---

## 🧠 Architecture Decisions

### Timeline Engine (`timeline_engine.py`)
- **Topological sort (Kahn's Algorithm)** ensures dependency order is respected
- **CPM forward/backward pass** identifies the critical path
- **Capacity adjustment**: `base_days × (100 / capacity%)` models real-world slowdowns
- No external libraries beyond pandas — transparent and auditable

### Owner Assignment (`owner_assignment.py`)
- **Rule-based scoring**: capacity % minus workload penalty
- **Explainability-first**: every assignment includes a natural-language reason
- Designed to be replaced by LLM ranking without changing the interface

### Scenario Simulator (`scenario_simulator.py`)
- Scenarios mutate a **copy** of the DataFrame — base plan is never modified
- All 4 scenarios re-run the full schedule computation for accuracy
- Side-by-side comparison uses the same metric keys as the base schedule

### AI Insights (`ai_insights.py`)
- **10 rule-based insight types** covering risk, resource, timeline, and recommendations
- **LLM stub layer**: set `INSIGHTS_MODE = "openai"` or `"gemini"` + provide API key
- Prompt template (`build_llm_prompt()`) is pre-written for GPT-4 at PM-CTO communication level

---

## ☁️ Streamlit Community Cloud Deployment

1. **Fork/push this project to GitHub**

2. **Go to:** https://share.streamlit.io

3. **Connect your GitHub repo:**
   - Repository: `your-username/ai-delivery-planner`
   - Branch: `main`
   - Main file: `app.py`

4. **Click Deploy** — Streamlit Cloud reads `requirements.txt` automatically.

> ⚠️ No API keys or paid services required. The app runs fully on free tier.

---

## 🔌 Connecting an LLM (Optional Enhancement)

### OpenAI GPT-4
```python
# modules/ai_insights.py — line 1
INSIGHTS_MODE = "openai"
```
```bash
pip install openai
```

### Google Gemini
```python
# modules/ai_insights.py — line 1
INSIGHTS_MODE = "gemini"
```
```bash
pip install google-generativeai
```

The prompt template in `build_llm_prompt()` is pre-configured for both.

---

## 📈 Complexity → Duration Mapping

| Complexity | Base Days | At 100% Capacity | At 80% Capacity | At 60% Capacity |
|-----------|-----------|-----------------|-----------------|-----------------|
| Low        | 2 days    | 2.0 days        | 2.5 days        | 3.3 days        |
| Medium     | 5 days    | 5.0 days        | 6.25 days       | 8.3 days        |
| High       | 10 days   | 10.0 days       | 12.5 days       | 16.7 days       |

---

## 🎯 Scenario Types

| Scenario | What It Simulates | Use Case |
|----------|-------------------|----------|
| **A — Resource Unavailable** | Team member removed | Staff departure, illness |
| **B — Task Delayed** | Extra days added to a task | External dependency, scope change |
| **C — Additional Member** | New resource injected | Sprint augmentation, contractor hire |
| **D — Capacity Reduction** | Member bandwidth reduced | Context switching, part-time |

---

## 👨‍💼 Built For

- **Program Managers** planning delivery roadmaps
- **Product Managers** estimating feature ship dates
- **Engineering Managers** resource planning
- **Operations Managers** tracking delivery risk

---

*AI Delivery Planner v1.0 · Careem Assessment Prototype*
