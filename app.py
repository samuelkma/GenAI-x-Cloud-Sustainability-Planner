import os
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from utils.simulate import generate_scenarios, baseline_metrics, TONS_PER_KG

# ---------- Branding (Accenture purple + Adobe red) ----------
ACCENTURE_PURPLE = "#A100FF"
ADOBE_RED = "#FA0F00"

CUSTOM_CSS = f"""
<style>
/* App-wide font and colors */
html, body, [class*="css"]  {{
  font-family: "Inter", system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
}}
/* Headers */
h1, h2, h3 {{
  color: {ACCENTURE_PURPLE};
  font-weight: 700;
}}
/* Sidebar styling */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, rgba(161,0,255,0.10), rgba(250,15,0,0.08));
  border-right: 1px solid rgba(0,0,0,0.05);
}}
/* Metrics emphasis */
div[data-testid="stMetricValue"] {{
  color: {ADOBE_RED};
}}
/* Cards / containers */
.block-container {{
  padding-top: 1rem;
}}
/* Table header accents */
thead tr th {{
  background-color: rgba(161,0,255,0.08) !important;
}}
/* Buttons */
button[kind="primary"] {{
  background-color: {ACCENTURE_PURPLE};
}}
</style>
"""

# ---------- App ----------
load_dotenv()
st.set_page_config(page_title="GenAI Sustainability Planner — Adobe x Accenture", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.title("GenAI Sustainability Planner — Adobe x Accenture (Demo)")

# Sidebar
st.sidebar.header("Data & Settings")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    df = pd.read_csv("data/mock_cloud_data.csv")

use_llm = st.sidebar.toggle("Use GenAI summary (OpenAI)", value=False)
client_name = st.sidebar.text_input("Client name", value="Adobe")

st.sidebar.markdown("---")
st.sidebar.subheader("Scenario Constraints")
max_cost_increase = st.sidebar.slider("Max acceptable cost increase (%)", min_value=0, max_value=30, value=10, step=1)
min_co2_reduction = st.sidebar.slider("Min required CO₂ reduction (%)", min_value=0, max_value=50, value=10, step=1)

# Main two-column layout to mirror Slide 3
left, right = st.columns([3, 2])

# Baseline metrics and region charts
with left:
    st.subheader("Baseline & Workloads")
    st.dataframe(df, use_container_width=True)

    base = baseline_metrics(df)
    st.metric(label="Baseline Cost (USD)", value=f"${base['cost_usd']:.0f}")
    st.metric(label="Baseline CO₂ (tons)", value=f"{base['co2_tons']:.2f}")

    # Region aggregates (cost, CO2 tons)
    df_region = df.copy()
    df_region["co2_kg"] = df_region["energy_kwh"] * df_region["carbon_intensity_kg_per_kwh"]
    df_region["co2_tons"] = df_region["co2_kg"] * 0.001

    st.markdown("**Cost by Region (USD)**")
    fig_cost = px.bar(
        df_region.groupby("region", as_index=False)["cost_usd"].sum(),
        x="region", y="cost_usd",
        color_discrete_sequence=[ACCENTURE_PURPLE]
    )
    fig_cost.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_cost, use_container_width=True)

    st.markdown("**CO₂ by Region (tons)**")
    fig_co2 = px.bar(
        df_region.groupby("region", as_index=False)["co2_tons"].sum(),
        x="region", y="co2_tons",
        color_discrete_sequence=[ADOBE_RED]
    )
    fig_co2.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_co2, use_container_width=True)

# Generate scenarios
scenarios, base = generate_scenarios(df)

# Apply constraint filters
if not scenarios.empty:
    filtered = scenarios[
        (scenarios["cost_delta_pct"] <= max_cost_increase) &
        (scenarios["co2_reduction_pct"] >= min_co2_reduction)
    ].copy()
else:
    filtered = scenarios

with left:
    st.subheader("Scenario Candidates")
    if filtered.empty:
        st.warning("No scenarios meet the constraints. Try relaxing filters.")
    else:
        # Present in slide-friendly names
        display_cols = {
            "workload": "Workload",
            "src": "From Region",
            "tgt": "To Region",
            "pct_shift": "Shift (%)",
            "cost_delta_pct": "Cost Δ (%)",
            "co2_reduction_pct": "CO₂ Reduction (%)",
            "score": "Score",
            "pareto_front": "Pareto"
        }
        st.dataframe(
            filtered[list(display_cols.keys())].rename(columns=display_cols).round(2),
            use_container_width=True
        )

        # Pareto chart: x = Cost Δ (%), y = CO₂ Reduction (%)
        st.markdown("**Pareto Trade-off Chart**  \n_Minimize cost increase (left), maximize CO₂ reduction (up)._")
        pareto_fig = px.scatter(
            filtered,
            x="cost_delta_pct", y="co2_reduction_pct",
            color="pareto_front",
            symbol="pareto_front",
            hover_data=["workload", "src", "tgt", "pct_shift", "score"],
            color_discrete_map={True: ADOBE_RED, False: "#888888"},
            symbol_map={True: "star", False: "circle"}
        )
        pareto_fig.update_layout(
            xaxis_title="Cost Δ (%) (lower is better)",
            yaxis_title="CO₂ Reduction (%) (higher is better)",
            margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(pareto_fig, use_container_width=True)

# Right: AI summary panel
from utils.summarize import template_summary, llm_summary_openai
with right:
    st.subheader("AI Summary (Executive View)")
    if not scenarios.empty:
        # Prefer filtered set for the summary; fall back to top overall
        summary_source = filtered if not filtered.empty else scenarios
        summary = (llm_summary_openai(summary_source.sort_values("score", ascending=False), base, client_name)
                   if use_llm and os.getenv("OPENAI_API_KEY")
                   else template_summary(summary_source.sort_values("score", ascending=False), base, client_name))
        st.write(summary)
    else:
        st.info("Upload data or use the default to generate scenarios and a summary.")

    st.caption("Left: simulation 'brain' (quantitative). Right: GenAI 'communicator' (plain-English recommendations).")

st.caption("Demo only — values are mocked for illustration. Built with Streamlit + Pandas + Plotly (+ optional OpenAI).")