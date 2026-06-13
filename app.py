# dashboard/app.py  →  run with: streamlit run dashboard/app.py
import streamlit as st
import plotly.express as px
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scraper.remotive_spider import fetch_remotive_jobs
from processing.store import save_jobs, load_jobs
from processing.clean_nlp import enrich_dataframe, skill_counts
from ml.clustering import cluster_jobs, top_skills_per_cluster

st.set_page_config(page_title="Job Market Analyzer", layout="wide")
st.title("Job Market Trend Analyzer")

# --- Sidebar controls ---
with st.sidebar:
    st.header("Controls")
    if st.button("Scrape new jobs"):
        with st.spinner("Fetching from Remotive..."):
            jobs = fetch_remotive_jobs(limit=200)
            save_jobs(jobs)
        st.success(f"Saved {len(jobs)} jobs")

    n_clusters = st.slider("Clusters", 3, 10, 6)

# --- Load & process ---
try:
    df_raw = load_jobs()
except Exception:
    st.warning("No data yet — click 'Scrape new jobs' in the sidebar.")
    st.stop()

df = enrich_dataframe(df_raw)

# --- Skill bar chart ---
st.subheader("Top skills in demand")
sc = skill_counts(df).head(20)
fig1 = px.bar(sc, x="skill", y="count", color="count",
              color_continuous_scale="Teal")
st.plotly_chart(fig1, use_container_width=True)

# --- Job clusters scatter ---
st.subheader("Job role clusters")
df_cl = cluster_jobs(df, n_clusters=n_clusters)
fig2 = px.scatter(df_cl, x="pca_x", y="pca_y", color=df_cl["cluster"].astype(str),
                  hover_data=["title", "company"], opacity=0.7)
st.plotly_chart(fig2, use_container_width=True)

# --- Cluster breakdown ---
st.subheader("Top skills per cluster")
top = top_skills_per_cluster(df_cl)
cols = st.columns(min(n_clusters, 3))
for i, (cid, skills) in enumerate(top.items()):
    with cols[i % len(cols)]:
        st.markdown(f"**Cluster {cid}**")
        for skill, cnt in skills:
            st.write(f"- {skill}: {cnt}")

# --- Forecast ---
st.subheader("Skill demand forecast")
skill_to_forecast = st.selectbox("Choose a skill to forecast",
                                  ["python", "react", "kubernetes", "llm", "rust"])
try:
    from ml.forecast import forecast_skill
    fc = forecast_skill(df, skill_to_forecast, weeks_ahead=16)
    fig3 = px.line(fc, x="ds", y="yhat",
                   title=f"Forecasted weekly demand: {skill_to_forecast}")
    fig3.add_scatter(x=fc["ds"], y=fc["yhat_upper"], mode="lines",
                     line=dict(dash="dot"), name="Upper bound")
    fig3.add_scatter(x=fc["ds"], y=fc["yhat_lower"], mode="lines",
                     line=dict(dash="dot"), name="Lower bound")
    st.plotly_chart(fig3, use_container_width=True)
except Exception as e:
    st.info(f"Install prophet for forecasting: pip install prophet ({e})")