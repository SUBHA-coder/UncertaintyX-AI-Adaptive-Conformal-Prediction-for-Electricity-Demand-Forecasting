from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_ROOT / "reports"

st.set_page_config(
    page_title="UncertaintyX AI",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():

    fixed = pd.read_csv(
        REPORT_DIR / "fixed_validation_predictions.csv",
        parse_dates=["Datetime"]
    ).set_index("Datetime")

    adaptive = pd.read_csv(
        REPORT_DIR / "adaptive_predictions.csv",
        parse_dates=["Datetime"]
    ).set_index("Datetime")

    comparison = pd.read_csv(
        REPORT_DIR / "research_comparison.csv"
    )

    shift = pd.read_csv(
        REPORT_DIR / "distribution_shift_summary.csv"
    )

    return fixed, adaptive, comparison, shift


st.title("🧠 UncertaintyX AI")
st.caption(
    "Research-Driven Uncertainty-Aware Electricity Demand Forecasting"
)

st.markdown(
    """
    This dashboard compares fixed and adaptive conformal
    prediction for hourly electricity-demand forecasting.

    **Research objective:** Achieve reliable 90% prediction
    interval coverage while minimizing interval width.
    """
)

try:
    fixed, adaptive, comparison, shift = load_data()

except Exception as exc:
    st.error(f"Unable to load research results: {exc}")
    st.stop()


# -----------------------------------------
# Sidebar controls
# -----------------------------------------

st.sidebar.header("Experiment Controls")

method = st.sidebar.selectbox(
    "Prediction Method",
    ["Adaptive Conformal", "Fixed Conformal"]
)

sample_size = st.sidebar.slider(
    "Hours to Display",
    min_value=24,
    max_value=720,
    value=168,
    step=24
)

data = (
    adaptive
    if method == "Adaptive Conformal"
    else fixed
)

sample = data.iloc[:sample_size]


# -----------------------------------------
# Summary metrics
# -----------------------------------------

fixed_coverage = fixed["covered"].mean()
adaptive_coverage = adaptive["covered"].mean()

fixed_width = (
    fixed["upper"] - fixed["lower"]
).mean()

adaptive_width = (
    adaptive["upper"] - adaptive["lower"]
).mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Target Coverage",
    "90%"
)

col2.metric(
    "Fixed Coverage",
    f"{fixed_coverage * 100:.2f}%"
)

col3.metric(
    "Adaptive Coverage",
    f"{adaptive_coverage * 100:.2f}%"
)

col4.metric(
    "Adaptive Interval Width",
    f"{adaptive_width:.2f} MW"
)


# -----------------------------------------
# Prediction interval chart
# -----------------------------------------

st.subheader("📈 Electricity Demand Prediction Intervals")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=sample.index,
        y=sample["actual"],
        name="Actual Demand",
        line=dict(color="black")
    )
)

fig.add_trace(
    go.Scatter(
        x=sample.index,
        y=sample["prediction"],
        name="Predicted Demand",
        line=dict(color="blue")
    )
)

fig.add_trace(
    go.Scatter(
        x=sample.index,
        y=sample["upper"],
        name="Upper Bound",
        line=dict(
            color="rgba(0,150,100,0.5)"
        )
    )
)

fig.add_trace(
    go.Scatter(
        x=sample.index,
        y=sample["lower"],
        name="Lower Bound",
        fill="tonexty",
        fillcolor="rgba(0,150,100,0.15)",
        line=dict(
            color="rgba(0,150,100,0.5)"
        )
    )
)

fig.update_layout(
    height=500,
    xaxis_title="Datetime",
    yaxis_title="Electricity Demand (MW)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# -----------------------------------------
# Coverage comparison
# -----------------------------------------

st.subheader("📊 Coverage Comparison")

coverage_fig = go.Figure()

coverage_fig.add_trace(
    go.Bar(
        x=["Fixed", "Adaptive"],
        y=[
            fixed_coverage * 100,
            adaptive_coverage * 100
        ],
        marker_color=["#ff6b6b", "#2ecc71"]
    )
)

coverage_fig.add_hline(
    y=90,
    line_dash="dash",
    line_color="red",
    annotation_text="Target Coverage"
)

coverage_fig.update_layout(
    yaxis_title="Coverage (%)",
    height=400
)

st.plotly_chart(
    coverage_fig,
    use_container_width=True
)


# -----------------------------------------
# Interval width comparison
# -----------------------------------------

st.subheader("📏 Prediction Interval Width")

width_fig = go.Figure()

width_fig.add_trace(
    go.Bar(
        x=["Fixed", "Adaptive"],
        y=[fixed_width, adaptive_width],
        marker_color=["#3498db", "#9b59b6"]
    )
)

width_fig.update_layout(
    yaxis_title="Average Width (MW)",
    height=400
)

st.plotly_chart(
    width_fig,
    use_container_width=True
)


# -----------------------------------------
# Rolling coverage
# -----------------------------------------

st.subheader("📉 Rolling Coverage Stability")

window = st.slider(
    "Rolling Window (Hours)",
    min_value=24,
    max_value=336,
    value=168,
    step=24
)

fixed_rolling = (
    fixed["covered"].astype(float)
    .rolling(window).mean() * 100
)

adaptive_rolling = (
    adaptive["covered"].astype(float)
    .rolling(window).mean() * 100
)

rolling_fig = go.Figure()

rolling_fig.add_trace(
    go.Scatter(
        x=fixed_rolling.index,
        y=fixed_rolling,
        name="Fixed"
    )
)

rolling_fig.add_trace(
    go.Scatter(
        x=adaptive_rolling.index,
        y=adaptive_rolling,
        name="Adaptive"
    )
)

rolling_fig.add_hline(
    y=90,
    line_dash="dash",
    line_color="red"
)

rolling_fig.update_layout(
    height=450,
    yaxis_title="Coverage (%)",
    xaxis_title="Date"
)

st.plotly_chart(
    rolling_fig,
    use_container_width=True
)


# -----------------------------------------
# Distribution shift results
# -----------------------------------------

st.subheader("🔬 Distribution Shift Research")

st.dataframe(
    shift,
    use_container_width=True
)

st.info(
    """
    The adaptive method achieved approximately 90%
    validation coverage, but required wider intervals.

    These results describe the validation period and
    do not establish a universal coverage guarantee.
    """
)


# -----------------------------------------
# Research comparison
# -----------------------------------------

st.subheader("📋 Research Experiment Summary")

st.dataframe(
    comparison,
    use_container_width=True
)

st.success(
    "UncertaintyX AI research dashboard loaded successfully!"
)
